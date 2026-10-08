"""Loading, normalising and batching the Selene v4 crops.

The chip takes uint8 pixels, so we do the README's normalisation (divide each crop by its own
99th percentile, clip to [0, 1]) once, scale to 0..255 and cache the result. Training and Akida
then see exactly the same integers.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import CACHE_DIR, DATA_DIR
from .preprocess import to_uint8  # noqa: F401  (re-exported: landing.data.to_uint8 keeps working)


def prepare(split: str, chunk: int = 256) -> None:
    """Write CACHE_DIR/<split>/{x,y,valid}.npy. Idempotent."""
    out = CACHE_DIR / split
    if (out / "x.npy").exists():
        print(f"{split}: cache exists at {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    X = np.load(DATA_DIR / split / "X.npy", mmap_mode="r")          # float16, read lazily
    xu8 = np.lib.format.open_memmap(out / "x.npy", "w+", np.uint8, X.shape)
    for s in range(0, len(X), chunk):
        xu8[s:s + chunk] = to_uint8(np.asarray(X[s:s + chunk]))
    xu8.flush()
    for name in ("y", "valid"):                                     # a test split may come without labels
        if (DATA_DIR / split / f"{name}.npy").exists():
            np.save(out / f"{name}.npy", np.load(DATA_DIR / split / f"{name}.npy"))
    print(f"{split}: {X.shape[0]} crops -> {out}")


def load(split: str, limit: int | None = None, root=None, mmap: bool = False) -> dict:
    """Return x (N,256,256,1) uint8, y (N,16,16) uint8, valid (N,16,16) uint8 and
    sun (N,) float32 = sun elevation in degrees (needed by the low-sun augmentation).
    root: a prepared dataset folder instead of CACHE_DIR. mmap: leave x on disk (big datasets)."""
    d = (Path(root) if root else CACHE_DIR) / split
    if not (d / "x.npy").exists():
        raise FileNotFoundError(f"{d} missing - run `python prepare_data.py` first")
    n = slice(None, limit)
    x = np.load(d / "x.npy", mmap_mode="r" if mmap else None)
    if not (d / "y.npy").exists():                                  # unlabelled split (e.g. a test set): images only
        return {"x": x[n][..., None], "y": None, "valid": None, "sun": None}
    return {
        "x": x[n][..., None],                                       # + channel axis for Keras
        "y": np.load(d / "y.npy")[n],
        "valid": np.load(d / "valid.npy")[n],
        "sun": _sun_for(split, len(x))[n] if (DATA_DIR / split / "index.csv").exists() else None,
    }


def _sun_for(split: str, n_rows: int) -> np.ndarray:
    """Sun elevation per cached row. Augmented datasets (e.g. preprocess/rotation) store blocks of
    the original crops in the original order, so row r belongs to original crop r % n_original."""
    sun = pd.read_csv(DATA_DIR / split / "index.csv").sun_elevation_deg.to_numpy(np.float32)
    if n_rows % len(sun):
        raise ValueError(f"{n_rows} cached rows are not a multiple of the {len(sun)} original crops")
    return sun[np.arange(n_rows) % len(sun)]


def pack_target(y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Stack label and valid mask as 2 channels so the loss can ignore invalid cells."""
    return np.stack([y, valid], axis=-1).astype(np.float32)        # (N, 16, 16, 2)


# ---------------------------------------------------------------- augmentation
# All functions work on ONE sample: x (256,256,1) uint8 image, t (16,16,2) float32 target
# (channel 0 = label, channel 1 = valid). Photometric changes leave t alone (labels come from
# the terrain, not the image); geometric changes must move t exactly like x.

def _flip_rot90(x, t):
    """Random 90-degree rotation + mirror. Exact for a square crop and its label grid,
    so no cell becomes invalid."""
    k = tf.random.uniform([], 0, 4, dtype=tf.int32)
    x, t = tf.image.rot90(x, k), tf.image.rot90(t, k)
    return _random_flip(x, t)


def _random_flip(x, t):
    flip = tf.random.uniform([]) < 0.5
    x = tf.cond(flip, lambda: tf.image.flip_left_right(x), lambda: x)
    t = tf.cond(flip, lambda: tf.image.flip_left_right(t), lambda: t)
    return x, t


def _warp(img, angle, interpolation):
    """Rotate an (n, n, c) float image by `angle` radians about its centre; outside = 0."""
    n = img.shape[0]
    c = (n - 1) / 2                                                 # centre in pixel coordinates
    cos, sin = tf.cos(angle), tf.sin(angle)
    # output pixel (x, y) is read from input (cos*dx - sin*dy + c, sin*dx + cos*dy + c)
    m = tf.stack([cos, -sin, c - cos * c + sin * c, sin, cos, c - sin * c - cos * c, 0.0, 0.0])
    out = tf.raw_ops.ImageProjectiveTransformV3(
        images=img[None], transforms=m[None], output_shape=tf.constant([n, n]), fill_value=0.0,
        interpolation=interpolation, fill_mode="CONSTANT")
    return out[0]


def rotate(x, t, angle):
    """Rotation augmentation ("rot"). Rotate image and target grid by the same angle (radians). The image is
    interpolated smoothly; each label cell takes the label of the nearest original cell. Cells
    not completely inside the rotated image (the corners) become invalid."""
    angle = tf.cast(angle, tf.float32)
    xr = _warp(tf.cast(x, tf.float32), angle, "BILINEAR")
    inside = _warp(tf.ones((256, 256, 1)), angle, "NEAREST")                     # 1 = real image
    cell_inside = tf.reduce_min(tf.reshape(inside, (16, 16, 16, 16)), axis=[1, 3])  # all 16x16 px inside?
    tr = _warp(t, angle, "NEAREST")
    t_new = tf.stack([tr[..., 0], tr[..., 1] * cell_inside], axis=-1)
    return tf.cast(tf.round(xr), tf.uint8), t_new


def low_sun(x, e1_deg, e2_deg, window: int = 31):
    """Sun shading augmentation (key "lowsun", historical name): first-order physics of moving the
    sun from elevation e1 to e2 (degrees), lower OR higher.

    Brightness ~ sin(e + s) for a slope s along the sun direction, so relative to flat ground
    I/I_flat ~ 1 + s*cot(e). Moving the sun multiplies every brightness variation by
    g = cot(e2)/cot(e1) = tan(e1)/tan(e2): > 1 for a lower sun (more contrast, new self-shadow where
    the result drops below 0), < 1 for a higher sun (less contrast). Limitation when raising the
    sun: shadows already in the image stay dark, since what lies inside them is unknown. The "flat" level is a local mean over
    `window` px, which also absorbs albedo changes. Cast shadows are NOT modelled (see landing/relight.py).
    Input/output are uint8 crops after the per-crop p99 normalisation; output is re-normalised."""
    f = tf.cast(x, tf.float32)
    flat = tf.nn.avg_pool2d(f[None], window, 1, "SAME")[0]          # local mean brightness
    g = tf.tan(tf.cast(e1_deg, tf.float32) * math.pi / 180) / tf.tan(tf.cast(e2_deg, tf.float32) * math.pi / 180)
    rel = f / tf.maximum(flat, 1.0)
    f2 = flat * tf.maximum(1.0 + g * (rel - 1.0), 0.0)              # stronger shading, self-shadow -> 0
    p99 = tf.reduce_min(tf.math.top_k(tf.reshape(f2, [-1]), k=656).values)   # 1 % of 65,536 px
    out = tf.clip_by_value(f2 / tf.maximum(p99, 1e-3), 0.0, 1.0) * 255.0
    return tf.cast(tf.round(out), tf.uint8)


def albedo_field(sigma_max: float = 0.35):
    """Random albedo multiplier (256, 256, 1) for the albedo augmentation: exp(sigma * G).

    G is a random log-albedo pattern with unit spread, a mix of
      - fractal patches: noise on 4- to 64-cell grids, smoothly upsampled, with amplitudes falling
        off with spatial frequency (random slope), like the mottling of real albedo maps;
      - a sharp-edged unit boundary: tanh of a coarse field, like a mare/highland contact.
    sigma ~ U(0, sigma_max): sigma_max = 0.35 reaches a factor of ~2 between bright and dark
    ground within a crop (mare vs highland). Physics: brightness = albedo x shading, so the
    terrain, and therefore the labels, don't change."""
    beta = tf.random.uniform([], 0.5, 1.5)
    g = tf.zeros((256, 256, 1))
    for n in (4, 8, 16, 32, 64):
        octave = tf.image.resize(tf.random.normal((1, n, n, 1)), (256, 256), "bicubic")[0]
        g += octave * tf.pow(n / 4.0, -beta)
    g = (g - tf.reduce_mean(g)) / (tf.math.reduce_std(g) + 1e-6)
    edge = tf.tanh(6.0 * tf.image.resize(tf.random.normal((1, 3, 3, 1)), (256, 256), "bicubic")[0])
    w = tf.random.uniform([])
    g = (1 - w) * g + w * edge
    g = (g - tf.reduce_mean(g)) / (tf.math.reduce_std(g) + 1e-6)
    return tf.exp(tf.random.uniform([], 0.0, sigma_max) * g)


def apply_albedo(x, field):
    """Multiply a uint8 crop by an albedo field and redo the per-crop p99 normalisation.
    (Approximation: the field multiplies the already normalised crop; pixels clipped at 255
    before stay at their clipped value times the field.)"""
    f = tf.cast(x, tf.float32) * field
    p99 = tf.reduce_min(tf.math.top_k(tf.reshape(f, [-1]), k=656).values)  # 1 % of 65,536 px
    return tf.cast(tf.round(tf.clip_by_value(f / tf.maximum(p99, 1e-3), 0.0, 1.0) * 255.0), tf.uint8)


AUGMENTS = {"flip_rot90", "rot", "lowsun", "relight", "albedo"}


def _augment_fn(modes: set, lowsun_p: float, sun_range=(2.0, 40.0), albedo_p: float = 0.5, albedo_sigma: float = 0.35):
    """sun_range: target sun elevations, drawn uniformly, lower or higher than the crop's own sun.
    General lighting randomization: grazing light to fairly high sun, beyond both ends of the
    training data (10-30 deg). Albedo comes after the lighting (brightness = albedo x shading)."""
    def fn(x, t, sun):
        if "lowsun" in modes:                                       # photometric first, then geometry
            e2 = tf.random.uniform([], *sun_range)
            apply = (tf.random.uniform([]) < lowsun_p) & (tf.abs(sun - e2) > 0.5)
            x = tf.cond(apply, lambda: low_sun(x, sun, e2), lambda: x)
        if "albedo" in modes:
            x = tf.cond(tf.random.uniform([]) < albedo_p, lambda: apply_albedo(x, albedo_field(albedo_sigma)), lambda: x)
        if "rot" in modes:                                          # any angle = any roll / sun azimuth
            x, t = _random_flip(x, t)
            x, t = rotate(x, t, tf.random.uniform([], 0.0, 2 * math.pi))
        if "flip_rot90" in modes:
            x, t = _flip_rot90(x, t)
        return x, t
    return fn


def load_relit(split: str, limit: int | None = None) -> dict:
    """Precomputed relit copies (precompute_relit.py): x (copies, N, 256, 256) uint8 memmap and
    ok (copies, N) bool = this copy is really relit (False = source sun too low; copy = original)."""
    d = CACHE_DIR / "relit" / split
    if not (d / "x.npy").exists():
        raise FileNotFoundError(f"{d} missing - run `python precompute_relit.py` first")
    x = np.load(d / "x.npy", mmap_mode="r")
    meta = pd.read_csv(d / "meta.csv")
    ok = np.zeros(x.shape[:2], bool)
    for r in meta.itertuples():
        ok[r.copy, 4 * r.frame:4 * r.frame + 4] = r.relit
    n = slice(None, limit)
    return {"x": x[:, n], "ok": ok[:, n], "meta": meta}


def _relit_source(split_data: dict, relit: dict, relight_p: float):
    """Dataset of (image, target, sun) where each crop is, with probability relight_p, replaced by
    one of its randomly-relit copies (each copy has its own random photometry and sun elevation)."""
    X, R, OK = split_data["x"], relit["x"], relit["ok"]
    copies = R.shape[0]

    def fetch(i, use, k):
        return R[k, i][..., None] if (use and OK[k, i]) else X[i]

    def pick(i, t, sun):
        use = tf.random.uniform([]) < relight_p
        k = tf.random.uniform([], 0, copies, dtype=tf.int32)
        x = tf.numpy_function(fetch, [i, use, k], tf.uint8)
        x.set_shape((256, 256, 1))
        return x, t, sun

    idx = np.arange(len(X))
    return tf.data.Dataset.from_tensor_slices((idx, pack_target(split_data["y"], split_data["valid"]),
                                               split_data["sun"])), pick


def _disk_source(split_data: dict):
    """Dataset of (index, target, sun); `pick` reads the image from the memory-mapped x."""
    X = split_data["x"]
    ds = tf.data.Dataset.from_tensor_slices(
        (np.arange(len(X)), pack_target(split_data["y"], split_data["valid"]), split_data["sun"]))

    def pick(i, t, sun):
        x = tf.numpy_function(lambda i: np.asarray(X[i]), [i], tf.uint8)
        x.set_shape((256, 256, 1))
        return x, t, sun
    return ds, pick


def make_dataset(split_data: dict, batch_size: int, shuffle: bool, augment: str = "none", seed: int = 0,
                 lowsun_p: float = 0.5, relit: dict | None = None, relight_p: float = 0.5,
                 sun_range: tuple = (2.0, 40.0), albedo_p: float = 0.5, albedo_sigma: float = 0.35):
    """augment: "none" or a '+'-joined combination of flip_rot90 / rot / lowsun / relight / albedo,
    e.g. "rot+relight" (relight needs `relit` from load_relit)."""
    modes = set() if augment == "none" else set(augment.split("+"))
    if not modes <= AUGMENTS:
        raise ValueError(f"unknown augment {augment!r}; choose 'none' or a '+'-combination of {sorted(AUGMENTS)}")
    pick = None
    if "relight" in modes:
        if relit is None:
            raise ValueError("augment 'relight' needs relit=data.load_relit(split)")
        ds, pick = _relit_source(split_data, relit, relight_p)
    elif isinstance(split_data["x"], np.memmap):                    # big dataset left on disk: read per sample
        ds, pick = _disk_source(split_data)
    else:
        ds = tf.data.Dataset.from_tensor_slices(
            (split_data["x"], pack_target(split_data["y"], split_data["valid"]), split_data["sun"]))
    if shuffle:
        ds = ds.shuffle(len(split_data["x"]), seed=seed, reshuffle_each_iteration=True)
    if pick is not None:
        ds = ds.map(pick, num_parallel_calls=tf.data.AUTOTUNE)
    if modes - {"relight"}:
        ds = ds.map(_augment_fn(modes - {"relight"}, lowsun_p, sun_range, albedo_p, albedo_sigma),
                    num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda x, t, sun: (x, t))
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
