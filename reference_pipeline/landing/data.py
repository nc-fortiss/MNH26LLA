"""Loading, normalising and batching the Selene v4 crops.

The chip takes uint8 pixels, so we do the README's normalisation (divide each crop by its own
99th percentile, clip to [0, 1]) once, scale to 0..255 and cache the result. Training and Akida
then see exactly the same integers.
"""
import numpy as np
import tensorflow as tf

from .config import CACHE_DIR, DATA_DIR


def to_uint8(x: np.ndarray) -> np.ndarray:
    """(N, H, W) float radiance -> (N, H, W) uint8, per-crop p99 normalisation."""
    x = x.astype(np.float32)
    p99 = np.percentile(x.reshape(len(x), -1), 99, axis=1)[:, None, None]
    return np.round(np.clip(x / np.maximum(p99, 1e-6), 0, 1) * 255).astype(np.uint8)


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
    for name in ("y", "valid"):
        np.save(out / f"{name}.npy", np.load(DATA_DIR / split / f"{name}.npy"))
    print(f"{split}: {X.shape[0]} crops -> {out}")


def load(split: str, limit: int | None = None) -> dict:
    """Return x (N,256,256,1) uint8, y (N,16,16) uint8 and valid (N,16,16) uint8."""
    d = CACHE_DIR / split
    if not (d / "x.npy").exists():
        raise FileNotFoundError(f"{d} missing - run `python prepare_data.py` first")
    n = slice(None, limit)
    return {
        "x": np.load(d / "x.npy")[n][..., None],                    # add the channel axis Keras expects
        "y": np.load(d / "y.npy")[n],
        "valid": np.load(d / "valid.npy")[n],
    }


def pack_target(y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Stack label and valid mask as 2 channels so the loss can ignore invalid cells."""
    return np.stack([y, valid], axis=-1).astype(np.float32)        # (N, 16, 16, 2)


def _flip_rot90(x, t):
    """Random 90-degree rotation + mirror. Exact for a square crop and its label grid,
    so no cell becomes invalid (arbitrary-angle rotation is tomorrow's topic)."""
    k = tf.random.uniform([], 0, 4, dtype=tf.int32)
    x, t = tf.image.rot90(x, k), tf.image.rot90(t, k)
    flip = tf.random.uniform([]) < 0.5
    x = tf.cond(flip, lambda: tf.image.flip_left_right(x), lambda: x)
    t = tf.cond(flip, lambda: tf.image.flip_left_right(t), lambda: t)
    return x, t


def make_dataset(split_data: dict, batch_size: int, shuffle: bool, augment: str = "none", seed: int = 0):
    ds = tf.data.Dataset.from_tensor_slices(
        (split_data["x"], pack_target(split_data["y"], split_data["valid"])))
    if shuffle:
        ds = ds.shuffle(len(split_data["x"]), seed=seed, reshuffle_each_iteration=True)
    if augment == "flip_rot90":
        ds = ds.map(_flip_rot90, num_parallel_calls=tf.data.AUTOTUNE)
    elif augment != "none":
        raise ValueError(f"unknown augment {augment!r}")
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
