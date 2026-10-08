"""Physics relighting: image-only relighting to a lower sun by 1D photoclinometry along the sun
direction (the "relight" augmentation).

Convention (canonical orientation): the sun sits beyond column 0, light travels toward +x.
Height h(x) in metres, p = dh/dx, slope s = arctan(p) (s > 0 = rises toward +x = faces the sun),
incidence cos(i) = sin(e + s). Brightness model: I = A * max(sin(e + s), 0)^n * lit + floor,
with n between 1 (lunar-Lambert-like photometry at low sun) and 2. For augmentation, n and the other
photometric parameters are RANDOMIZED (RelightRanges) rather than fitted to the dataset's renderer:
the goal is a model that copes with a spread of lighting physics, not a copy of one simulator.

Verified on the images: morning (azimuth ~90) = sun from image-right, evening (~270) = image-left,
camera roll 0 everywhere in train/val. Morning frames are therefore mirrored into canonical form.

No external elevation data is used anywhere (it would leak the labels); everything comes from
the image itself.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter, uniform_filter1d

from .config import DATA_DIR


# ---------------------------------------------------------------- frames
def stitch(quads) -> np.ndarray:
    """4 crops (quadrant 0=TL, 1=TR, 2=BL, 3=BR) -> one 512x512 float32 frame."""
    q = np.asarray(quads, np.float32)
    return np.block([[q[0], q[1]], [q[2], q[3]]])


def split_crops(frame: np.ndarray) -> np.ndarray:
    """512x512 frame -> (4, 256, 256) crops in quadrant order."""
    return np.stack([frame[:256, :256], frame[:256, 256:], frame[256:, :256], frame[256:, 256:]])


def load_frames(split: str, frames=None):
    """Float radiance frames (F, 512, 512) and one metadata row per frame."""
    X = np.load(DATA_DIR / split / "X.npy", mmap_mode="r")
    idx = pd.read_csv(DATA_DIR / split / "index.csv")
    assert (idx.quadrant.to_numpy() == np.tile(np.arange(4), len(idx) // 4)).all(), "crops not in frame order"
    meta = idx.iloc[::4].reset_index(drop=True)
    sel = np.arange(len(meta)) if frames is None else np.asarray(frames)
    imgs = np.stack([stitch(X[4 * f:4 * f + 4]) for f in sel])
    return imgs, meta.iloc[sel].reset_index(drop=True)


def sun_from_right(azimuth_deg: float) -> bool:
    return azimuth_deg < 180.0                                      # morning pass


def canonicalize(img: np.ndarray, azimuth_deg: float) -> np.ndarray:
    """Mirror so the sun is at column 0. Its own inverse."""
    return img[..., ::-1] if sun_from_right(azimuth_deg) else img


# ---------------------------------------------------------------- forward model
def cast_shadow(h: np.ndarray, gsd: float, e_deg: float, soft_deg: float = 0.26, samples: int = 5) -> np.ndarray:
    """Fraction of the sun disk hidden by terrain upstream (toward column 0), per pixel.
    O(width) horizon walk, vectorised over rows; soft edges by averaging elevations e +- soft_deg."""
    es = [e_deg] if soft_deg <= 0 else np.linspace(e_deg - soft_deg, e_deg + soft_deg, samples)
    frac = np.zeros(h.shape, np.float32)
    for e in es:
        drop = gsd * np.tan(np.radians(e))                          # how much the shadow line falls per px
        horizon = np.full(h.shape[:-1], -np.inf, np.float32)
        for x in range(h.shape[-1]):
            frac[..., x] += horizon > h[..., x]
            horizon = np.maximum(horizon, h[..., x]) - drop
    return frac / len(es)


def render(h: np.ndarray, gsd: float, e_deg: float, n: float = 2.0, albedo: float = 1.0, floor: float = 0.0,
           soft_deg: float = 0.26) -> np.ndarray:
    """Brightness of a height map (canonical orientation) lit at elevation e."""
    s = np.arctan(np.gradient(h, gsd, axis=-1))
    shade = np.maximum(np.sin(np.radians(e_deg) + s), 0.0) ** n
    return albedo * shade * (1.0 - cast_shadow(h, gsd, e_deg, soft_deg)) + floor


# ---------------------------------------------------------------- inversion + relighting
@dataclass
class RelightParams:
    n: float = 2.0              # brightness exponent, I ~ sin^n(e + s)
    floor_frac: float = 0.02    # shadow floor (indirect light) as a fraction of the flat-ground level
    shadow_frac: float = 0.12   # source pixels darker than this x flat level count as shadow
    # flat_win / hp_km: validated on synthetic terrain with KNOWN heights (our own physics model,
    # independent of the dataset's renderer): shadow IoU 0.38-0.54 -> 0.74-0.84 vs 31 px / 3 km, because
    # a window smaller than the craters cancels their relief (docs/5_relighting.md section 6.2-6.3)
    flat_win: int = 127         # px, local "flat ground" level (mean of lit pixels)
    hp_km: float = 8.0          # high-pass window for the recovered height, km
    smooth_rows: int = 5        # vertical smoothing of the height against row streaks, px
    max_slope_deg: float = 40.0 # cap on recovered slopes; overexposed pixels otherwise make height spikes
                                # that cast thin streak shadows along one row (lunar walls rarely exceed ~35)
    soft_deg: float = 0.26      # sun-disk radius for soft shadow edges
    relief_gain: float = 1.0    # scale on recovered relief (photoclinometry has a systematic scale error)
    floor_dims: bool = True     # indirect light dims with the sun; False = first version (ablation only)


def relight_canonical(img: np.ndarray, e1: float, e2: float, gsd: float, p: RelightParams = RelightParams(),
                      steps: dict | None = None):
    """Relight one canonical frame from elevation e1 to e2 (degrees), lower or higher. Returns
    (image, diagnostics). When raising the sun, pixels in the source's shadows stay dark.
    Pass a dict as `steps` to receive the intermediate arrays (for figures and debugging)."""
    img = img.astype(np.float32)
    rough = np.median(img)
    lit_guess = img > p.shadow_frac * rough
    # local flat-ground level = mean of lit pixels in a window (normalised convolution)
    num = uniform_filter(np.where(lit_guess, img, 0), p.flat_win)
    den = uniform_filter(lit_guess.astype(np.float32), p.flat_win)
    flat = np.where(den > 0.05, num / np.maximum(den, 1e-6), rough)
    floor = p.floor_frac * flat
    shadow = img < p.shadow_frac * flat                             # source shadow: slope unknown

    # brightness -> slope along the sun direction
    R = np.clip((img - floor) / np.maximum(flat - floor, 1e-6), 0, None)
    arg = R ** (1.0 / p.n) * np.sin(np.radians(e1))
    clipped = arg > 1.0                                             # brighter than any slope can explain
    s = np.arcsin(np.clip(arg, -1.0, 1.0)) - np.radians(e1)
    s = np.clip(s, -np.radians(p.max_slope_deg), np.radians(p.max_slope_deg))
    tan_s = np.where(shadow, -np.tan(np.radians(e1)), np.tan(s))   # in shadow: follow the grazing line

    # slope -> height, then keep only local relief (removes drift from albedo / flat-field errors)
    h = np.cumsum(tan_s * gsd, axis=-1)
    h = h - uniform_filter1d(h, max(3, int(p.hp_km * 1000 / gsd)), axis=-1, mode="nearest")
    if p.smooth_rows > 1:
        h = uniform_filter1d(h, p.smooth_rows, axis=0, mode="nearest")
    h = h * p.relief_gain

    # re-render at e2: stronger shading, self-shadow, cast shadows from the recovered relief
    shade = (np.maximum(np.sin(np.radians(e2) + s), 0.0) / np.sin(np.radians(e1))) ** p.n
    shade = np.where(shadow, 0.0, shade)
    cast = cast_shadow(h, gsd, e2, p.soft_deg)
    dim = (np.sin(np.radians(e2)) / np.sin(np.radians(e1))) ** p.n if p.floor_dims else 1.0
    out = (flat - floor) * shade * (1.0 - cast) + floor * dim
    diag = {"source_shadow": float(shadow.mean()), "clipped": float(clipped.mean()),
            "cast_shadow": float((cast > 0.5).mean()), "relief_m_std": float(h.std())}
    if steps is not None:
        steps.update(input=img, flat=flat, ratio=R, slope_deg=np.degrees(s), source_shadow=shadow,
                     relief_m=h, cast=cast, shade=shade, output=out)
    return out, diag


@dataclass
class RelightRanges:
    """Domain randomization: every relit copy draws its own physically plausible photometry, so the
    model learns to cope with a spread of lighting physics instead of one renderer's quirks.
    Ranges come from physics and landing operations, NOT from fitting the dataset's renderer:
      n           1 = lunar-Lambert / Lommel-Seeliger behaviour at low sun (I ~ cos i);
                  2 = a renderer that applies cos i twice. Both plausible -> sample between.
      relief_gain photoclinometry's known relief-scale error (10-20 %+) -> +-30 %
      floor_frac  indirect light in shadows: none (airless body, single scattering) to a few %
      e2          general lighting randomization: 2-40 deg, lower OR higher than the source sun
                  (grazing light to fairly high sun, beyond both ends of the 10-30 deg training data).
                  Raising the sun keeps the source's shadows dark (their content is unknown), so
                  > 40 deg is left out: the images would become physically inconsistent.
    The inversion settings (flat_win, hp_km, max_slope_deg) stay fixed: they were validated on
    synthetic terrain with known heights (analysis/relight_synthetic_test.py)."""
    n: tuple = (1.0, 2.0)
    relief_gain: tuple = (0.7, 1.3)
    floor_frac: tuple = (0.0, 0.05)
    e2: tuple = (2.0, 40.0)

    def sample(self, rng: np.random.Generator, e1: float):
        """Random (RelightParams, e2) for a frame lit at e1 (e2 may be lower or higher than e1)."""
        p = RelightParams(n=float(rng.uniform(*self.n)), relief_gain=float(rng.uniform(*self.relief_gain)),
                          floor_frac=float(rng.uniform(*self.floor_frac)))
        return p, float(rng.uniform(*self.e2))


def relight_frame(frame: np.ndarray, meta_row, e2: float, p: RelightParams = RelightParams()):
    """Relight one stitched frame (any orientation) to elevation e2; same sun azimuth."""
    c = canonicalize(frame, meta_row.sun_azimuth_deg)
    out, diag = relight_canonical(c, float(meta_row.sun_elevation_deg), e2, float(meta_row.gsd_m_px), p)
    return canonicalize(out, meta_row.sun_azimuth_deg), diag
