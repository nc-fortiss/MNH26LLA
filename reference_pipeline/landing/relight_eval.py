"""Quantitative, network-free comparison of relit frames with REAL low-sun frames of the same ground.

For a pair (high-sun frame, low-sun frame of overlapping ground, same sun side) we relight the
high-sun frame to the low frame's elevation, align it onto the real one, and measure on the
overlap -- after the same per-image p99 normalisation the model sees:

  r              Pearson correlation of pixel values (needs good alignment)
  ssim           structural similarity (local means, contrasts, structure)
  shadow_iou     overlap of the shadow masks (normalised value < SHADOW_T)
  shadow_share   shadow fraction of the candidate minus that of the real frame (0 = same amount)
  shadow_len     median shadow run length along the sun direction, candidate / real (1 = same);
                 shadow length is proportional to relief, so this pins down the relief scale
  hist_w1        Wasserstein distance between the brightness histograms (alignment-free)
"""
import numpy as np
import pandas as pd
from scipy.ndimage import shift as nd_shift
from scipy.ndimage import zoom
from scipy.stats import wasserstein_distance
from skimage.metrics import structural_similarity
from skimage.registration import phase_cross_correlation

from .config import DATA_DIR
from .relight import canonicalize, load_frames

SHADOW_T = 0.05
KM_PER_DEG = np.pi * 1737.4 / 180


def norm(img):
    return np.clip(img / np.percentile(img[np.isfinite(img)], 99), 0, 1)


def find_pairs(split: str, max_km: float = 5.0, min_sun_diff: float = 7.0, max_low_sun: float = 14.0,
               same_side: bool = True, k: int | None = None):
    """(high_idx, low_idx, centre distance km) frame pairs sharing most of their ground."""
    fr = pd.read_csv(DATA_DIR / split / "index.csv").iloc[::4].reset_index(drop=True)
    lat, lon = fr.center_lat_deg.to_numpy(), fr.center_lon_deg.to_numpy()
    d = np.hypot((lat[:, None] - lat[None]) * KM_PER_DEG,
                 (lon[:, None] - lon[None]) * np.cos(np.radians(lat))[:, None] * KM_PER_DEG)
    e = fr.sun_elevation_deg.to_numpy(); side = np.asarray(fr.pass_side, str)
    ok = (d < max_km) & (e[:, None] - e[None] > min_sun_diff) & (e[None] < max_low_sun)
    ok &= (side[:, None] == side[None]) if same_side else (side[:, None] != side[None])
    pairs = sorted(((int(i), int(j), float(d[i, j])) for i, j in zip(*np.nonzero(ok))), key=lambda t: t[2])
    used, out = set(), []                                           # each frame in at most one pair
    for i, j, dist in pairs:
        if i not in used and j not in used:
            out.append((i, j, dist)); used |= {i, j}
    return out[:k]


class Alignment:
    """Maps images in the high-sun frame's pixel grid onto the low-sun frame's grid:
    rescale by the GSD ratio (different altitude), then translate (phase correlation)."""

    def __init__(self, hi, lo, gsd_hi, gsd_lo):
        self.scale = gsd_hi / gsd_lo                                # hi px are this many lo px
        self.size = lo.shape
        mov = norm(self._rescale(hi))
        mov = np.where(np.isfinite(mov), mov, np.nanmedian(mov))       # empty border after rescaling
        self.shift, err, _ = phase_cross_correlation(norm(lo), mov, upsample_factor=4)
        self.error = float(err)

    def _rescale(self, img):
        z = zoom(img, self.scale, order=1)
        out = np.full(self.size, np.nan, np.float32)                # centre the rescaled image
        h, w = min(z.shape[0], self.size[0]), min(z.shape[1], self.size[1])
        zy, zx = (z.shape[0] - h) // 2, (z.shape[1] - w) // 2
        oy, ox = (self.size[0] - h) // 2, (self.size[1] - w) // 2
        out[oy:oy + h, ox:ox + w] = z[zy:zy + h, zx:zx + w]
        return out

    def __call__(self, img):
        return nd_shift(self._rescale(img), self.shift, order=1, mode="constant", cval=np.nan)


def _runs(mask_rows):
    """Lengths of consecutive True runs along each row."""
    lengths = []
    for row in mask_rows:
        d = np.diff(np.r_[0, row.astype(np.int8), 0])
        lengths.extend(np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0])
    return np.asarray(lengths)


def pair_metrics(cand, real, azimuth_deg: float, margin: int = 48) -> dict:
    """Compare an aligned candidate (NaN outside the overlap) with the real low-sun frame."""
    c, r = canonicalize(cand, azimuth_deg), canonicalize(real, azimuth_deg)   # sun at column 0
    valid = np.isfinite(c)
    valid[:, :margin] = False                                       # sun-side margin: no upstream terrain
    rows, cols = np.nonzero(valid.any(1))[0], np.nonzero(valid.any(0))[0]
    box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    v = valid[box]
    # normalise both over the SAME overlap, then fill the rest identically (excluded below)
    cn = np.where(v, norm(np.where(valid, c, np.nan))[box], 0.0)
    rn = np.where(v, norm(np.where(valid, r, np.nan))[box], 0.0)
    sc, sr = (cn < SHADOW_T) & v, (rn < SHADOW_T) & v
    run_c, run_r = _runs(sc), _runs(sr)
    _, ssim_map = structural_similarity(cn, rn, data_range=1.0, full=True)
    return {
        "r": float(np.corrcoef(cn[v], rn[v])[0, 1]),
        "ssim": float(ssim_map[v].mean()),
        "shadow_iou": float((sc & sr).sum() / max((sc | sr).sum(), 1)),
        "shadow_share": float(sc[v].mean() - sr[v].mean()),
        "shadow_len": float(np.median(run_c) / np.median(run_r)) if len(run_c) and len(run_r) else np.nan,
        "hist_w1": float(wasserstein_distance(cn[v], rn[v])),
    }


def load_pair(split: str, i: int, j: int):
    imgs, m = load_frames(split, frames=[i, j])
    return imgs[0], imgs[1], m.iloc[0], m.iloc[1]
