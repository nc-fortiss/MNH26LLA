"""The two rotation types. Works on raw float radiance; normalise the result afterwards.

Type A, exact:      90-degree steps + mirror of an original crop. Lossless, every pixel kept.
Type B, from frame: any angle. Rotate the whole 512x512 frame and cut a 256x256 crop whose
                    rotated footprint stays inside the frame, so no corner is ever empty.

Conventions: pixel centres sit at integer coordinates, angles are degrees counter-clockwise as
displayed (angle 90 equals np.rot90 with k=1), and a mirror is applied after the rotation.
Labels follow the dataset rule landable = clearance >= 500 m and are never interpolated. A
rotated cell lies on several original cells; it keeps their majority label only if at least
`min_agreement` of its area agrees (STRICT = all of it, SOFT = 75 %), otherwise valid = 0 and the
loss ignores it.
"""
import numpy as np
from scipy.ndimage import map_coordinates

from .frames import CELL, CROP, CROP_CELLS, FRAME, quadrant_center

LANDABLE_CLEARANCE_M = 500.0
STRICT, SOFT = 1.0, 0.75             # min_agreement of the two labelling rules
RULES = {"strict": STRICT, "soft75": SOFT}
_HALF = (CROP - 1) / 2              # 127.5: crop centre to outermost pixel centre


def _cos_sin(angle: float) -> tuple[float, float]:
    t = np.radians(angle)
    c, s = np.cos(t), np.sin(t)
    snap = lambda v: 0.0 if abs(v) < 1e-12 else float(v)    # exact at multiples of 90 degrees
    return snap(c), snap(s)


def safe_halfwidth(angle: float) -> float:
    """How far (in pixels) a crop rotated by `angle` reaches from its centre along rows/cols.
    127.5 at 0 degrees, ~180.3 at 45 degrees."""
    c, s = _cos_sin(angle)
    return _HALF * (abs(c) + abs(s))


def clamp_center(quadrant: int, angle: float, rng=None, jitter: float = 0.0) -> tuple[float, float]:
    """Crop centre for Type B: the quadrant's own centre (+ optional random jitter), pulled
    just far enough inwards that the rotated crop stays inside the frame."""
    r, c = quadrant_center(quadrant)
    if jitter and rng is not None:
        r, c = r + rng.uniform(-jitter, jitter), c + rng.uniform(-jitter, jitter)
    hw = safe_halfwidth(angle)
    lo, hi = hw, (FRAME - 1) - hw
    return float(np.clip(r, lo, hi)), float(np.clip(c, lo, hi))


def _offsets_to_frame(du, dv, angle: float, center) -> tuple[np.ndarray, np.ndarray]:
    """Offsets (du, dv) from the output crop centre -> (row, col) in frame coordinates."""
    c, s = _cos_sin(angle)
    return center[0] + c * du + s * dv, center[1] - s * du + c * dv


def crop_coords(angle: float, center) -> np.ndarray:
    """(2, 256, 256) frame pixel coordinates that each output pixel samples from."""
    d = np.arange(CROP) - _HALF
    du, dv = np.meshgrid(d, d, indexing="ij")
    return np.stack(_offsets_to_frame(du, dv, angle, center))


def cell_agreement(y_grid: np.ndarray, valid_grid: np.ndarray, coords: np.ndarray):
    """For each output cell, look at the original cell under every one of its 256 pixels.
    Returns majority label (16, 16) uint8, agreement = share of pixels on original cells with that
    label (0.5..1), and all_valid = every touched original cell is valid."""
    idx = np.clip(np.floor((coords + 0.5) / CELL).astype(int), 0, y_grid.shape[0] - 1)
    # (2, 256, 256) -> (2, 16, 16, 256): the 256 pixels of every output cell side by side
    idx = idx.reshape(2, CROP_CELLS, CELL, CROP_CELLS, CELL).transpose(0, 1, 3, 2, 4).reshape(2, CROP_CELLS, CROP_CELLS, -1)
    landable = y_grid[idx[0], idx[1]].mean(axis=-1)
    majority = (landable >= 0.5).astype(np.uint8)
    agreement = np.maximum(landable, 1 - landable)
    all_valid = valid_grid[idx[0], idx[1]].min(axis=-1) > 0
    return majority, agreement, all_valid


def apply_rule(majority, agreement, all_valid, min_agreement: float):
    """Keep a cell only if at least `min_agreement` of it agrees and everything under it is valid.
    Dropped cells get valid = 0 (and y = 0, which the loss never looks at). Returns (y, valid)."""
    keep = (agreement >= min_agreement - 1e-9) & all_valid
    return np.where(keep, majority, 0).astype(np.uint8), keep.astype(np.uint8)


def exact(crop: np.ndarray, clear: np.ndarray, valid: np.ndarray, k: int, flip: bool):
    """Type A: rotate one crop and its 16x16 grids by k*90 degrees, then mirror if `flip`.
    Returns (crop, y, valid)."""
    out = [np.rot90(a, k) for a in (crop, clear, valid)]
    if flip:
        out = [np.fliplr(a) for a in out]
    img, clr, val = (np.ascontiguousarray(a) for a in out)
    return img, (clr >= LANDABLE_CLEARANCE_M).astype(np.uint8), val.astype(np.uint8)


def from_frame_rules(frame: np.ndarray, clear_grid: np.ndarray, valid_grid: np.ndarray,
                     angle: float, center, flip: bool = False, rules: dict = RULES):
    """Type B: 256x256 crop centred at `center` (frame pixels), rotated by `angle`, labelled under
    every rule in `rules` ({name: min_agreement}). The image is computed once (bilinear).
    Returns (crop, {name: (y, valid)})."""
    coords = crop_coords(angle, center)
    if coords.min() < -1e-6 or coords.max() > FRAME - 1 + 1e-6:
        raise ValueError(f"angle {angle} at centre {center} reads outside the frame")
    img = map_coordinates(frame, coords, order=1, mode="nearest")
    cells = cell_agreement((clear_grid >= LANDABLE_CLEARANCE_M).astype(np.uint8), valid_grid, coords)
    labels = {name: apply_rule(*cells, t) for name, t in rules.items()}
    if flip:
        img = np.fliplr(img)
        labels = {name: (np.fliplr(y), np.fliplr(v)) for name, (y, v) in labels.items()}
    return (np.ascontiguousarray(img, dtype=np.float32),
            {name: (np.ascontiguousarray(y), np.ascontiguousarray(v)) for name, (y, v) in labels.items()})


def from_frame(frame, clear_grid, valid_grid, angle: float, center, flip: bool = False,
               min_agreement: float = STRICT):
    """Type B under a single rule. Returns (crop, y, valid)."""
    img, labels = from_frame_rules(frame, clear_grid, valid_grid, angle, center, flip, {"rule": min_agreement})
    return (img, *labels["rule"])
