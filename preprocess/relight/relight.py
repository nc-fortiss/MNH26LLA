"""Contrast relighting: make a crop look as if the sun were lower.

For gentle slopes, brightness relative to flat ground is about 1 + cot(e) * slope (linear
photoclinometry, Lambertian surface). A lower sun only scales the deviations from the flat-ground
level, by k = cot(e_new) / cot(e). So we stretch each pixel's distance from the crop's median by k,
clip at 0 (new self-shadows) and renormalise like the pipeline (per-crop p99, clip to [0, 1]).
Labels don't change: the terrain is the same.
"""
import numpy as np


def stretch_factor(e: float, e_new: float) -> float:
    """k = cot(e_new) / cot(e). > 1 when the new sun is lower."""
    return float(np.tan(np.radians(e)) / np.tan(np.radians(e_new)))


def pick_target(e: float, sun_range: tuple[float, float], max_k: float, rng) -> tuple[float, float]:
    """Random target elevation in sun_range; if that would stretch by more than max_k, raise the
    target until k == max_k. Returns (e_new, k)."""
    e_new = float(rng.uniform(*sun_range))
    k = stretch_factor(e, e_new)
    if k > max_k:
        e_new, k = float(np.degrees(np.arctan(np.tan(np.radians(e)) / max_k))), float(max_k)
    return e_new, k


def relight(x: np.ndarray, k: float) -> np.ndarray:
    """x: one normalised crop, float in [0, 1]. Returns the relit crop, renormalised to [0, 1]."""
    m = np.median(x)                                      # rough flat-ground level
    y = np.clip(m + k * (x - m), 0, None)                 # stretch; slopes facing away go black
    return np.clip(y / max(np.percentile(y, 99), 1e-6), 0, 1)


def relight_uint8(x: np.ndarray, k: float) -> np.ndarray:
    """Same as relight() for a uint8 crop from the cache (0..255)."""
    return np.round(relight(x.astype(np.float32) / 255, k) * 255).astype(np.uint8)
