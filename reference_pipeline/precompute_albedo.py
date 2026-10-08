"""Albedo test sets for landing/stress.py: rotated val (precompute_frames.py --val) times an albedo map.

    python precompute_albedo.py                                   # synthetic set only
    python precompute_albedo.py --clementine <path to .tif>       # + real lunar albedo patches (needs tifffile)

The training data most likely has uniform albedo (rendered over an elevation model). These sets
test whether a model mistakes dark or bright ground for relief: brightness = albedo x shading, so
the labels don't change.

albedo_blobs  our own synthetic albedo, from a DIFFERENT generator than the training augmentation
              (landing.data.albedo_field: smooth fractal mottling + one soft boundary): 3-12
              sharp-edged elliptical patches (dark halos, bright ejecta), each changing the
              log-albedo by +-0.15..0.6, slightly blurred. A test from the training generator itself
              would flatter models trained with it.
albedo_real   a real albedo map: the Clementine UVVIS 750 nm global mosaic (USGS, 118 m/px,
              photometrically normalized; residual shading from the normalization remains). Each
              val crop (~15 km) gets its own random 128 x 128 px window (~15 km, |lat| < 60 deg,
              no gaps), divided by its mean and upsampled to 256 x 256.
Output: CACHE_DIR/stress_frame/val/albedo_<name>.npy (uint8), labels = the rotated set's.
"""
import argparse

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from landing.config import CACHE_DIR

FRAME = CACHE_DIR / "stress_frame" / "val"


def renorm(f: np.ndarray) -> np.ndarray:
    """Per-crop p99 normalisation to uint8, as for every model input."""
    p99 = np.percentile(f, 99)
    return np.round(np.clip(f / max(p99, 1e-3), 0, 1) * 255).astype(np.uint8)


def blobs(rng) -> np.ndarray:
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    g = np.zeros((256, 256), np.float32)
    for _ in range(rng.integers(3, 13)):
        cy, cx = rng.uniform(-30, 286, 2)
        a, b = rng.uniform(10, 90, 2)
        th = rng.uniform(0, np.pi)
        u = ((xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)) / a
        v = (-(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)) / b
        g += (u ** 2 + v ** 2 <= 1) * rng.choice([-1, 1]) * rng.uniform(0.15, 0.6)
    return np.exp(gaussian_filter(g, 1.5))


def clementine_patches(path: str, n: int, rng) -> np.ndarray:
    import tifffile                                                 # the mosaic is uncompressed: memory-map it
    m = tifffile.memmap(path)
    h, w = m.shape                                                  # equirectangular, 90 N .. 90 S
    rows = (int(h * (90 - 60) / 180), int(h * (90 + 60) / 180) - 128)
    out = []
    while len(out) < n:
        r, c = rng.integers(*rows), rng.integers(0, w - 128)
        p = np.asarray(m[r:r + 128, c:c + 128], np.float32)
        if (p == 0).any() or (p >= 255).mean() > 0.001:             # gaps or saturation
            continue
        out.append(zoom(p / p.mean(), 2, order=1))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clementine", default=None, help="path to Lunar_Clementine_UVVIS_750nm_Global_Mosaic_118m_v2.1.tif")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-blobs", action="store_true", help="keep an existing albedo_blobs set")
    a = ap.parse_args()
    x = np.load(FRAME / "rot.npy").astype(np.float32)
    if not a.skip_blobs:
        rng = np.random.default_rng([a.seed, 11])
        out = np.stack([renorm(xi * blobs(rng)) for xi in x])
        np.save(FRAME / "albedo_blobs.npy", out)
        print(f"albedo_blobs: {len(out)} crops -> {FRAME}")
    if a.clementine:
        fields = clementine_patches(a.clementine, len(x), np.random.default_rng([a.seed, 12]))
        log = np.log(fields)
        print(f"Clementine patches: log-albedo std within a crop, median {np.median(log.std(axis=(1, 2))):.3f}, "
              f"p90 {np.percentile(log.std(axis=(1, 2)), 90):.3f}")
        out = np.stack([renorm(xi * f) for xi, f in zip(x, fields)])
        np.save(FRAME / "albedo_real.npy", out)
        print(f"albedo_real: {len(out)} crops -> {FRAME}")


if __name__ == "__main__":
    main()
