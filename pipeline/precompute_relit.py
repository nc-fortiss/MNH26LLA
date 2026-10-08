"""Precompute physically relit copies of every frame (domain randomization, see landing/relight.py).

    python precompute_relit.py                     # train: 2 random copies per frame (for training)
    python precompute_relit.py --sweep             # val at fixed sun elevations (for evaluation)

Training copies: each draws its OWN photometric parameters and target sun elevation from
RelightRanges (n 1-2, relief gain 0.7-1.3, shadow floor 0-5 %, sun 2-40 deg, lower or higher than
the source). Nothing is fitted to the dataset's renderer.

Sweep (val only): every frame relit to each elevation in landing.stress.SWEEP, photometry still
randomized per frame (seeded). Used by landing/stress.py for the lighting robustness sweep.

Whole 512x512 frames are relit, then split into the 4 crops and p99-normalised to uint8 exactly
like the normal training input. Labels don't change.

Output: CACHE_DIR/relit/train/x.npy  uint8 (copies, n_crops, 256, 256) + meta.csv
        CACHE_DIR/relit_sweep/val/e<E>.npy  uint8 (n_crops, 256, 256) per sweep elevation E
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from landing.config import CACHE_DIR, DATA_DIR
from landing.preprocess import to_uint8
from landing.relight import RelightRanges, relight_frame, split_crops, stitch

RANGES = RelightRanges()
SWEEP = (2, 5, 10, 20, 30, 40)            # same grid as landing/stress.py (kept TF-free here)
_X = _META = None


def _init(split):
    global _X, _META
    _X = np.load(DATA_DIR / split / "X.npy", mmap_mode="r")
    _META = pd.read_csv(DATA_DIR / split / "index.csv").iloc[::4].reset_index(drop=True)


def _relight_one(job):
    """One frame, all random copies. Seeded per (split, frame, copy): reproducible, order-independent."""
    split_seed, f, copies = job
    frame, row = stitch(_X[4 * f:4 * f + 4]), _META.iloc[f]
    crops, meta = [], []
    for k in range(copies):
        p, e2 = RANGES.sample(np.random.default_rng([split_seed, f, k]), float(row.sun_elevation_deg))
        img, _ = relight_frame(frame, row, e2, p)
        crops.append(to_uint8(split_crops(img)))
        meta.append({"frame": f, "copy": k, "e1": float(row.sun_elevation_deg), "e2": e2, "n": p.n,
                     "relief_gain": p.relief_gain, "floor_frac": p.floor_frac})
    return f, np.stack(crops), meta


def _sweep_one(job):
    """One frame relit to every sweep elevation (photometry drawn per frame and elevation)."""
    seed, f = job
    frame, row = stitch(_X[4 * f:4 * f + 4]), _META.iloc[f]
    out = []
    for e2 in SWEEP:
        p, _ = RANGES.sample(np.random.default_rng([seed, f, e2]), float(row.sun_elevation_deg))
        out.append(to_uint8(split_crops(relight_frame(frame, row, float(e2), p)[0])))
    return f, np.stack(out)                                         # (len(SWEEP), 4, 256, 256)


def _progress(name, done, total, t0):
    if done % 100 == 0 or done == total:
        el = time.time() - t0
        print(f"{name}: {done}/{total} frames, {el / 60:.1f} min, ETA {el / done * (total - done) / 60:.1f} min", flush=True)


def run(split: str, copies: int, workers: int, seed: int):
    out = CACHE_DIR / "relit" / split
    out.mkdir(parents=True, exist_ok=True)
    n_frames = len(pd.read_csv(DATA_DIR / split / "index.csv")) // 4
    x = np.lib.format.open_memmap(out / "x.npy", "w+", np.uint8, (copies, 4 * n_frames, 256, 256))
    rows, t0 = [], time.time()
    split_seed = seed * 10 + (0 if split == "train" else 1)
    with Pool(workers, initializer=_init, initargs=(split,)) as pool:
        jobs = [(split_seed, f, copies) for f in range(n_frames)]
        for done, (f, crops, meta) in enumerate(pool.imap_unordered(_relight_one, jobs), 1):
            x[:, 4 * f:4 * f + 4] = crops
            rows += meta
            _progress(split, done, n_frames, t0)
    x.flush()
    meta = pd.DataFrame(rows).sort_values(["copy", "frame"])
    meta["relit"] = True                                            # kept for landing.data.load_relit
    meta.to_csv(out / "meta.csv", index=False)
    print(f"{split}: wrote {out} | e2 {meta.e2.min():.1f}-{meta.e2.max():.1f} deg, "
          f"{(meta.e2 < meta.e1).mean():.0%} lower than the source sun")


def run_sweep(workers: int, seed: int, split: str = "val"):
    out = CACHE_DIR / "relit_sweep" / split
    out.mkdir(parents=True, exist_ok=True)
    n_frames = len(pd.read_csv(DATA_DIR / split / "index.csv")) // 4
    xs = {e: np.lib.format.open_memmap(out / f"e{e}.npy", "w+", np.uint8, (4 * n_frames, 256, 256)) for e in SWEEP}
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=(split,)) as pool:
        for done, (f, crops) in enumerate(pool.imap_unordered(_sweep_one, [(seed * 10 + 7, f) for f in range(n_frames)]), 1):
            for i, e in enumerate(SWEEP):
                xs[e][4 * f:4 * f + 4] = crops[i]
            _progress(f"sweep {split}", done, n_frames, t0)
    for x in xs.values():
        x.flush()
    print(f"sweep: wrote {out} for sun elevations {SWEEP}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--copies", type=int, default=2, help="random relit copies per train frame")
    a.add_argument("--workers", type=int, default=16)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--sweep", action="store_true", help="build the val lighting sweep instead")
    args = a.parse_args()
    if args.sweep:
        run_sweep(args.workers, args.seed)
    else:
        run("train", args.copies, args.workers, args.seed)
