"""Precompute physically relit copies of every frame (domain randomization, see landing/relight.py).

    python precompute_relit.py                     # train: 2 copies per frame, val: 1 copy
    python precompute_relit.py --copies 3 --workers 16

Each copy draws its OWN photometric parameters and target sun elevation from RelightRanges
(n 1-2, relief gain 0.7-1.3, shadow floor 0-5 %, sun 3-15 deg, at least 3 deg below the source).
Nothing is fitted to the dataset's renderer. Whole 512x512 frames are relit, then split into the
4 crops and p99-normalised to uint8 exactly like the normal training input. Labels don't change.

Output: CACHE_DIR/relit/<split>/x.npy  uint8 (copies, n_crops, 256, 256), same crop order as the
release, plus meta.csv with the drawn parameters (relit = False where the source sun was already
too low to lower it by 3 deg; those copies are the original crop).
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
_X = _META = None


def _init(split):
    global _X, _META
    _X = np.load(DATA_DIR / split / "X.npy", mmap_mode="r")
    _META = pd.read_csv(DATA_DIR / split / "index.csv").iloc[::4].reset_index(drop=True)


def _relight_one(job):
    """One frame, all copies. Seeded per (split, frame, copy) -> reproducible and order-independent."""
    split_seed, f, copies = job
    frame, row = stitch(_X[4 * f:4 * f + 4]), _META.iloc[f]
    crops, meta = [], []
    for k in range(copies):
        rng = np.random.default_rng([split_seed, f, k])
        drawn = RANGES.sample(rng, float(row.sun_elevation_deg))
        if drawn is None:
            img, info = frame, {"relit": False, "e2": float(row.sun_elevation_deg), "n": np.nan,
                                "relief_gain": np.nan, "floor_frac": np.nan}
        else:
            p, e2 = drawn
            img, _ = relight_frame(frame, row, e2, p)
            info = {"relit": True, "e2": e2, "n": p.n, "relief_gain": p.relief_gain, "floor_frac": p.floor_frac}
        crops.append(to_uint8(split_crops(img)))
        meta.append({"frame": f, "copy": k, "e1": float(row.sun_elevation_deg), **info})
    return f, np.stack(crops), meta


def run(split: str, copies: int, workers: int, seed: int):
    out = CACHE_DIR / "relit" / split
    out.mkdir(parents=True, exist_ok=True)
    n_frames = len(pd.read_csv(DATA_DIR / split / "index.csv")) // 4
    x = np.lib.format.open_memmap(out / "x.npy", "w+", np.uint8, (copies, 4 * n_frames, 256, 256))
    rows, t0 = [], time.time()
    split_seed = seed * 10 + (0 if split == "train" else 1)
    with Pool(workers, initializer=_init, initargs=(split,)) as pool:
        for done, (f, crops, meta) in enumerate(pool.imap_unordered(_relight_one, [(split_seed, f, copies) for f in range(n_frames)]), 1):
            x[:, 4 * f:4 * f + 4] = crops
            rows += meta
            if done % 100 == 0 or done == n_frames:
                el = time.time() - t0
                print(f"{split}: {done}/{n_frames} frames, {el / 60:.1f} min, ETA {el / done * (n_frames - done) / 60:.1f} min", flush=True)
    x.flush()
    meta = pd.DataFrame(rows).sort_values(["copy", "frame"])
    meta.to_csv(out / "meta.csv", index=False)
    print(f"{split}: wrote {out} | relit share {meta.relit.mean():.0%} | e2 {meta.e2[meta.relit].min():.1f}-"
          f"{meta.e2[meta.relit].max():.1f} deg, median {meta.e2[meta.relit].median():.1f}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--copies", type=int, default=2, help="relit copies per TRAIN frame (val gets 1)")
    a.add_argument("--workers", type=int, default=16)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--splits", nargs="+", default=["train", "val"])
    args = a.parse_args()
    for s in args.splits:
        run(s, args.copies if s == "train" else 1, args.workers, args.seed)
