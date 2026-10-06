"""Optional: add relit copies of some crops to any train-ready dataset.

    python -m preprocess.relight.build --source /work/.cache/landing/rotation/combined/base_soft75

Writes <landing cache>/relight/<source name>_relit/{train,val}/: train = all source crops, then
relit copies of a random `--fraction` of them (labels copied unchanged); val = the source's val.
Train-ready:
    LANDING_CACHE=/work/.cache/landing/relight/base_soft75_relit python train.py --augment none

Each crop's real sun elevation comes from the original index.csv. Source row r belongs to original
crop r % 5972, which holds for the plain cache and for every rotation dataset (their rows are
blocks of 5972 in the original order).
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..rotation._common import CACHE_DIR, DATA_DIR, open_out, write_meta
from .relight import pick_target, relight_uint8

CHUNK = 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="train-ready dataset dir (has train/ and val/)")
    ap.add_argument("--fraction", type=float, default=0.25, help="share of source crops to add a relit copy of")
    ap.add_argument("--sun", type=float, nargs=2, default=(4.0, 10.0), help="target sun elevation range, degrees")
    ap.add_argument("--max-k", type=float, default=4.0, help="cap on the contrast stretch (see README)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or CACHE_DIR.parent / "relight" / f"{args.source.name}_relit"

    sun = pd.read_csv(DATA_DIR / "train" / "index.csv")["sun_elevation_deg"].to_numpy()
    n_orig = len(sun)
    x_src = np.load(args.source / "train" / "x.npy", mmap_mode="r")
    y_src, v_src = np.load(args.source / "train" / "y.npy"), np.load(args.source / "train" / "valid.npy")
    if len(x_src) % n_orig:
        raise SystemExit(f"{len(x_src)} source crops is not a multiple of {n_orig}: can't find their sun elevation")

    rng = np.random.default_rng(args.seed)
    rows = np.sort(rng.choice(len(x_src), round(args.fraction * len(x_src)), replace=False))
    e = sun[rows % n_orig]
    e_new, k = np.array([pick_target(ei, args.sun, args.max_k, rng) for ei in e]).T
    total = len(x_src) + len(rows)
    print(f"source: {args.source} ({len(x_src)} crops)\nout:    {out}\n"
          f"+ {len(rows)} relit copies = {total} crops; k median {np.median(k):.2f}, max {k.max():.2f}")

    x = open_out(out / "train" / "x.npy", total, x_src.shape[1])
    for a in range(0, len(x_src), CHUNK):
        b = min(a + CHUNK, len(x_src))
        x[a:b] = x_src[a:b]
    t0 = time.time()
    for j, (r, kj) in enumerate(zip(rows, k)):
        x[len(x_src) + j] = relight_uint8(np.asarray(x_src[r]), kj)
        if (j + 1) % 5000 == 0 or j + 1 == len(rows):
            print(f"  {j + 1}/{len(rows)} relit, {time.time() - t0:.0f}s")
    x.flush()
    y, v = np.concatenate([y_src, y_src[rows]]), np.concatenate([v_src, v_src[rows]])
    np.save(out / "train" / "y.npy", y)
    np.save(out / "train" / "valid.npy", v)
    shutil.copytree(args.source / "val", out / "val", dirs_exist_ok=True)

    write_meta(out / "meta.json", {
        "what": "source dataset + relit copies of a random subset (labels unchanged)",
        "source": str(args.source), "source_crops": len(x_src), "relit_crops": len(rows), "train_crops": total,
        "fraction": args.fraction, "sun_range_deg": list(args.sun), "max_k": args.max_k, "seed": args.seed,
        "k_median": float(np.median(k)), "share_capped_by_max_k": float(np.mean(np.isclose(k, args.max_k))),
        "relit_rows": [len(x_src), total],
        "source_row": rows.tolist(), "sun_deg": e.round(3).tolist(),
        "sun_target_deg": e_new.round(3).tolist(), "k": k.round(4).tolist(),
    })


if __name__ == "__main__":
    main()
