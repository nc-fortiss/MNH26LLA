"""Physics relighting, build step 3: quantitative pair test (no neural network involved).

1. Same-side pairs in TRAIN: grid over the brightness exponent n and the relief gain, pick the
   setting with the best shadow IoU (shadows are what low sun is about).
2. Report that setting on VAL pairs (different ground) against "raw" (do nothing) and the
   low-sun shading augmentation, with every metric from landing/relight_eval.py.

    python analysis/relight_pair_eval.py          (akida-gpu env; CPU, ~10 min)
Writes analysis/relight_pair_eval.json.
"""
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from landing.relight import RelightParams, relight_frame  # noqa: E402
from landing.relight_eval import Alignment, find_pairs, load_pair, pair_metrics  # noqa: E402
from relight_synthetic_test import low_sun_float  # noqa: E402

MIN_ALIGNED_R = 0.7           # raw high-sun vs real low-sun correlation after alignment; below = alignment not trusted


def prepare(split, k):
    out = []
    for i, j, dist in find_pairs(split, k=k):
        hi, lo, mh, ml = load_pair(split, i, j)
        al = Alignment(hi, lo, float(mh.gsd_m_px), float(ml.gsd_m_px))
        if pair_metrics(al(hi), lo, float(ml.sun_azimuth_deg))["r"] >= MIN_ALIGNED_R:
            out.append((hi, lo, mh, ml, al, dist))
    return out


def evaluate(pairs, methods: dict) -> pd.DataFrame:
    rows = []
    for hi, lo, mh, ml, al, dist in pairs:
        e2 = float(ml.sun_elevation_deg)
        for name, fn in methods.items():
            m = pair_metrics(al(fn(hi, mh, e2)), lo, float(ml.sun_azimuth_deg))
            rows.append({"method": name, "sun_from": float(mh.sun_elevation_deg), "sun_to": e2, **m})
    return pd.DataFrame(rows)


raw = lambda hi, mh, e2: hi
lowsun = lambda hi, mh, e2: low_sun_float(hi, float(mh.sun_elevation_deg), e2)
relit = lambda p: (lambda hi, mh, e2: relight_frame(hi, mh, e2, p)[0])

if __name__ == "__main__":
    train = prepare("train", k=None)
    val = prepare("val", k=None)
    print(f"pairs with trusted alignment: train {len(train)}, val {len(val)}")
    print(f"sun: train {np.mean([p[2].sun_elevation_deg for p in train]):.1f} -> {np.mean([p[3].sun_elevation_deg for p in train]):.1f} deg, "
          f"val {np.mean([p[2].sun_elevation_deg for p in val]):.1f} -> {np.mean([p[3].sun_elevation_deg for p in val]):.1f} deg")

    # 1. fit on train
    grid = {f"n={n} gain={g}": RelightParams(n=n, relief_gain=g, soft_deg=0.0)
            for n, g in itertools.product((1.0, 1.5, 2.0, 2.5), (0.75, 1.0, 1.25, 1.5))}
    fit = evaluate(train, {k: relit(p) for k, p in grid.items()}).groupby("method").mean(numeric_only=True)
    fit = fit.sort_values("shadow_iou", ascending=False)
    print("\nTRAIN pairs, parameter grid (sorted by shadow IoU):")
    print(fit[["r", "ssim", "shadow_iou", "shadow_share", "shadow_len", "hist_w1"]].to_string(float_format=lambda v: f"{v:.3f}"))
    best = fit.index[0]

    # 2. report on val
    methods = {"raw (do nothing)": raw, "low-sun shading": lowsun,
               "relight (defaults)": relit(RelightParams()),
               f"relight best-on-train ({best})": relit(replace(grid[best], soft_deg=0.26))}
    rep = evaluate(val, methods)
    summary = rep.groupby("method", sort=False).mean(numeric_only=True)
    print("\nVAL pairs (held-out ground):")
    print(summary[["r", "ssim", "shadow_iou", "shadow_share", "shadow_len", "hist_w1"]].to_string(float_format=lambda v: f"{v:.3f}"))
    wins = rep.pivot_table(index=rep.groupby("method").cumcount(), columns="method", values="shadow_iou")
    print(f"\nrelight (defaults) beats low-sun shading on shadow IoU in "
          f"{(wins['relight (defaults)'] > wins['low-sun shading']).mean():.0%} of val pairs")
    (HERE / "relight_pair_eval.json").write_text(json.dumps(
        {"train_grid": fit.round(4).to_dict(orient="index"), "best_on_train": best,
         "val": summary.round(4).to_dict(orient="index"), "n_pairs": {"train": len(train), "val": len(val)}}, indent=2))
    print("saved analysis/relight_pair_eval.json")
