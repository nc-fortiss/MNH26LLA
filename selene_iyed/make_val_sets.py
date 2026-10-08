"""Step 5: build the validation sets, ready as uint8 (what the network/chip eats).

prepared/val_clean/  all 1,544 val crops, untouched           -> the official milestone (>= 88% AUC)
prepared/val_rot/    all val crops, each at a fixed random angle -> does rotation hurt?
prepared/val_hard/   only sun < 15 deg (416 crops), rotated      -> closest REAL thing to test
                                                                   (test: sun 4-10 deg + random roll)
prepared/relit_e<E>/ (--sweep) every val frame physically RE-LIT to sun E in (2, 5, 10, 20, 30, 40)
                     deg, then rotated exactly like val_rot      -> lighting stress test (hint #2:
                     "The Moon does not wait for favourable lighting"). Method and seeding as in
                     k-hesselmann's landing/stress.py; labels unchanged (lighting doesn't move ground).

The real-image sets use only real images + rotation (exactly what the test does). The relit sets
rest on a simulator, so they rank lighting robustness; they are not a test score.

Angles and relighting are seeded, so every run and every model is scored on identical images.
Rebuild if preprocess.py changes. A non-default --gamma writes to prepared_g<gamma>/.

    python make_val_sets.py                 # real-image sets (gamma 0.5)
    python make_val_sets.py --sweep         # + lighting sweep (~2 min on 12 cores)
    python make_val_sets.py --gamma 1.0 --sweep
"""
import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one math thread per worker (server thread limit)

from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from augment import rotate, stitch_frame
from preprocess import GAMMA, normalize, quantize

ROOT = Path(__file__).parent
HARD_SUN_DEG = 15.0
SEED = 2026
SWEEP = (2, 5, 10, 20, 30, 40)


def out_dir(gamma):
    return ROOT / ("prepared" if gamma == GAMMA else f"prepared_g{gamma:g}")


def save(out, name, X, Y, V, idx, angles):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "X.npy", X)
    np.save(d / "y.npy", Y)
    np.save(d / "valid.npy", V)
    idx = idx.copy()
    idx["eval_rotation_deg"] = angles
    idx.to_csv(d / "index.csv", index=False)
    print(f"{name:10s} {len(X):5d} crops | landable {Y[V == 1].mean():.3f} | "
          f"ignored cells {1 - V.mean():.1%} | sun {idx.sun_elevation_deg.min():.1f}-"
          f"{idx.sun_elevation_deg.max():.1f} deg")


# ------------------------------------------------------------- lighting sweep workers
_W = {}


def _init(gamma, angles):
    _W.update(X=np.load(ROOT / "val" / "X.npy", mmap_mode="r"), Y=np.load(ROOT / "val" / "y.npy"),
              V=np.load(ROOT / "val" / "valid.npy"), meta=pd.read_csv(ROOT / "val" / "index.csv"),
              gamma=gamma, angles=angles)


def _sweep_frame(f):
    """One val frame relit to every sweep elevation -> rotated uint8 crops (len(SWEEP), 4, 256, 256)."""
    from relight import RelightRanges, relight_frame, split_crops
    X, Y, V, angles = _W["X"], _W["Y"], _W["V"], _W["angles"]
    row = _W["meta"].iloc[4 * f]
    frame = stitch_frame(np.asarray(X[4 * f:4 * f + 4], np.float32))
    out = np.empty((len(SWEEP), 4, 256, 256), np.uint8)
    for k, e in enumerate(SWEEP):
        p, _ = RelightRanges().sample(np.random.default_rng([SEED, f, e]), float(row.sun_elevation_deg))
        crops = split_crops(relight_frame(frame, row, float(e), p)[0])
        for q in range(4):
            i = 4 * f + q
            r_img, _, _ = rotate(crops[q], Y[i], V[i], angles[i])
            out[k, q] = quantize(normalize(r_img), _W["gamma"])
    return f, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=GAMMA)
    ap.add_argument("--sweep", action="store_true", help="also build the relit lighting sweep")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count()))
    a = ap.parse_args()
    out = out_dir(a.gamma)

    X = np.load(ROOT / "val" / "X.npy", mmap_mode="r")
    Y = np.load(ROOT / "val" / "y.npy")
    V = np.load(ROOT / "val" / "valid.npy")
    idx = pd.read_csv(ROOT / "val" / "index.csv")
    n = len(X)
    angles = np.random.default_rng(SEED).uniform(0, 360, n)

    clean = np.empty((n, 256, 256), np.uint8)
    rot = np.empty((n, 256, 256), np.uint8)
    rot_y, rot_v = np.empty_like(Y), np.empty_like(V)
    for i in range(n):
        raw = np.asarray(X[i], np.float32)
        clean[i] = quantize(normalize(raw), a.gamma)
        r_img, rot_y[i], rot_v[i] = rotate(raw, Y[i], V[i], angles[i])
        rot[i] = quantize(normalize(r_img), a.gamma)

    save(out, "val_clean", clean, Y, V, idx, np.zeros(n))
    save(out, "val_rot", rot, rot_y, rot_v, idx, angles)
    hard = (idx.sun_elevation_deg < HARD_SUN_DEG).values
    save(out, "val_hard", rot[hard], rot_y[hard], rot_v[hard], idx[hard].reset_index(drop=True), angles[hard])

    if a.sweep:
        assert (idx.quadrant.to_numpy() == np.tile(np.arange(4), n // 4)).all(), "crops not in frame order"
        relit = np.empty((len(SWEEP), n, 256, 256), np.uint8)
        with Pool(a.workers, initializer=_init, initargs=(a.gamma, angles)) as p:
            for f, crops in p.imap_unordered(_sweep_frame, range(n // 4)):
                relit[:, 4 * f:4 * f + 4] = crops
        for k, e in enumerate(SWEEP):
            save(out, f"relit_e{e}", relit[k], rot_y, rot_v, idx, angles)

    (out / "manifest.json").write_text(json.dumps({
        "gamma": a.gamma, "percentile": 99.0, "seed": SEED, "hard_sun_deg": HARD_SUN_DEG,
        "sweep_deg": list(SWEEP) if a.sweep else None,
        "note": "uint8 network input; rebuild if preprocess.py changes",
    }, indent=2))

    # sanity check with a dumb, non-learned score: "smooth image = landable".
    # Not a model -- it only shows the sets and the scoring work end to end.
    from evaluate import report
    print("\nsanity check, non-learned 'smoothness' score (no training):")
    for name in ("val_clean", "val_rot", "val_hard") + tuple(f"relit_e{e}" for e in SWEEP if a.sweep):
        d = out / name
        x = np.load(d / "X.npy").astype(np.float32)
        gy, gx = np.gradient(x, axis=(1, 2))
        rough = np.hypot(gx, gy).reshape(len(x), 16, 16, 16, 16).mean((2, 4))
        report(name, -rough, np.load(d / "y.npy"), np.load(d / "valid.npy"))


if __name__ == "__main__":
    main()
