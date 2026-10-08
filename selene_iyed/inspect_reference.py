"""Step 6b-1: what are we competing with? Load the reference .fbz models, print their
layers, score them in Akida software on our validation sets, count NPs.

Reference preprocessing (README): crop / p99, clip [0,1], x255 -> uint8, NO gamma.
So the inputs are rebuilt here with gamma=1, using the SAME rotation angles as
prepared/val_rot + val_hard, so the numbers are comparable to our model later.

    bash cluster/run.sh inspect_reference.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from akida_utils import akida_predict, map_and_count_nps
from augment import rotate
from evaluate import report
from preprocess import to_uint8

ROOT = Path(__file__).parent
SEED = 2026         # same as make_val_sets.py
HARD_SUN_DEG = 15.0


def reference_val_sets():
    X = np.load(ROOT / "val" / "X.npy", mmap_mode="r")
    Y = np.load(ROOT / "val" / "y.npy")
    V = np.load(ROOT / "val" / "valid.npy")
    idx = pd.read_csv(ROOT / "val" / "index.csv")
    n = len(X)
    angles = np.random.default_rng(SEED).uniform(0, 360, n)
    clean = np.empty((n, 256, 256, 1), np.uint8)
    rot = np.empty_like(clean)
    ry, rv = np.empty_like(Y), np.empty_like(V)
    for i in range(n):
        raw = np.asarray(X[i], np.float32)
        clean[i, ..., 0] = to_uint8(raw, gamma=1.0)
        r, ry[i], rv[i] = rotate(raw, Y[i], V[i], angles[i])
        rot[i, ..., 0] = to_uint8(r, gamma=1.0)
    hard = (idx.sun_elevation_deg < HARD_SUN_DEG).values
    return {"val_clean": (clean, Y, V),
            "val_rot": (rot, ry, rv),
            "val_hard": (rot[hard], ry[hard], rv[hard])}


def main():
    """No arguments: the 9 reference models. Or pass .fbz paths to score other models
    (same linear p99 -> uint8 input, no gamma) on the same val sets."""
    import sys
    import akida
    print("akida", akida.__version__)
    sets = reference_val_sets()
    rows = []
    paths = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "models").glob("*.fbz"))
    for fbz in paths:
        print(f"\n================ {fbz.name} ================")
        m = akida.Model(str(fbz))
        if fbz.name.endswith("seed0.fbz"):
            m.summary()
        row = {"model": fbz.parent.name if fbz.stem == "model" else fbz.stem}
        for name, (x, y, v) in sets.items():
            row[name] = report(name, akida_predict(m, x), y, v)[0]
        row["NPs"] = map_and_count_nps(fbz) if fbz.name.endswith("seed0.fbz") else ""
        rows.append(row)
    df = pd.DataFrame(rows)
    print("\n", df.to_string(index=False, float_format="%.4f"))
    print("\nREADME says val AUC: none 0.9376, rot 0.9271, rot_noise 0.9165 "
          "(mean of 3 seeds) -- val_clean should match that.")
    (ROOT / "logs").mkdir(exist_ok=True)
    df.to_csv(ROOT / "logs" / ("reference_scores.csv" if not sys.argv[1:] else "other_scores.csv"), index=False)


if __name__ == "__main__":
    main()
