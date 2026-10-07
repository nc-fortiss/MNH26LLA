"""Score saved lab runs on one or more validation sets, without retraining.

Run from MNH26LLA/:
    python -m cnn_lab.evaluate --runs B_medium B_strict B_soft75 \
        --sets val=~/cnn_lab_ahmed/cache/selene_v4/val \
               val_rot=~/selene/prepared/val_rot val_hard=~/selene/prepared/val_hard

A set is a folder with x.npy (or X.npy), y.npy and valid.npy. Images may be uint8 (used as-is) or
float radiance (normalised with the same per-crop p99 rule as training, landing/data.py::to_uint8).
For uint8 sets it prints the median per-crop 99th percentile: ~255 means the set was normalised
like our training data; something far lower means it was not, and its scores aren't comparable.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["TF_USE_LEGACY_KERAS"] = "1"

ROOT = Path(__file__).resolve().parent.parent                       # MNH26LLA/
sys.path.insert(0, str(ROOT / "reference_pipeline"))

import numpy as np
import tensorflow as tf
import tf_keras as keras

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

from landing.data import to_uint8                                   # noqa: E402
from landing.metrics import scores                                  # noqa: E402

RUNS_DIR = ROOT / "runs_lab"


def load_set(path: Path) -> dict:
    xf = path / "x.npy" if (path / "x.npy").exists() else path / "X.npy"
    x = np.load(xf)
    if x.dtype != np.uint8:
        print(f"  {path.name}: {x.dtype} images -> per-crop p99 normalisation to uint8")
        x = to_uint8(x)
    p99 = np.median(np.percentile(x.reshape(len(x), -1), 99, axis=1))
    s = {"x": x[..., None] if x.ndim == 3 else x,
         "y": np.load(path / "y.npy"), "valid": np.load(path / "valid.npy")}
    v = s["valid"].astype(bool)
    print(f"  {path.name}: {len(x)} crops | valid cells {v.mean():.1%} | landable {s['y'][v].mean():.3f} "
          f"| median crop p99 {p99:.0f} (training data: ~255)")
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run names under runs_lab/")
    p.add_argument("--sets", nargs="+", required=True, help="name=folder pairs")
    a = p.parse_args()

    print("validation sets:")
    sets = {}
    for item in a.sets:
        name, folder = item.split("=", 1)
        sets[name] = load_set(Path(folder).expanduser())

    res = {}
    for run in a.runs:
        model = keras.models.load_model(RUNS_DIR / run / "model.keras", compile=False)
        res[run] = {n: scores(model.predict(s["x"], batch_size=64, verbose=0), s["y"], s["valid"])
                    for n, s in sets.items()}

    w = max(len(r) for r in a.runs)
    for metric, label in (("auc", "AUC"), ("rec_at_1fpr", "rec@1%FPR")):
        print(f"\n{label}")
        print(" " * w + "".join(f"{n:>12s}" for n in sets))
        for run in a.runs:
            print(f"{run:{w}s}" + "".join(f"{res[run][n][metric]:12.4f}" for n in sets))


if __name__ == "__main__":
    main()
