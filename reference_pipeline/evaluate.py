"""Score Akida models (.fbz) on plain val and the general robustness sets (landing/stress.py):
rotated val, and val re-lit across a sweep of sun elevations with two independent simulators.

    python evaluate.py runs/baseline runs/rot          # run folders or .fbz files
    python evaluate.py --reference                     # + the organizers' 9 reference models (baselines)

Results are merged into runs/robustness_eval.json. Select models by robustness (rotated val, and the
mean / worst case over the lighting sweep), not by plain val.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf

if os.environ.get("LANDING_CPU_ONLY"):                              # setup/cpu_run.sh: leave the GPU alone
    tf.config.set_visible_devices([], "GPU")

from landing import data, stress  # noqa: E402
from landing.config import ROOT, RUNS_DIR

REFERENCE_DIR = ROOT / "mnh26lla" / "reference_model_v4-20261005T104031Z-1-001" / "reference_model_v4"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", help="run folders (containing model.fbz) or .fbz files")
    p.add_argument("--reference", action="store_true", help="also score the organizers' reference arms")
    p.add_argument("--out", default=str(RUNS_DIR / "robustness_eval.json"))
    a = p.parse_args()

    fbzs = {}
    for m in a.models:
        m = Path(m)
        fbzs[m.parent.name if m.suffix == ".fbz" else m.name] = m if m.suffix == ".fbz" else m / "model.fbz"
    if a.reference:
        fbzs.update({f"ref_{f.stem.removeprefix('arm_')}": f for f in sorted(REFERENCE_DIR.glob("arm_*.fbz"))})

    val = data.load("val")
    sets = stress.build(val)
    print("sets:", ", ".join(sets))
    out = Path(a.out)
    rows = json.loads(out.read_text()) if out.exists() else {}
    for name, fbz in fbzs.items():
        rows[name] = stress.evaluate_fbz(fbz, sets, sun=val["sun"])
        print(name, {k: round(v["auc"], 4) for k, v in rows[name].items()})
        out.write_text(json.dumps(rows, indent=2))                  # save after each model
    stress.print_table({k: rows[k] for k in fbzs})


if __name__ == "__main__":
    main()
