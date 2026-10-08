"""Score Akida models (.fbz) on plain val and the general robustness sets (landing/stress.py):
rotated val, and val re-lit across a sweep of sun elevations with two independent simulators.

    python evaluate.py runs/rot90 runs/rot             # run folders or .fbz files
    python evaluate.py --reference                     # + the organizers' 9 reference models (baselines)
    python evaluate.py --all                           # every v1 run, every v2 run, the reference models
    python evaluate.py --all --split test --out runs/test_eval.json     # the same models on another split
    python evaluate.py --all --sets 'albedo.*'         # only some val sets (regex); other scores are kept

Results are merged into --out (default runs/robustness_eval.json). Select models by robustness
(rotated val, and the mean / worst case over the lighting sweep), not by plain val.

Any split other than val (e.g. a test set) is scored as released only: the robustness sets are
built from val. Each model's logits are also saved to runs/<split>_logits/<model>.npy, and if the
split has no labels they are only saved, not scored. v1 and v2 models (../akida_v2/runs) go through
the same code, data and simulator.
"""
import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

if os.environ.get("LANDING_CPU_ONLY"):                              # setup/cpu_run.sh: leave the GPU alone
    tf.config.set_visible_devices([], "GPU")

from landing import akida_tools, data, stress  # noqa: E402
from landing.config import ROOT, RUNS_DIR  # noqa: E402
from landing.metrics import scores  # noqa: E402

REFERENCE_DIR = Path(os.environ.get(
    "LANDING_REFERENCE", ROOT / "mnh26lla" / "reference_model_v4-20261005T104031Z-1-001" / "reference_model_v4"))
V2_RUNS = ROOT.parent / "akida_v2" / "runs"


def collect(a) -> dict:
    """{model name: .fbz path} from the command line, --all and --reference."""
    fbzs = {}
    for m in a.models:
        m = Path(m)
        fbzs[m.parent.name if m.suffix == ".fbz" else m.name] = m if m.suffix == ".fbz" else m / "model.fbz"
    if a.all:
        for d in (RUNS_DIR, V2_RUNS):
            fbzs.update({f.parent.name: f for f in sorted(d.glob("*/model.fbz")) if not f.parent.name.endswith("_quick")})
    if a.reference or a.all:
        fbzs.update({f"ref_{f.stem.removeprefix('arm_')}": f for f in sorted(REFERENCE_DIR.glob("arm_*.fbz"))})
    return fbzs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", help="run folders (containing model.fbz) or .fbz files")
    p.add_argument("--reference", action="store_true", help="also score the organizers' reference arms")
    p.add_argument("--all", action="store_true", help="every v1 run, every v2 run and the reference arms")
    p.add_argument("--split", default="val", help="val (+ robustness sets) or any other prepared split, e.g. test")
    p.add_argument("--out", default=str(RUNS_DIR / "robustness_eval.json"))
    p.add_argument("--sets", default=None, help="regex: score only the val sets whose names match")
    a = p.parse_args()

    fbzs = collect(a)
    print(f"{len(fbzs)} models:", ", ".join(fbzs))
    split = data.load(a.split)
    if a.split == "val":
        sets = stress.build(split)
        if a.sets:
            sets = {k: v for k, v in sets.items() if re.fullmatch(a.sets, k)}
        print("sets:", ", ".join(sets))
    out = Path(a.out)
    rows = json.loads(out.read_text()) if out.exists() else {}
    for name, fbz in fbzs.items():
        if a.split == "val":
            rows[name] = {**rows.get(name, {}), **stress.evaluate_fbz(fbz, sets, sun=split["sun"])}
        else:
            logits = akida_tools.akida_predict(fbz, split["x"])
            (RUNS_DIR / f"{a.split}_logits").mkdir(exist_ok=True)
            np.save(RUNS_DIR / f"{a.split}_logits" / f"{name}.npy", logits)
            if split["y"] is None:
                print(name, "no labels in this split: logits saved")
                continue
            sc = scores(logits, split["y"], split["valid"])
            rows[name] = {a.split: {"auc": sc["auc"], "rec_at_1fpr": sc["rec_at_1fpr"], "n_crops": len(split["x"])},
                          "fbz": str(fbz)}
        print(name, {k: round(v["auc"], 4) for k, v in rows[name].items() if isinstance(v, dict)})
        out.write_text(json.dumps(rows, indent=2))                  # save after each model
    if a.split == "val":
        stress.print_table({k: rows[k] for k in fbzs}, columns=list(stress.SUMMARY) + [k for k in sets if k.startswith("albedo")])


if __name__ == "__main__":
    main()
