"""Merge the hidden-test results from the three machines into runs/test_eval.json.

    python analysis/collect_test.py

- v1 models: run on the real AKD1000 (Jetson, run_on_akida.py --split test), copied to
  runs/hardware/test_chip/<run>.json and runs/test_logits/<run>.npy
- v2 models and the reference arms: Akida simulator (they can't run on the v1 chip), from
  runs/test_eval_v2.json, runs/test_eval_ref.json (+ runs/test_logits/<model>.npy)
- simulator cross-check: any v1 model also scored in the simulator (runs/test_eval_v1*.json,
  runs/test_logits_sim/<run>.npy) is compared with its chip outputs.
Each entry: {"test": {"auc", "rec_at_1fpr"}, "backend": "chip" | "simulator"}.
"""
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs"
SKIP = ("notebook", "_quick")

out = {}
for f in sorted((RUNS / "hardware" / "test_chip").glob("*.json")):
    d = json.loads(f.read_text())
    if d.get("split") != "test" or any(s in f.stem for s in SKIP):
        continue
    out[f.stem] = {"test": {k: d["hardware"][k] for k in ("auc", "rec_at_1fpr")}, "backend": "chip"}
for name in ("test_eval_v2.json", "test_eval_ref.json", "test_eval_v2a.json", "test_eval_v2b_ref.json"):
    p = RUNS / name
    if p.exists():
        for k, v in json.loads(p.read_text()).items():
            if k not in out and not any(s in k for s in SKIP):
                out[k] = {"test": {m: v["test"][m] for m in ("auc", "rec_at_1fpr")}, "backend": "simulator"}

checks = []
for name in ("test_eval_v1.json",):
    p = RUNS / name
    if p.exists():
        for k, v in json.loads(p.read_text()).items():
            if out.get(k, {}).get("backend") == "chip":
                sim, chip = RUNS / "test_logits_sim" / f"{k}.npy", RUNS / "test_logits" / f"{k}.npy"
                diff = float(np.abs(np.load(sim) - np.load(chip)).max()) if sim.exists() and chip.exists() else float("nan")
                checks.append((k, v["test"]["auc"], out[k]["test"]["auc"], diff))
(RUNS / "test_eval.json").write_text(json.dumps(out, indent=2))
print(f"{len(out)} models: {sum(v['backend'] == 'chip' for v in out.values())} on the chip, "
      f"{sum(v['backend'] == 'simulator' for v in out.values())} in the simulator")
for k, s, c, d in checks:
    print(f"cross-check {k}: simulator AUC {s:.4f} | chip AUC {c:.4f} | max output difference {d}")
