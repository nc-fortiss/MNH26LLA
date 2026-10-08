"""One table of every finished run (v1 and v2), scores of the Akida model.

    python compare_runs.py            # all runs/*/results.json
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent


def main():
    rows = []
    for f in sorted((ROOT / "runs").glob("*/results.json")):
        if f.parent.name.endswith("_quick"):
            continue
        r = json.loads(f.read_text())
        ak = r.get("akida", {})
        if not isinstance(ak.get("val_hard"), dict):   # v2 summary format: flat numbers
            row = {k: ak.get(k) for k in ("val_clean", "val_rot", "val_hard", "sweep_mean", "sweep_worst",
                                          "succ1_hard", "select")}
        else:                                      # v1 format: {set: {auc, succ1}}
            row = {k: ak[k]["auc"] for k in ("val_clean", "val_rot", "val_hard") if k in ak}
            row["succ1_hard"] = ak.get("val_hard", {}).get("succ1")
        rows.append({"run": f.parent.name, **row, "params": r.get("params"), "NPs": r.get("nps"),
                     "corr": r.get("qat_vs_akida_corr")})
    df = pd.DataFrame(rows).sort_values("val_hard", ascending=False)
    print(df.to_string(index=False, float_format="%.4f"))
    print("\nselect = mean(val_hard, sweep_mean); v1 runs have no sweep here "
          "(score them with score_fbz.py). Akida sweep scores use 512 crops per elevation.")


if __name__ == "__main__":
    main()
