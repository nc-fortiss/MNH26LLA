"""Score any Akida .fbz on our prepared val sets + lighting sweep (Akida simulator = chip).

    bash cluster/run.sh score_fbz.py runs/aug_relu6_seed0/model_v1.fbz runs/v2check/model_v1.fbz
    bash cluster/run.sh score_fbz.py --gamma 1 colleague/big_relight_gen/model.fbz   # linear-input models

--gamma must match the preprocessing the model was trained with (ours 0.5; the reference and
k-hesselmann's models use linear p99 -> gamma 1, built with make_val_sets.py --gamma 1 --sweep).
"""
import argparse
from pathlib import Path

import numpy as np

from akida_utils import akida_predict
from train import score
from train_v2 import fmt_sum, load_sets, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fbz", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.5)
    a = ap.parse_args()

    import akida
    print("akida", akida.__version__, "| gamma", a.gamma)
    main_sets, sweep = load_sets(a.gamma)
    sets = {**main_sets, **sweep}
    rows = []
    for f in a.fbz:
        m = akida.Model(str(f))
        r = score(lambda x: akida_predict(m, x), sets)
        s = summarize(r)
        name = Path(f).parent.name if Path(f).stem in ("model", "model_v1") else Path(f).stem
        print(f"{name:28s} {fmt_sum(s)}")
        print(" " * 28, "sweep per elevation:", "  ".join(f"{k[7:]}°:{v['auc']:.3f}" for k, v in r.items()
                                                       if k.startswith("relit_e")), flush=True)
        rows.append({"model": name, **s})
    import pandas as pd
    print("\n", pd.DataFrame(rows).to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
