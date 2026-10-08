"""Step 6b-2: does our model run on Akida v1? (before spending hours training)

Takes the UNTRAINED model through the full chip path and reports every stage:
    float Keras -> compatibility check -> PTQ (uint8 calibration) -> convert v1
    -> software inference (compare with quantized Keras) -> map on AKD1000 -> NPs

    bash cluster/run.sh akida_check.py                # our model (ReLU6)
    bash cluster/run.sh akida_check.py --activations  # also try other activations
    bash cluster/run.sh akida_check.py --v2           # also the v2 architectures (model.ARCHS)
"""
import sys
from pathlib import Path

import numpy as np

from akida_utils import akida_predict, check_compat, map_and_count_nps, ptq, to_akida
from model import ARCHS, build
from preprocess import to_uint8

ROOT = Path(__file__).parent
OUT = ROOT / "checks"


def calibration_samples(n=256):
    """Real val crops, preprocessed EXACTLY like training/chip input."""
    X = np.load(ROOT / "val" / "X.npy", mmap_mode="r")
    pick = np.linspace(0, len(X) - 1, n).astype(int)
    return to_uint8(np.asarray(X[pick], np.float32))[..., None]


def run(activation, calib, verbose=True, arch="v1"):
    """One model through every stage. Returns a dict of what passed."""
    res = {"arch": arch, "activation": activation}
    model = build(arch, activation=activation)
    res["params"] = model.count_params()
    if verbose:
        model.summary()

    err = check_compat(model)
    res["compatible"] = "yes" if err is None else "NO"
    if err:
        print(f"[{activation}] compatibility: {err}")

    try:
        qmodel = ptq(model, calib)
        res["PTQ"] = "ok"
    except Exception as e:  # noqa: BLE001
        res["PTQ"] = f"FAIL {type(e).__name__}"
        print(f"[{activation}] PTQ failed: {e}")
        return res

    try:
        ak = to_akida(qmodel)
        res["convert v1"] = "ok"
    except Exception as e:  # noqa: BLE001
        res["convert v1"] = f"FAIL {type(e).__name__}"
        print(f"[{activation}] convert failed: {e}")
        return res
    if verbose:
        ak.summary()

    # same inputs through quantized Keras and Akida: they must agree
    x = calib[:32]
    q_out = np.asarray(qmodel.predict(x, verbose=0), np.float32).reshape(len(x), 16, 16)
    a_out = akida_predict(ak, x)
    res["keras~akida corr"] = round(float(np.corrcoef(q_out.ravel(), a_out.ravel())[0, 1]), 4)

    OUT.mkdir(exist_ok=True)
    fbz = OUT / f"untrained_{arch}_{activation}.fbz"
    ak.save(str(fbz))
    try:
        res["NPs (of 78)"] = map_and_count_nps(fbz)
        res["map AKD1000"] = "ok"
    except Exception as e:  # noqa: BLE001
        res["map AKD1000"] = f"FAIL {type(e).__name__}"
        print(f"[{activation}] mapping failed: {e}")
    return res


def main():
    calib = calibration_samples()
    print(f"calibration samples: {calib.shape} {calib.dtype}  (uint8 = what the chip eats)")
    results = [run("relu6", calib)]
    if "--activations" in sys.argv:
        # play with activations: which ones survive the Akida v1 path?
        for act in ("relu", "leaky", "sigmoid", "tanh"):
            results.append(run(act, calib, verbose=False))
    if "--v2" in sys.argv:
        for arch in ARCHS:
            results.append(run("relu6", calib, verbose=False, arch=arch))

    import pandas as pd
    df = pd.DataFrame(results)
    print("\n================ summary ================")
    print(df.to_string(index=False))
    print("\nWhat to look for: relu6 must pass every column; keras~akida corr close to 1.0 "
          "(the model is untrained, so scores are meaningless -- only the path matters).")


if __name__ == "__main__":
    main()
