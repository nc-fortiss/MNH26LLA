"""Run OUR model on the physical AKD1000 (Jetson). Needs only numpy + akida.

Same image preparation as training (preprocess.to_uint8: p99 -> gamma 0.5 -> uint8)
and same scoring (evaluate.py). Runs the chip, then the simulator on the same
images, and checks they agree.

    python run_on_chip.py --fbz model_v1.fbz --n 64 --require-hw   # quick check
    python run_on_chip.py --fbz model_v1.fbz --require-hw          # full val set
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from evaluate import auc, success_at_1
from preprocess import to_uint8_batched

BATCH = 64


def predict(model, x):
    out = [model.predict(x[i:i + BATCH]) for i in range(0, len(x), BATCH)]
    return np.concatenate(out).astype(np.float32).reshape(len(x), 16, 16)


def scores(s, y, v):
    return {"auc": round(auc(s, y, v), 4), "succ1": round(success_at_1(s, y, v), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fbz", default="model_v1.fbz")
    ap.add_argument("--data", default=os.path.expanduser("~/release_v4"),
                    help="folder that contains val/")
    ap.add_argument("--n", type=int, default=None, help="only the first N crops")
    ap.add_argument("--require-hw", action="store_true", help="error if no board")
    ap.add_argument("--gamma", type=float, default=0.5, help="must match the model's training gamma")
    a = ap.parse_args()

    import akida
    devices = akida.devices()
    print(f"akida {akida.__version__} | devices: {[str(d) for d in devices] or 'none'}")
    if a.require_hw and not devices:
        raise SystemExit("no Akida board found")

    val = Path(a.data) / "val"
    X = np.load(val / "X.npy", mmap_mode="r")[:a.n]
    y = np.load(val / "y.npy")[:a.n]
    v = np.load(val / "valid.npy")[:a.n]
    x = to_uint8_batched(np.asarray(X), gamma=a.gamma)[..., None]  # our training preprocessing
    print(f"data: {len(x)} val crops, {x.dtype} {x.shape}")

    result = {"fbz": a.fbz, "n": len(x), "gamma": a.gamma}

    # 1. chip
    if devices:
        hw = akida.Model(a.fbz)
        print(f"mapping onto {devices[0]} ...")
        hw.map(devices[0], hw_only=True)
        hw.summary()
        try:
            devices[0].soc.power_measurement_enabled = True
        except Exception as e:  # noqa: BLE001 -- not every board/driver supports it
            print("power measurement not available:", e)
        t = time.time()
        s_hw = predict(hw, x)
        wall = len(x) / (time.time() - t)
        print("chip statistics:", hw.statistics, sep="\n")
        result["hardware"] = {**scores(s_hw, y, v), "wall_clock_fps": round(wall, 1)}
        print("hardware: ", result["hardware"])

    # 2. simulator (a fresh, unmapped copy) on the same images
    sim = akida.Model(a.fbz)
    s_sim = predict(sim, x)
    result["simulator"] = scores(s_sim, y, v)
    print("simulator:", result["simulator"])

    if devices:
        diff = float(np.abs(s_hw - s_sim).max())
        result["hw_vs_sim"] = {"max_abs_diff": diff, "identical": diff == 0.0}
        print("hardware vs simulator:", result["hw_vs_sim"])

    out = Path(a.fbz).with_name(f"chip_run_{time.strftime('%Y%m%d_%H%M%S')}.json")
    out.write_text(json.dumps(result, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
