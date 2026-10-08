"""Power of several models on the real AKD1000, separated into board floor and model share.

    python akida_power.py ~/hw_models/rot/model.fbz ~/hw_models/rot_big/model.fbz ...   (on the Jetson)
    python akida_power.py --modes AllNps Minimal ...   also compare how the model is spread over the chip

The board's power meter reports the power of the whole board during inference, which includes its
idle ("floor") power. This script runs every model on the same val crops, reads the floor, and
prints board power, power above the floor (what the model itself costs) and energy per frame.

The board's statistics describe only the LAST inference call, and the meter samples slowly, so
all crops go through ONE predict() call (a short last batch would contain no power sample).
Needs only numpy + akida, like run_on_akida.py.
"""
import argparse
import re
from pathlib import Path

import akida
import numpy as np


def to_uint8(x):
    """Same normalisation as landing/preprocess.py: per-crop 99th percentile, clip, 0..255."""
    x = x.astype(np.float32)
    p99 = np.percentile(x.reshape(len(x), -1), 99, axis=1)[:, None, None]
    return np.round(np.clip(x / np.maximum(p99, 1e-6), 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fbz", nargs="+")
    ap.add_argument("--data", default=str(Path.home() / "release_v4" / "val"))
    ap.add_argument("--n", type=int, default=1544, help="val crops per model (more = more power samples)")
    ap.add_argument("--modes", nargs="+", default=["AllNps"], choices=["AllNps", "Minimal"],
                    help="map modes: AllNps (default, spread over all NPs) and/or Minimal (fewest NPs)")
    a = ap.parse_args()

    x = to_uint8(np.load(Path(a.data) / "X.npy", mmap_mode="r")[:a.n])[..., None]
    dev = akida.devices()[0]
    print(f"{len(x)} crops per model, one inference call each\n")
    rows = []
    for f, mode in [(f, m) for f in a.fbz for m in a.modes]:
        model = akida.Model(f)
        model.map(dev, hw_only=True, mode=getattr(akida.MapMode, mode))
        dev.soc.power_measurement_enabled = True                    # after mapping, as in run_on_akida.py
        model.predict(x)
        st = " ".join(str(model.statistics).split())
        fps = float(re.search(r"framerate = ([\d.]+)", st).group(1))
        m = re.search(r"Avg ([\d.]+) / Min ([\d.]+) / Max ([\d.]+)", st)
        board = float(m.group(1)) if m else float("nan")
        rows.append((f"{Path(f).parent.name} {mode}", fps, board))
        print(f"{rows[-1][0]}: {st}")
    floor = dev.soc.power_meter.floor
    print(f"\nboard floor (idle) power: {floor:.0f} mW")

    print(f"\n{'model, map mode':26s} {'fps':>6s} {'board mW':>9s} {'above floor mW':>15s} {'board mJ/frame':>15s} {'model mJ/frame':>15s}")
    for name, fps, board in rows:
        print(f"{name:26s} {fps:6.1f} {board:9.0f} {board - floor:15.0f} {board / fps:15.2f} {(board - floor) / fps:15.2f}")


if __name__ == "__main__":
    main()
