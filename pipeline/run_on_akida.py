"""Run a converted model (.fbz) on a physical Akida AKD1000 and check it against the simulator.

    python run_on_akida.py --require-hw                      # all current candidates, on the board
    python run_on_akida.py --fbz runs/rot runs/rot_big       # chosen run folders (or .fbz files)
    python run_on_akida.py --fbz runs/rot --n 64             # quick: first 64 val crops

What it does:
  1. loads val crops and normalises them exactly like training (per-crop p99 -> uint8)
  2. maps the model onto the first Akida device found (hw_only=True: one hardware pass or error)
  3. runs inference on the chip, scores it, and prints the chip's statistics (fps, power)
  4. runs the same crops through the bit-accurate simulator and checks the outputs agree
With no board attached, step 2-3 run on the simulator instead, so the script can be tested anywhere.

Needs only numpy + akida (no TensorFlow), so it also runs on a lean machine next to the board.
Results are written next to the model as akida_run_<timestamp>.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import akida

from landing.config import CACHE_DIR, DATA_DIR                    # TF-free imports
from landing.preprocess import to_uint8


# ---------------------------------------------------------------- data


def load_split(split: str, n: int | None) -> dict:
    """Use the uint8 cache from prepare_data.py if present, otherwise normalise the raw release."""
    cache, raw_dir = CACHE_DIR / split, DATA_DIR / split
    if (cache / "x.npy").exists():
        src = cache
        x = np.load(cache / "x.npy", mmap_mode="r")[:n]
    else:
        src = raw_dir
        raw = np.load(raw_dir / "X.npy", mmap_mode="r")[:n]
        x = np.concatenate([to_uint8(np.asarray(raw[s:s + 256])) for s in range(0, len(raw), 256)])
    print(f"data: {len(x)} {split} crops from {src}")
    labelled = (src / "y.npy").exists()                             # a test split may come without labels
    return {"x": np.ascontiguousarray(x)[..., None],                # (N, 256, 256, 1) uint8
            "y": np.load(src / "y.npy")[:n] if labelled else None,
            "valid": np.load(src / "valid.npy")[:n] if labelled else None}


def score(logits: np.ndarray, data: dict) -> dict:
    """scores() if the split has labels, otherwise NaN (the logits are saved either way)."""
    if data["y"] is None:
        return {"auc": float("nan"), "rec_at_1fpr": float("nan"), "labels": False}
    return scores(logits, data["y"], data["valid"])


# ---------------------------------------------------------------- scores (numpy only)
def scores(logits: np.ndarray, y: np.ndarray, valid: np.ndarray) -> dict:
    """AUC and recall at 1% false-positive rate over valid cells, positive = landable.
    Ties are handled (quantized outputs have many), matching sklearn's roc_auc_score/roc_curve."""
    m = valid.reshape(len(y), -1).astype(bool)
    s = np.asarray(logits, np.float64).reshape(len(y), -1)[m]
    t = y.reshape(len(y), -1)[m].astype(int)
    n1, n0 = t.sum(), (1 - t).sum()
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]                    # average rank of tied scores
    auc = (rank[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    pos = np.bincount(inv, weights=t, minlength=len(u))[::-1]       # per unique score, high -> low
    neg = cnt[::-1] - pos
    tpr = np.r_[0, np.cumsum(pos) / n1]
    fpr = np.r_[0, np.cumsum(neg) / n0]
    pred = s > 0
    return {"auc": float(auc), "rec_at_1fpr": float(np.interp(0.01, fpr, tpr)),
            "bal_acc": float(0.5 * (pred[t == 1].mean() + (~pred[t == 0]).mean())), "n_cells": int(m.sum())}


# ---------------------------------------------------------------- inference
def predict(model: akida.Model, x: np.ndarray, batch: int) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    out = np.concatenate([np.asarray(model.predict(x[s:s + batch]), np.float32) for s in range(0, len(x), batch)])
    return out, time.perf_counter() - t0


CANDIDATES = ["runs/big_relight_gen", "runs/big_lowsun_gen", "runs/big_relight", "runs/rot_big", "runs/rot"]


def run_one(fbz: Path, data: dict, devices: list, a) -> dict:
    """Evaluate one .fbz on the board (or the simulator) and compare against the simulator."""
    result = {"fbz": str(fbz), "split": a.split, "n_crops": len(data["x"]), "akida_version": akida.__version__}
    model = akida.Model(str(fbz))
    if devices:
        dev = devices[0]
        print(f"mapping onto {dev} (version {dev.version}) ...")
        model.map(dev, hw_only=True)                                # one hardware sequence or an error
        model.summary()
        try:
            dev.soc.power_measurement_enabled = True               # only on boards with a power meter
        except Exception as e:                                      # noqa: BLE001
            print("power measurement not available:", e)
        backend = "hardware"
    else:
        print("no board -> running the simulator in place of the chip")
        backend = "simulator"

    logits, secs = predict(model, data["x"], a.batch)
    result["backend"] = backend
    result[backend] = score(logits, data)
    np.save(fbz.parent / f"{a.split}_logits_{backend}.npy", logits)  # (N, 16, 16, 1) raw model outputs
    result[backend]["wall_clock_fps"] = round(len(data["x"]) / secs, 2)
    if devices:
        result["statistics"] = str(model.statistics)               # fps + power as measured by the board
        print("chip statistics:", model.statistics, sep="\n")
    print(f"{backend}: {result[backend]}")

    if devices and not a.no_sim_check:
        sim_logits, _ = predict(akida.Model(str(fbz)), data["x"], a.batch)   # fresh, unmapped copy
        diff = np.abs(logits - sim_logits)
        result["simulator"] = score(sim_logits, data)
        result["hw_vs_sim"] = {"max_abs_diff": float(diff.max()), "identical": bool(diff.max() == 0)}
        print("simulator:", result["simulator"])
        print("hardware vs simulator:", result["hw_vs_sim"])

    out = fbz.parent / f"akida_run_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(result, indent=2))
    print("saved", out)
    del model                                                       # free the device for the next model
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fbz", nargs="+", default=CANDIDATES,
                   help="run folders or .fbz files, evaluated one after another (default: current candidates)")
    p.add_argument("--split", default="val")
    p.add_argument("--n", type=int, default=None, help="number of crops (default: all)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--require-hw", action="store_true", help="error out if no Akida board is found")
    p.add_argument("--no-sim-check", action="store_true", help="skip the simulator comparison")
    a = p.parse_args()

    fbzs = [Path(f) if f.endswith(".fbz") else Path(f) / "model.fbz" for f in a.fbz]
    missing = [str(f) for f in fbzs if not f.exists()]
    if missing:
        raise SystemExit(f"not found: {missing}")
    data = load_split(a.split, a.n)
    devices = akida.devices()
    print(f"akida {akida.__version__} | devices:", [str(d) for d in devices] or "none")
    if not devices and a.require_hw:
        raise SystemExit("No Akida board found (akida.devices() is empty). Is the driver installed?")

    rows = {}
    for fbz in fbzs:
        print(f"\n=== {fbz}")
        rows[fbz.parent.name] = run_one(fbz, data, devices, a)

    print(f"\n{'model':16s} {'backend':10s} {'AUC':>7s} {'rec@1%FPR':>10s} {'hw == sim':>10s}  statistics")
    for name, r in rows.items():
        b = r[r["backend"]]
        same = r.get("hw_vs_sim", {}).get("identical", "-")
        stats = " ".join(r.get("statistics", "").split())[:70]
        print(f"{name:16s} {r['backend']:10s} {b['auc']:7.4f} {b['rec_at_1fpr']:10.4f} {str(same):>10s}  {stats}")


if __name__ == "__main__":
    main()
