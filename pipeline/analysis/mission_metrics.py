"""Mission metrics (landing/mission.py) for many models, on val, rotated val and (later) test.

    python analysis/mission_metrics.py --all                    # every v1 + v2 model and the reference arms
    python analysis/mission_metrics.py runs/big_relight_gen     # selected run folders / .fbz files
    python analysis/mission_metrics.py --all --split test       # after evaluate.py --split test (test logits)

Runs each model once in the Akida simulator (akida + numpy only, no TensorFlow) on plain val and on
rotated val (the frame-cut set of landing/stress.py), and caches the outputs in
runs/val_logits/ and runs/valrot_logits/. The threshold for 1 % false positives is fixed on plain
val per model and then applied unchanged to rotated val and test. Results: runs/mission_<split>.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from landing.config import CACHE_DIR, RUNS_DIR  # noqa: E402
from landing.mission import mission_metrics, threshold_at_fpr  # noqa: E402

REFERENCE_DIR = Path(os.environ.get(
    "LANDING_REFERENCE", ROOT / "mnh26lla" / "reference_model_v4-20261005T104031Z-1-001" / "reference_model_v4"))
V2_RUNS = ROOT.parent / "akida_v2" / "runs"
SHOW = ["auc", "rec_at_1fpr", "rec_at_01fpr", "pauc_1fpr", "fpr_at_thr", "best_site_safe", "wrong_site", "divert"]


def collect(a) -> dict:
    """{model name: .fbz}, same naming as evaluate.py."""
    fbzs = {}
    for m in a.models:
        m = Path(m)
        fbzs[m.parent.name if m.suffix == ".fbz" else m.name] = m if m.suffix == ".fbz" else m / "model.fbz"
    if a.all:
        for d in (RUNS_DIR, V2_RUNS):
            fbzs.update({f.parent.name: f for f in sorted(d.glob("*/model.fbz")) if not f.parent.name.endswith("_quick")})
        fbzs.update({f"ref_{f.stem.removeprefix('arm_')}": f for f in sorted(REFERENCE_DIR.glob("arm_*.fbz"))})
    return fbzs


def logits_for(name, fbz, x, cache_dir: Path) -> np.ndarray:
    path = cache_dir / f"{name}.npy"
    if not path.exists():
        import akida
        model = akida.Model(str(fbz))
        out = np.concatenate([np.asarray(model.predict(x[s:s + 64]), np.float32) for s in range(0, len(x), 64)])
        cache_dir.mkdir(exist_ok=True)
        np.save(path, out)
    return np.load(path)


def table(rows: dict, sets: list) -> None:
    for st in sets:
        print(f"\n{st}:\n\n| model | " + " | ".join(SHOW) + " |\n|---|" + "---|" * len(SHOW))
        for name, r in rows.items():
            if st in r:
                print(f"| `{name}` | " + " | ".join(f"{r[st][k]:.3f}" for k in SHOW) + " |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--split", default="val", help="val (also does rotated val) or test")
    a = p.parse_args()
    fbzs = collect(a)

    val = {k: np.load(CACHE_DIR / "val" / f"{k}.npy") for k in ("y", "valid")}
    val_x = np.load(CACHE_DIR / "val" / "x.npy")[..., None]
    fr = CACHE_DIR / "stress_frame" / "val"
    rot = {"x": np.load(fr / "rot.npy")[..., None], "y": np.load(fr / "y.npy"), "valid": np.load(fr / "valid.npy")}
    if a.split != "val":
        tdir = CACHE_DIR / a.split
        test = {k: np.load(tdir / f"{k}.npy") for k in ("y", "valid") if (tdir / f"{k}.npy").exists()}
        if len(test) < 2:
            raise SystemExit(f"{a.split} has no labels: mission metrics need labels")
        test_x = np.load(tdir / "x.npy")[..., None]

    out = RUNS_DIR / f"mission_{a.split}.json"
    rows = json.loads(out.read_text()) if out.exists() else {}
    for name, fbz in fbzs.items():
        lv = logits_for(name, fbz, val_x, RUNS_DIR / "val_logits")
        thr = threshold_at_fpr(lv, val["y"], val["valid"], 0.01)       # fixed on plain val
        r = {"val": mission_metrics(lv, val["y"], val["valid"], thr)}
        if a.split == "val":
            lr = logits_for(name, fbz, rot["x"], RUNS_DIR / "valrot_logits")
            r["val_rot"] = mission_metrics(lr, rot["y"], rot["valid"], thr)
        else:
            lt = logits_for(name, fbz, test_x, RUNS_DIR / f"{a.split}_logits")
            r[a.split] = mission_metrics(lt, test["y"], test["valid"], thr)
        rows[name] = r
        print(name, {s: {k: round(v[k], 3) for k in SHOW} for s, v in r.items()}, flush=True)
        out.write_text(json.dumps(rows, indent=2))
    table({k: rows[k] for k in fbzs}, ["val", "val_rot"] if a.split == "val" else ["val", a.split])


if __name__ == "__main__":
    main()
