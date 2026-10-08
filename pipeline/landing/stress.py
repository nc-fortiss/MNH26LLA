"""General robustness evaluation, used for model selection.

Plain val has exactly the training conditions (sun 10-30 deg, camera heading 0), so it can't show
how a model copes with anything else. These sets probe the two variables an optical hazard
detector has to generalize over, without assuming any particular operating condition:

  val           unchanged
  val_rot       every crop rotated by its own random angle: a downward-looking camera has no
                preferred heading. Also reported per real sun-elevation band of val (val_rot_sun_*).
  shade_e<E>    val shaded to sun elevation E (first-order shading, landing.data.low_sun), rotated
  relit_e<E>    val physically relit to E (landing/relight.py, randomized photometry), rotated
                for E in SWEEP: a Monte Carlo sweep over lighting, from grazing light to high sun
  val_rot_crop  the older rotated set (each crop rotated on its own: black corners, those cells
                masked). Informational only: it measures how much a model depends on black corners.
  albedo_blobs  rotated val times a synthetic albedo pattern, and albedo_real: times real lunar
  albedo_real   albedo patches (Clementine 750 nm); built by precompute_albedo.py, used if present.

Rotated sets are cut from inside the rotated 512x512 frame (precompute_frames.py --val, Ahmed's
frame-based method): no black corners, like a real camera image, so models trained with either
rotation method are tested on equal terms. Labels: soft75 rule (see precompute_frames.py).

Summaries per model: mean and worst case over the sweep, for each simulator. A model trained with
one simulator is flattered by that simulator's sweep, so judge each lighting augmentation on the
OTHER simulator's sweep (cross-evaluation). All sets use the same rotation angles (fixed seed).
"""
import math

import numpy as np
import tensorflow as tf

from . import akida_tools
from .config import CACHE_DIR
from .data import low_sun, pack_target, rotate
from .metrics import scores

SWEEP = (2, 5, 10, 20, 30, 40)                      # sun elevations, deg (= precompute_relit.SWEEP)
SUN_BANDS = ((10, 15), (15, 20), (20, 25), (25, 30))  # real sun-elevation bands of val
SUMMARY = ("val", "val_rot", "shade_mean", "shade_worst", "relit_mean", "relit_worst")


def _angles(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0, 2 * math.pi, n).astype(np.float32)


def _rotated(x: np.ndarray, val: dict, seed: int, cache_name: str, sun_e2=None) -> dict:
    """Rotate (optionally after shading to sun_e2) every val crop; cached as uint8 .npy."""
    path = CACHE_DIR / "stress" / f"{cache_name}_s{seed}.npy"
    vpath = CACHE_DIR / "stress" / f"targets_s{seed}.npy"
    if not path.exists() or not vpath.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        t = pack_target(val["y"], val["valid"])

        def one(xi, ti, sun, a):
            if sun_e2 is not None:
                xi = low_sun(xi, sun, float(sun_e2))
            return rotate(xi, ti, a)

        ds = tf.data.Dataset.from_tensor_slices((x, t, val["sun"], _angles(len(x), seed))).map(one).batch(128)
        parts = [tuple(np.asarray(v) for v in b) for b in ds]
        np.save(path, np.concatenate([p[0] for p in parts]))
        np.save(vpath, np.concatenate([p[1] for p in parts]))     # same angles -> same targets for all sets
    t = np.load(vpath)
    return {"x": np.load(path), "y": t[..., 0].astype(np.uint8), "valid": t[..., 1].astype(np.uint8)}


FRAME_DIR = CACHE_DIR / "stress_frame" / "val"                     # precompute_frames.py --val


def _frame_set(name: str) -> dict:
    """A frame-based rotated val set (rot, relit_e<E>) with its soft75 labels."""
    return {"x": np.load(FRAME_DIR / f"{name}.npy")[..., None], "y": np.load(FRAME_DIR / "y.npy"),
            "valid": np.load(FRAME_DIR / "valid.npy")}


def _frame_shaded(val: dict, e2: float) -> dict:
    """Frame-based rotated val, then shaded to sun e2. low_sun is isotropic (local mean, no
    direction), so shading after the rotation equals shading before it."""
    s, path = _frame_set("rot"), CACHE_DIR / "stress" / f"frame_shade_e{e2}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        ds = tf.data.Dataset.from_tensor_slices((s["x"], val["sun"])).map(lambda xi, sun: low_sun(xi, sun, float(e2)))
        np.save(path, np.concatenate([np.asarray(b) for b in ds.batch(128)]))
    return {**s, "x": np.load(path)}


def build(val: dict, seed: int = 0) -> dict:
    """{name: loader()} -- sets are built and loaded one at a time (each is ~100 MB)."""
    if seed != 0 or not (FRAME_DIR / "rot.npy").exists():
        raise FileNotFoundError(f"{FRAME_DIR} missing - run `python precompute_frames.py --val` (seed 0)")
    sets = {
        "val": lambda: {k: val[k] for k in ("x", "y", "valid")},
        "val_rot": lambda: _frame_set("rot"),
    }
    for e in SWEEP:
        sets[f"shade_e{e}"] = (lambda e=e: _frame_shaded(val, e))
    for e in SWEEP:
        sets[f"relit_e{e}"] = (lambda e=e: _frame_set(f"relit_e{e}"))
    sets["val_rot_crop"] = lambda: _rotated(val["x"], val, seed, "rot")
    for name in ("albedo_blobs", "albedo_real"):                    # precompute_albedo.py, if built
        if (FRAME_DIR / f"{name}.npy").exists():
            sets[name] = (lambda name=name: _frame_set(name))
    return sets


def evaluate_fbz(fbz, sets: dict, sun: np.ndarray | None = None) -> dict:
    """Score an Akida model (bit-accurate simulator) on every set, plus sweep summaries and
    val_rot AUC per real sun-elevation band (needs `sun`, the val crops' sun elevations)."""
    out = {}
    for name, load in sets.items():
        s = load()
        logits = akida_tools.akida_predict(fbz, s["x"])
        sc = scores(logits, s["y"], s["valid"])
        out[name] = {"auc": sc["auc"], "rec_at_1fpr": sc["rec_at_1fpr"], "n_crops": len(s["x"])}
        if name == "val_rot" and sun is not None:
            for lo, hi in SUN_BANDS:
                m = (sun >= lo) & (sun < hi)
                out[f"val_rot_sun_{lo}_{hi}"] = {"auc": scores(logits[m], s["y"][m], s["valid"][m])["auc"], "n_crops": int(m.sum())}
    for sim in ("shade", "relit"):
        aucs = [out[f"{sim}_e{e}"]["auc"] for e in SWEEP if f"{sim}_e{e}" in out]
        if aucs:
            out[f"{sim}_mean"], out[f"{sim}_worst"] = {"auc": float(np.mean(aucs))}, {"auc": float(np.min(aucs))}
    return out


def print_table(rows: dict, columns=SUMMARY) -> None:
    """rows: {model_name: evaluate_fbz(...) result}."""
    print(f"\n{'model':22s}" + "".join(f"{c:>13s}" for c in columns) + "   (AUC, Akida simulator)")
    for name, r in rows.items():
        print(f"{name:22s}" + "".join(f"{r[c]['auc']:13.4f}" if c in r else f"{'-':>13s}" for c in columns))
