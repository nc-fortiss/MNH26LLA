"""Harder validation sets that imitate the test conditions (random roll, low sun).

Plain val has 10-30 deg sun and 0 deg roll, like train, so it cannot tell whether an augmentation
helps on test (it even ranks them backwards, see the release README section 5). These sets add
the test shifts we can imitate. All are built from val with a fixed seed, so every model is
scored on identical crops.

  val            unchanged
  val_rot        every crop rotated by its own random angle (corner cells invalid)
  val_low_rot    the val crops with the lowest sun (<= LOW_SUN_DEG), rotated
  val_synth_rot  low_sun() to a random 4-10 deg, then rotated. Built with our OWN low-sun model,
                 so it flatters models trained with that augmentation -- read it with care.
  val_relit_rot  the precomputed physics-relit val copy (precompute_relit.py: randomized
                 photometry, sun 3-15 deg), rotated by the same angles as val_rot. Flatters
                 models trained with relighting. Used for CROSS-evaluation: judge each low-sun
                 augmentation on the set built by the OTHER method.
"""
import math
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import akida_tools
from .config import CACHE_DIR
from .data import low_sun, pack_target, rotate
from .metrics import scores

LOW_SUN_DEG = 13.0
SETS = ("val", "val_rot", "val_low_rot", "val_synth_rot", "val_relit_rot")


def build(val: dict, seed: int = 0) -> dict:
    """Return {name: dict(x, y, valid)}; cached in CACHE_DIR/val_stress_s<seed>.npz."""
    cache = CACHE_DIR / f"val_stress_s{seed}.npz"
    if not cache.exists():
        rng = np.random.default_rng(seed)
        n = len(val["x"])
        angle = rng.uniform(0, 2 * math.pi, n).astype(np.float32)
        e2 = rng.uniform(4.0, 10.0, n).astype(np.float32)
        t = pack_target(val["y"], val["valid"])

        def one(x, t, sun, a, e):
            xr, tr = rotate(x, t, a)
            xs, ts = rotate(low_sun(x, sun, e), t, a)
            return xr, tr, xs, ts

        ds = tf.data.Dataset.from_tensor_slices((val["x"], t, val["sun"], angle, e2)).map(one).batch(128)
        parts = [tuple(np.asarray(v) for v in b) for b in ds]
        xr, tr, xs, ts = (np.concatenate([p[i] for p in parts]) for i in range(4))
        np.savez_compressed(cache, xr=xr, tr=tr, xs=xs, ts=ts, sun=val["sun"])
    z = np.load(cache)
    low = z["sun"] <= LOW_SUN_DEG
    relit = _relit_rot(val, seed)
    unpack = lambda x, t: {"x": x, "y": t[..., 0].astype(np.uint8), "valid": t[..., 1].astype(np.uint8)}
    return {
        "val": {k: val[k] for k in ("x", "y", "valid")},
        "val_rot": unpack(z["xr"], z["tr"]),
        "val_low_rot": unpack(z["xr"][low], z["tr"][low]),
        "val_synth_rot": unpack(z["xs"], z["ts"]),
        **({"val_relit_rot": relit} if relit is not None else {}),
    }


def _relit_rot(val: dict, seed: int):
    """Relit val copy 0, rotated by the same per-crop angles as val_rot (None if not precomputed)."""
    src = CACHE_DIR / "relit" / "val" / "x.npy"
    if not src.exists() or len(np.load(src, mmap_mode="r")[0]) != len(val["x"]):
        return None
    cache = CACHE_DIR / f"val_stress_relit_s{seed}.npz"
    if not cache.exists():
        angle = np.random.default_rng(seed).uniform(0, 2 * math.pi, len(val["x"])).astype(np.float32)  # = val_rot
        x = np.asarray(np.load(src, mmap_mode="r")[0])[..., None]
        t = pack_target(val["y"], val["valid"])
        ds = tf.data.Dataset.from_tensor_slices((x, t, angle)).map(rotate).batch(128)
        parts = [tuple(np.asarray(v) for v in b) for b in ds]
        np.savez_compressed(cache, x=np.concatenate([p[0] for p in parts]), t=np.concatenate([p[1] for p in parts]))
    z = np.load(cache)
    return {"x": z["x"], "y": z["t"][..., 0].astype(np.uint8), "valid": z["t"][..., 1].astype(np.uint8)}


def evaluate_fbz(fbz: Path, sets: dict) -> dict:
    """Score an Akida model (bit-accurate simulator) on every set."""
    out = {}
    for name, s in sets.items():
        sc = scores(akida_tools.akida_predict(fbz, s["x"]), s["y"], s["valid"])
        out[name] = {"auc": sc["auc"], "rec_at_1fpr": sc["rec_at_1fpr"], "n_crops": len(s["x"])}
    return out


def print_table(rows: dict) -> None:
    """rows: {model_name: evaluate_fbz(...) result}."""
    print(f"\n{'model':28s}" + "".join(f"{n:>15s}" for n in SETS) + "   (AUC, Akida simulator)")
    for name, r in rows.items():
        print(f"{name:28s}" + "".join(f"{r[n]['auc']:15.4f}" if n in r else f"{'-':>15s}" for n in SETS))
