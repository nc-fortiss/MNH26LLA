"""Frame-based datasets: relight whole 512x512 frames, then cut rotated crops from inside them.

    python precompute_frames.py --val          # evaluation sets for landing/stress.py
    python precompute_frames.py --train        # training set: physics relighting + frame-based rotation

Rotation uses Ahmed's frame-based method unchanged (`preprocess/rotation/rotate.py`): the 4 crops
of a frame are stitched, the frame is rotated, and a 256x256 crop is cut from inside it, so there
are no black corners. Labels at odd angles follow his area-agreement rules.

--val    CACHE_DIR/stress_frame/val/: every val crop rotated by its own random angle (same angles
         as landing/stress.py), labelled with the soft75 rule: a cell is kept if >= 75 % of its area
         lies on original cells with one label, and gets that label (the majority, which nearly
         always equals the nearest-cell label of landing.data.rotate, so neither training rule is
         favoured). The strict rule would keep only ~55 % of the cells, mostly the easy ones inside
         uniform regions. rot.npy, and relit_e<E>.npy for the lighting sweep: the frame is relit
         to E first (same randomized photometry as precompute_relit.py --sweep), then cut.
--train  <cache>/rotation/combined/base_soft75_relit/train/: the same rows, angles, positions,
         mirrors and labels as Ahmed's base_soft75 (build it first, see preprocess/README.md);
         only the images differ: each frame version is physically relit with probability
         --relight-p (photometry and sun 2-40 deg drawn per version, RelightRanges). Rows that are
         not relit are identical to base_soft75, so a comparison isolates the relighting.
"""
import argparse
import json
import math
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from landing.config import CACHE_DIR, DATA_DIR, ROOT
from landing.preprocess import to_uint8
from landing.relight import RelightRanges, relight_frame, split_crops, stitch

sys.path.insert(0, str(ROOT.parent))                                # repo root: Ahmed's preprocess/
from preprocess.rotation import rotate                              # noqa: E402

RANGES = RelightRanges()
SWEEP = (2, 5, 10, 20, 30, 40)            # = landing.stress.SWEEP (kept TF-free here)
ROT_DIR = CACHE_DIR.parent / "rotation"   # where Ahmed's builders write
SOFT75_DIR = ROT_DIR / "combined" / "base_soft75"
OUT_TRAIN = ROT_DIR / "combined" / "base_soft75_relit"
OUT_VAL = CACHE_DIR / "stress_frame" / "val"

_X = _META = _CLEAR = _VALID = _JOB = None


def _init(split, job):
    global _X, _META, _CLEAR, _VALID, _JOB
    _X = np.load(DATA_DIR / split / "X.npy", mmap_mode="r")
    _META = pd.read_csv(DATA_DIR / split / "index.csv").iloc[::4].reset_index(drop=True)
    _CLEAR, _VALID = np.load(DATA_DIR / split / "clear.npy"), np.load(DATA_DIR / split / "valid.npy")
    _JOB = job


def _frame(f):
    """Raw float frame f, its metadata row and its 32x32 clearance / valid grids."""
    grid = lambda a: stitch(a[4 * f:4 * f + 4])
    return stitch(_X[4 * f:4 * f + 4]), _META.iloc[f], grid(_CLEAR), grid(_VALID)


def _cut(img, clear_g, valid_g, f, angles, centers, flips, rule):
    """The 4 rotated crops of frame f, cut from `img`: (4, 256, 256) uint8, y and valid (4, 16, 16)."""
    out = [rotate.from_frame_rules(img, clear_g, valid_g, angles[4 * f + q], centers[4 * f + q], flips[4 * f + q],
                                   {"r": rule}) for q in range(4)]
    return (to_uint8(np.stack([o[0] for o in out])), np.stack([o[1]["r"][0] for o in out]),
            np.stack([o[1]["r"][1] for o in out]))


# ------------------------------------------------------------------------------------- val
def _val_one(f):
    angles, centers = _JOB
    frame, row, clear_g, valid_g = _frame(f)
    flips = np.zeros(len(angles), bool)
    x, y, v = _cut(frame, clear_g, valid_g, f, angles, centers, flips, rotate.SOFT)
    relit = {}
    for e in SWEEP:
        p, _ = RANGES.sample(np.random.default_rng([7, f, e]), float(row.sun_elevation_deg))  # = precompute_relit sweep
        relit[e] = _cut(relight_frame(frame, row, float(e), p)[0], clear_g, valid_g, f, angles, centers, flips,
                        rotate.SOFT)[0]
    return f, x, y, v, relit


def run_val(workers, seed=0):
    n = len(pd.read_csv(DATA_DIR / "val" / "index.csv"))
    # same angles as landing.stress._angles(n, seed) (radians there, counter-clockwise degrees here)
    angles = np.degrees(np.random.default_rng(seed).uniform(0, 2 * math.pi, n).astype(np.float32)).astype(float)
    centers = np.array([rotate.clamp_center(i % 4, a) for i, a in enumerate(angles)])
    OUT_VAL.mkdir(parents=True, exist_ok=True)
    mm = lambda name: np.lib.format.open_memmap(OUT_VAL / name, "w+", np.uint8, (n, 256, 256))
    x, relit = mm("rot.npy"), {e: mm(f"relit_e{e}.npy") for e in SWEEP}
    y, v = np.zeros((n, 16, 16), np.uint8), np.zeros((n, 16, 16), np.uint8)
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=("val", (angles, centers))) as pool:
        for done, (f, xf, yf, vf, rf) in enumerate(pool.imap_unordered(_val_one, range(n // 4)), 1):
            s = slice(4 * f, 4 * f + 4)
            x[s], y[s], v[s] = xf, yf, vf
            for e in SWEEP:
                relit[e][s] = rf[e]
            _progress("val", done, n // 4, t0)
    for a in (x, *relit.values()):
        a.flush()
    np.save(OUT_VAL / "y.npy", y)
    np.save(OUT_VAL / "valid.npy", v)
    (OUT_VAL / "meta.json").write_text(json.dumps({
        "what": "val, each crop rotated by its own angle, cut from inside the frame (no black corners), soft75 labels",
        "seed": seed, "rule": "soft75", "valid_share": float(v.mean()), "landable_share": float(y[v > 0].mean()),
        "sweep": SWEEP, "angle_deg": angles.round(3).tolist(), "center_px": centers.round(3).tolist()}, indent=1))
    print(f"val: wrote {OUT_VAL} | valid cells {v.mean():.1%}, landable share {y[v > 0].mean():.3f}")


# ----------------------------------------------------------------------------------- train
def _train_one(f):
    seed, p_relight, ext = _JOB
    frame, row, clear_g, valid_g = _frame(f)
    out, meta = {}, []
    for ver in range(4 + len(ext)):                                 # 0-3: 90-degree steps, 4+: arbitrary angles
        rng = np.random.default_rng([seed, f, ver])
        img, m = frame, {"frame": f, "version": ver, "relit": False, "e1": float(row.sun_elevation_deg)}
        if rng.random() < p_relight:
            p, e2 = RANGES.sample(rng, float(row.sun_elevation_deg))
            img = relight_frame(frame, row, e2, p)[0]
            m.update(relit=True, e2=e2, n=p.n, relief_gain=p.relief_gain, floor_frac=p.floor_frac)
        if ver < 4:                                                 # Ahmed's Type A: normalise, then rot90
            out[ver] = np.stack([np.rot90(c, ver) for c in to_uint8(split_crops(img))])
        else:                                                       # Ahmed's Type B, his angles / centres / flips
            angles, centers, flips = ext[ver - 4]
            out[ver] = _cut(img, clear_g, valid_g, f, angles, centers, flips, rotate.SOFT)[0]
        meta.append(m)
    return f, out, meta


def _ahmed_ext_params(em: dict):
    """Angles, centres and mirrors of Ahmed's extension at full precision (his meta.json rounds them,
    which can put a crop a fraction of a pixel outside the frame): replay his random generator in
    the same order as preprocess/rotation/build_extension.py, and check against the meta."""
    n, versions = em["original_crops"], em["versions"]
    rng = np.random.default_rng(em["seed"])
    angle, flip, center = np.empty(versions * n), np.empty(versions * n, bool), np.empty((versions * n, 2))
    for f in range(n // 4):
        for c in range(versions):
            for q in range(4):
                row = c * n + 4 * f + q
                angle[row], flip[row] = rng.uniform(0, 360), rng.random() < 0.5
                center[row] = rotate.clamp_center(q, angle[row], rng, em["jitter_px"])
    assert np.abs(angle - em["angle_deg"]).max() < 1e-3 and (flip == em["flip"]).all() \
        and np.abs(center - em["center_px"]).max() < 1e-3, "could not reproduce Ahmed's extension"
    return [(angle[k * n:(k + 1) * n], center[k * n:(k + 1) * n], flip[k * n:(k + 1) * n]) for k in range(versions)]


def run_train(workers, seed, p_relight):
    ext_meta = ROT_DIR / "ext_arbitrary" / "meta.json"
    if not (SOFT75_DIR / "train" / "y.npy").exists() or not ext_meta.exists():
        raise SystemExit(f"build Ahmed's base_soft75 first (preprocess/README.md): missing {SOFT75_DIR} or {ext_meta}")
    em = json.loads(ext_meta.read_text())
    n, versions = em["original_crops"], em["versions"]
    ext = _ahmed_ext_params(em)
    out = OUT_TRAIN / "train"
    out.mkdir(parents=True, exist_ok=True)
    total = (4 + versions) * n                                      # row order = base_soft75: version * n + crop
    x = np.lib.format.open_memmap(out / "x.npy", "w+", np.uint8, (total, 256, 256))
    rows, t0 = [], time.time()
    with Pool(workers, initializer=_init, initargs=("train", (seed, p_relight, ext))) as pool:
        for done, (f, crops, meta) in enumerate(pool.imap_unordered(_train_one, range(n // 4)), 1):
            for ver, xs in crops.items():
                x[ver * n + 4 * f:ver * n + 4 * f + 4] = xs
            rows += meta
            _progress("train", done, n // 4, t0)
    x.flush()
    for name in ("y", "valid"):                                     # labels: exactly Ahmed's soft75 labels
        np.save(out / f"{name}.npy", np.load(SOFT75_DIR / "train" / f"{name}.npy"))
    meta = pd.DataFrame(rows).sort_values(["version", "frame"])
    meta.to_csv(OUT_TRAIN / "meta.csv", index=False)
    print(f"train: wrote {out} | {total} crops, {meta.relit.mean():.0%} of frame versions relit")


def _progress(name, done, total, t0):
    if done % 50 == 0 or done == total:
        el = time.time() - t0
        print(f"{name}: {done}/{total} frames, {el / 60:.1f} min, ETA {el / done * (total - done) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--relight-p", type=float, default=0.5)
    args = ap.parse_args()
    if args.val:
        run_val(args.workers)
    if args.train:
        run_train(args.workers, args.seed, args.relight_p)
