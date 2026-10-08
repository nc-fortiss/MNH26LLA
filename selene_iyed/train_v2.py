"""v2 training: everything from v1 plus what the team measured to help.

    bash cluster/run.sh train_v2.py --arch v2m             # Ahmed's medium net + all of the below
    bash cluster/run.sh train_v2.py --arch v2l --seed 1
    python train_v2.py --quick                             # 2-minute smoke test (any machine)

What changed against v1 (train.py, kept unchanged for comparison):
  architecture   stride-2 separable downsampling + context blocks (model.ARCHS, Ahmed / k-hesselmann)
  rotation       cut from the full 512x512 frame (Ahmed): no empty corners, soft75 label rule
  lighting       physics relighting to a random sun of 2-40 deg on --relight-p of the copies
                 (k-hesselmann's relight.py; website hint #2), our contrast trick kept, milder
  selection      mean of val_hard AUC and the relit lighting sweep (2..40 deg) AUC, not val_hard
                 alone, so the chosen epoch is robust to rotation AND lighting
  schedule       linear warm-up, then cosine decay (Ahmed)
Same as v1: uint8 input with gamma, PTQ 8/4/4 per-tensor, QAT, convert for Akida v1, map on AKD1000.

Pool: --pool independently augmented copies of the training set, generated once on all CPU
workers (each copy: every frame relit or not, every crop its own angle / flip / contrast), cycled
one copy per epoch.
"""
import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # server: 12 CPUs, 4096 threads per account

import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from train import CPUS, fmt, keras_predict, score

ROOT = Path(__file__).parent
MAIN_SETS = ("val_clean", "val_rot", "val_hard")
SWEEP = (2, 5, 10, 20, 30, 40)
EPOCH_SWEEP_N = 512   # crops per relit set scored every epoch (full sets at the end)


# ------------------------------------------------------------------ data
_W = {}


def _init_worker(rule, relight_p, contrast_p, gamma, augment):
    import pandas as pd
    _W.update(X=np.load(ROOT / "train" / "X.npy", mmap_mode="r"),
              Y=np.load(ROOT / "train" / "y.npy"), V=np.load(ROOT / "train" / "valid.npy"),
              meta=pd.read_csv(ROOT / "train" / "index.csv").iloc[::4].reset_index(drop=True),
              rule=rule, relight_p=relight_p, contrast_p=contrast_p, gamma=gamma, augment=augment)


def _make_frames(args):
    """Worker: one augmented version of frames [lo, hi) -> their 4 crops each."""
    from augment import make_sample_v2, stitch_frame
    from preprocess import normalize, quantize
    from relight import RelightRanges, relight_frame
    lo, hi, seed, copy = args
    W = _W
    n = 4 * (hi - lo)
    x = np.empty((n, 256, 256), np.uint8)
    y = np.empty((n, 16, 16), np.uint8)
    v = np.empty((n, 16, 16), np.uint8)
    relit = 0
    for j, f in enumerate(range(lo, hi)):
        sl = slice(4 * f, 4 * f + 4)
        if not W["augment"]:
            for q in range(4):
                x[4 * j + q] = quantize(normalize(np.asarray(W["X"][4 * f + q], np.float32)), W["gamma"])
            y[4 * j:4 * j + 4], v[4 * j:4 * j + 4] = W["Y"][sl], W["V"][sl]
            continue
        rng = np.random.default_rng([seed, copy, f])
        frame = stitch_frame(np.asarray(W["X"][sl], np.float32))
        if rng.random() < W["relight_p"]:
            row = W["meta"].iloc[f]
            p, e2 = RelightRanges().sample(rng, float(row.sun_elevation_deg))
            frame = relight_frame(frame, row, e2, p)[0]
            relit += 1
        fy, fv = stitch_frame(W["Y"][sl]), stitch_frame(W["V"][sl])
        for q in range(4):
            x[4 * j + q], y[4 * j + q], v[4 * j + q] = make_sample_v2(
                frame, fy, fv, q, rng, W["rule"], W["contrast_p"], W["gamma"])
    return copy, 4 * lo, x, y, v, relit


def build_pool(n_frames, copies, seed, a):
    t = time.time()
    n = 4 * n_frames
    X = np.empty((copies, n, 256, 256, 1), np.uint8)
    T = np.empty((copies, n, 16, 16, 2), np.float32)
    step = 16
    jobs = [(lo, min(lo + step, n_frames), seed, c) for c in range(copies) for lo in range(0, n_frames, step)]
    relit = 0
    with Pool(a.workers, initializer=_init_worker,
              initargs=(a.rule, a.relight_p, a.contrast_p, a.gamma, not a.no_aug)) as p:
        for c, lo, x, y, v, r in p.imap_unordered(_make_frames, jobs):
            hi = lo + len(x)
            X[c, lo:hi, ..., 0] = x
            T[c, lo:hi, ..., 0] = y
            T[c, lo:hi, ..., 1] = v
            relit += r
    print(f"augmentation pool: {copies} x {n} crops in {time.time() - t:.0f} s ({X.nbytes / 1e9:.1f} GB) | "
          f"relit frames {relit / max(copies * n_frames, 1):.0%} | valid cells {T[..., 1].mean():.1%} | "
          f"landable {T[..., 0][T[..., 1] == 1].mean():.3f}", flush=True)
    return X, T


def load_sets(gamma, limit=None, sweep_limit=None):
    from make_val_sets import out_dir
    d0 = out_dir(gamma)
    main, sweep = {}, {}
    for name in MAIN_SETS:
        d = d0 / name
        if not d.exists():
            raise SystemExit(f"{d} missing -- run: python make_val_sets.py --gamma {gamma:g} --sweep")
        main[name] = (np.load(d / "X.npy")[:limit][..., None], np.load(d / "y.npy")[:limit],
                      np.load(d / "valid.npy")[:limit])
    for e in SWEEP:
        d = d0 / f"relit_e{e}"
        if d.exists():
            k = sweep_limit if sweep_limit is not None else limit
            sweep[f"relit_e{e}"] = (np.load(d / "X.npy", mmap_mode="r")[:k][..., None],
                                    np.load(d / "y.npy")[:k], np.load(d / "valid.npy")[:k])
    if not sweep:
        print("WARNING: no relit sweep found -> selecting on val_hard only "
              "(build it: python make_val_sets.py --sweep)")
    return main, sweep


def summarize(r):
    """Adds sweep mean / worst and the selection score to a score dict."""
    sw = [r[k]["auc"] for k in r if k.startswith("relit_e")]
    out = {"val_clean": r["val_clean"]["auc"], "val_rot": r["val_rot"]["auc"], "val_hard": r["val_hard"]["auc"],
           "succ1_hard": r["val_hard"]["succ1"]}
    if sw:
        out.update(sweep_mean=round(float(np.mean(sw)), 4), sweep_worst=round(float(np.min(sw)), 4))
        out["select"] = round((out["val_hard"] + out["sweep_mean"]) / 2, 4)
    else:
        out["select"] = out["val_hard"]
    return out


def fmt_sum(s):
    keys = ("val_clean", "val_rot", "val_hard", "sweep_mean", "sweep_worst", "succ1_hard", "select")
    return "  ".join(f"{k} {s[k]:.4f}" for k in keys if k in s)


def fit_stage(model, X, T, sets, epochs, lr, warmup, batch, label, log):
    """Train epoch by epoch on cycling pool copies; keep the best weights on the selection score."""
    from akida_utils import get_keras
    from model import masked_bce
    keras = get_keras()
    spe = int(np.ceil(X.shape[1] / batch))
    warm = warmup * spe
    decay = max(epochs * spe - warm, 1)
    if warm:
        sched = keras.optimizers.schedules.CosineDecay(0.0, decay, alpha=0.05, warmup_target=lr, warmup_steps=warm)
    else:
        sched = keras.optimizers.schedules.CosineDecay(lr, decay, alpha=0.05)
    model.compile(optimizer=keras.optimizers.Adam(sched), loss=masked_bce)
    best, best_w = -1.0, model.get_weights()
    for e in range(epochs):
        t = time.time()
        h = model.fit(X[e % X.shape[0]], T[e % X.shape[0]], batch_size=batch, epochs=1, shuffle=True, verbose=0)
        s = summarize(score(keras_predict(model), sets))
        mark = ""
        if s["select"] > best:
            best, best_w, mark = s["select"], model.get_weights(), "  * best"
        loss = float(h.history["loss"][0])
        print(f"[{label}] epoch {e + 1:3d}/{epochs}  loss {loss:.4f}  {fmt_sum(s)}  ({time.time() - t:.0f}s){mark}",
              flush=True)
        log.append({"stage": label, "epoch": e + 1, "loss": loss, **s})
    model.set_weights(best_w)
    return model


# ------------------------------------------------------------------ main
def main():
    from model import ARCHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="v2m", choices=["v1", *ARCHS])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--qepochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--qlr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=2, help="warm-up epochs before cosine decay")
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--pool", type=int, default=10, help="augmented copies of the train set")
    ap.add_argument("--rule", default="soft75", choices=["strict", "soft75", "majority"])
    ap.add_argument("--relight-p", type=float, default=0.5, help="share of frames physically relit")
    ap.add_argument("--contrast-p", type=float, default=0.3)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--name", default=None, help="run folder name (default from the settings)")
    ap.add_argument("--workers", type=int, default=min(CPUS, os.cpu_count()))
    ap.add_argument("--quick", action="store_true", help="tiny smoke test")
    a = ap.parse_args()
    if a.quick:
        a.epochs, a.qepochs, a.pool, a.warmup = 1, 1, 1, 0

    name = a.name or (f"v2_{a.arch}_{'noaug' if a.no_aug else f'relit{a.relight_p:g}'}_g{a.gamma:g}_seed{a.seed}"
                      + ("_quick" if a.quick else ""))
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    print("run:", out, vars(a), flush=True)

    # pool first: fork the workers before TensorFlow starts its threads
    n_frames = len(np.load(ROOT / "train" / "y.npy", mmap_mode="r")) // 4
    if a.quick:
        n_frames = 64
    X, T = build_pool(n_frames, a.pool, a.seed, a)
    main_sets, sweep = load_sets(a.gamma, limit=128 if a.quick else None,
                                 sweep_limit=128 if a.quick else EPOCH_SWEEP_N)
    epoch_sets = {**main_sets, **sweep}

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(CPUS)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    from akida_utils import akida_predict, map_and_count_nps, ptq, to_akida
    from model import build
    tf.keras.utils.set_random_seed(a.seed)
    print("GPU:", tf.config.list_physical_devices("GPU") or "none (CPU only)")

    log, results = [], {"args": vars(a)}

    # 1. float training
    model = build(a.arch, l2=a.l2)
    results["params"] = model.count_params()
    print(f"{a.arch}: {results['params']:,} params")
    model = fit_stage(model, X, T, epoch_sets, a.epochs, a.lr, a.warmup, a.batch, "float", log)
    model.save(out / "float.h5")

    # full sweep for the final scores
    _, sweep_full = load_sets(a.gamma, limit=128 if a.quick else None)
    final_sets = {**main_sets, **sweep_full}
    results["float"] = summarize(score(keras_predict(model), final_sets))
    print("FLOAT ", fmt_sum(results["float"]), flush=True)

    # 2. PTQ: calibration on CLEAN (un-augmented) train crops, same preprocessing as the chip
    from preprocess import normalize, quantize
    Xtr = np.load(ROOT / "train" / "X.npy", mmap_mode="r")
    pick = np.linspace(0, len(Xtr) - 1, min(1024, 4 * n_frames)).astype(int)
    calib = quantize(normalize(np.asarray(Xtr[pick], np.float32)), a.gamma)[..., None]
    qmodel = ptq(model, calib)
    results["ptq"] = summarize(score(keras_predict(qmodel), final_sets))
    print("PTQ   ", fmt_sum(results["ptq"]), flush=True)

    # 3. QAT
    qmodel = fit_stage(qmodel, X, T, epoch_sets, a.qepochs, a.qlr, 0, a.batch, "qat", log)
    results["qat"] = summarize(score(keras_predict(qmodel), final_sets))
    print("QAT   ", fmt_sum(results["qat"]), flush=True)

    # 4. Akida v1: convert, score in software (unmapped), compare with QAT
    ak = to_akida(qmodel)
    ak.summary()
    fbz = out / "model_v1.fbz"
    ak.save(str(fbz))
    results["akida"] = summarize(score(lambda x: akida_predict(ak, x), epoch_sets))  # sweep: 512/elev.
    print("AKIDA ", fmt_sum(results["akida"]), "(sweep on", EPOCH_SWEEP_N, "crops per elevation)", flush=True)
    x0 = main_sets["val_clean"][0][:64]
    q0 = np.asarray(qmodel.predict(x0, verbose=0)).ravel()
    a0 = akida_predict(ak, x0).ravel()
    results["qat_vs_akida_corr"] = round(float(np.corrcoef(q0, a0)[0, 1]), 4)
    print("QAT vs Akida output correlation:", results["qat_vs_akida_corr"])

    # 5. map a fresh copy on AKD1000
    try:
        results["nps"] = map_and_count_nps(fbz)
        results["mapped"] = True
    except Exception as e:  # noqa: BLE001
        results["mapped"] = f"FAILED: {e}"
    print("mapped on AKD1000:", results["mapped"], "| NPs:", results.get("nps"), "of 78")

    (out / "results.json").write_text(json.dumps(results, indent=2))
    import pandas as pd
    pd.DataFrame(log).to_csv(out / "history.csv", index=False)
    print("\n================ summary (AUC) ================")
    for stage in ("float", "ptq", "qat", "akida"):
        print(f"{stage:6s} {fmt_sum(results[stage])}")
    print("v1 (ours, chip): val_clean 0.9376  val_rot 0.9319  val_hard 0.9309 | 22k params, 71 NPs")
    print("saved:", out)


if __name__ == "__main__":
    main()
