"""Step 7: train -> PTQ -> QAT -> convert to Akida v1 -> score -> map.

    bash cluster/run.sh train.py                    # full run (server, in tmux)
    bash cluster/run.sh train.py --seed 1
    bash cluster/run.sh train.py --no-aug           # ablation: no augmentation
    python train.py --quick                         # 2-minute smoke test (any machine)

Stages, each scored on val_clean / val_rot / val_hard:
  1. float training   (augmented uint8 images, masked loss)
  2. PTQ              (8/4/4 bits, calibration = clean uint8 TRAIN crops)
  3. QAT              (fine-tune the quantized model, lower learning rate)
  4. convert v1       (Akida model, software inference, must match QAT)
  5. map on AKD1000   (fresh copy from disk, count NPs of 78)

Model selection uses val_hard (low sun + rotated), NOT val_clean: README sec. 5
shows val_clean ranks robustness choices backwards.

Augmentation: a pool of --pool independently augmented copies of the training set
is generated once (all CPU cores) and cycled, one copy per epoch.
"""
import argparse
import json
import os

# The server reports 64 cores but our account gets 12 CPUs and 4096 threads in
# total. One math thread per process, set BEFORE numpy loads -- otherwise every
# pool worker starts 64 BLAS threads and the account hits its thread limit.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
SETS = ("val_clean", "val_rot", "val_hard")
SELECT_ON = "val_hard"
CPUS = 12  # our share of the server (guide: 12 cores)


# ------------------------------------------------------------------ data
_W = {}


def _init_worker():
    _W["X"] = np.load(ROOT / "train" / "X.npy", mmap_mode="r")
    _W["Y"] = np.load(ROOT / "train" / "y.npy")
    _W["V"] = np.load(ROOT / "train" / "valid.npy")


def _make_chunk(args):
    """Worker: one augmented version of crops [lo, hi)."""
    from augment import make_sample
    lo, hi, seed, augment = args
    rng = np.random.default_rng(seed) if augment else None
    x = np.empty((hi - lo, 256, 256), np.uint8)
    y = np.empty((hi - lo, 16, 16), np.uint8)
    v = np.empty((hi - lo, 16, 16), np.uint8)
    for j, i in enumerate(range(lo, hi)):
        x[j], y[j], v[j] = make_sample(_W["X"][i], _W["Y"][i], _W["V"][i], rng)
    return lo, x, y, v


def build_pool(n, copies, seed, augment, workers):
    """(copies, n, 256, 256, 1) uint8 inputs + (copies, n, 16, 16, 2) float32 targets
    where target[..., 0] = label, target[..., 1] = valid."""
    t = time.time()
    X = np.empty((copies, n, 256, 256, 1), np.uint8)
    T = np.empty((copies, n, 16, 16, 2), np.float32)
    step = 128
    jobs = [(c, lo, min(lo + step, n)) for c in range(copies) for lo in range(0, n, step)]
    with Pool(workers, initializer=_init_worker) as p:
        args = [(lo, hi, seed * 100_003 + c * 7_919 + lo, augment) for c, lo, hi in jobs]
        for (c, _, _), (lo, x, y, v) in zip(jobs, p.imap(_make_chunk, args)):
            hi = lo + len(x)
            X[c, lo:hi, ..., 0] = x
            T[c, lo:hi, ..., 0] = y
            T[c, lo:hi, ..., 1] = v
    print(f"augmentation pool: {copies} x {n} crops in {time.time() - t:.0f} s "
          f"({X.nbytes / 1e9:.1f} GB), valid cells {T[..., 1].mean():.1%}")
    return X, T


def load_val_sets(limit=None):
    sets = {}
    for name in SETS:
        d = ROOT / "prepared" / name
        if not d.exists():
            raise SystemExit(f"{d} missing -- run make_val_sets.py first")
        sl = slice(0, limit)
        sets[name] = (np.load(d / "X.npy")[sl][..., None],
                      np.load(d / "y.npy")[sl], np.load(d / "valid.npy")[sl])
    return sets


# ------------------------------------------------------------------ scoring
def score(predict_fn, sets):
    from evaluate import auc, success_at_1
    out = {}
    for name, (x, y, v) in sets.items():
        s = np.asarray(predict_fn(x), np.float32).reshape(len(x), 16, 16)
        out[name] = {"auc": round(auc(s, y, v), 4), "succ1": round(success_at_1(s, y, v), 4)}
    return out


def fmt(r):
    return "  ".join(f"{k} {v['auc']:.4f}/{v['succ1']:.3f}" for k, v in r.items())


def keras_predict(model):
    return lambda x: model.predict(x, batch_size=64, verbose=0)


def fit_stage(model, X, T, sets, epochs, lr, batch, label, log):
    """Train epoch by epoch on cycling pool copies; keep the best weights on val_hard."""
    from akida_utils import get_keras
    from model import masked_bce
    keras = get_keras()
    steps = epochs * int(np.ceil(X.shape[1] / batch))
    sched = keras.optimizers.schedules.CosineDecay(lr, decay_steps=max(steps, 1), alpha=0.05)
    model.compile(optimizer=keras.optimizers.Adam(sched), loss=masked_bce)
    best, best_w = -1.0, model.get_weights()
    for e in range(epochs):
        t = time.time()
        k = e % X.shape[0]
        h = model.fit(X[k], T[k], batch_size=batch, epochs=1, shuffle=True, verbose=0)
        r = score(keras_predict(model), sets)
        sel = r[SELECT_ON]["auc"]
        mark = ""
        if sel > best:
            best, best_w, mark = sel, model.get_weights(), "  * best"
        loss = float(h.history["loss"][0])
        print(f"[{label}] epoch {e + 1:3d}/{epochs}  loss {loss:.4f}  {fmt(r)}  "
              f"({time.time() - t:.0f}s){mark}", flush=True)
        log.append({"stage": label, "epoch": e + 1, "loss": loss, **{
            f"{n}_{m}": r[n][m] for n in r for m in r[n]}})
    model.set_weights(best_w)
    return model


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--qepochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--qlr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--pool", type=int, default=10, help="augmented copies of train set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--activation", default="relu6")
    ap.add_argument("--workers", type=int, default=min(CPUS, os.cpu_count()))
    ap.add_argument("--quick", action="store_true", help="tiny smoke test")
    a = ap.parse_args()
    if a.quick:
        a.epochs, a.qepochs, a.pool = 1, 1, 1

    name = f"{'noaug' if a.no_aug else 'aug'}_{a.activation}_seed{a.seed}" + ("_quick" if a.quick else "")
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    print("run:", out, vars(a))

    # augmentation pool FIRST: fork the workers before TensorFlow starts its threads
    n = len(np.load(ROOT / "train" / "y.npy", mmap_mode="r"))
    if a.quick:
        n = 256
    X, T = build_pool(n, a.pool, a.seed, not a.no_aug, a.workers)
    sets = load_val_sets(limit=128 if a.quick else None)

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(CPUS)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    from akida_utils import map_and_count_nps, ptq, to_akida, akida_predict
    from model import build_model
    tf.keras.utils.set_random_seed(a.seed)
    print("GPU:", tf.config.list_physical_devices("GPU") or "none (CPU only)")
    log, results = [], {"args": vars(a)}

    # 1. float training
    model = build_model(activation=a.activation)
    print(f"params: {model.count_params():,}")
    model = fit_stage(model, X, T, sets, a.epochs, a.lr, a.batch, "float", log)
    model.save(out / "float.h5")
    results["float"] = score(keras_predict(model), sets)
    print("FLOAT  ", fmt(results["float"]))

    # 2. PTQ: calibration on CLEAN (un-augmented) uint8 train crops, chip-identical
    from preprocess import to_uint8_batched
    Xtr = np.load(ROOT / "train" / "X.npy", mmap_mode="r")
    pick = np.linspace(0, len(Xtr) - 1, min(1024, n)).astype(int)
    calib = to_uint8_batched(np.asarray(Xtr[pick]))[..., None]
    qmodel = ptq(model, calib)
    results["ptq"] = score(keras_predict(qmodel), sets)
    print("PTQ    ", fmt(results["ptq"]))

    # 3. QAT: fine-tune the quantized model on the same augmented data
    qmodel = fit_stage(qmodel, X, T, sets, a.qepochs, a.qlr, a.batch, "qat", log)
    results["qat"] = score(keras_predict(qmodel), sets)
    print("QAT    ", fmt(results["qat"]))

    # 4. convert to Akida v1 and score in Akida software (unmapped model)
    ak = to_akida(qmodel)
    ak.summary()
    fbz = out / "model_v1.fbz"
    ak.save(str(fbz))
    results["akida"] = score(lambda x: akida_predict(ak, x), sets)
    print("AKIDA  ", fmt(results["akida"]))
    x0 = sets["val_clean"][0][:64]
    q0 = np.asarray(qmodel.predict(x0, verbose=0)).ravel()
    a0 = akida_predict(ak, x0).ravel()
    results["qat_vs_akida_corr"] = round(float(np.corrcoef(q0, a0)[0, 1]), 4)
    print("QAT vs Akida output correlation:", results["qat_vs_akida_corr"],
          "(should be ~1.0; low = input scaling problem)")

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
    print("\n================ summary (AUC / success@1) ================")
    for stage in ("float", "ptq", "qat", "akida"):
        print(f"{stage:6s} {fmt(results[stage])}")
    print("reference to beat (rot arm, README): val_clean AUC 0.9271, test AUC 0.8878")
    print("saved:", out)


if __name__ == "__main__":
    main()
