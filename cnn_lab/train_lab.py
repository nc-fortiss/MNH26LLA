"""Train one lab network in float (no quantization or Akida conversion here).

Run from MNH26LLA/:
    python -m cnn_lab.train_lab --arch simple --quick                       # 2-minute smoke test
    python -m cnn_lab.train_lab --arch simple --run-name A_simple
    LANDING_CACHE=<rotation dataset dir> python -m cnn_lab.train_lab --arch medium --run-name B_medium --augment none
    python -m cnn_lab.train_lab --arch ambitious --run-name C_amb --epochs 60 --warmup-epochs 2 --kw l2=1e-5

Data, loss and scores come unchanged from reference_pipeline/landing/, so the AUC here is the
same number the reference reports (float val AUC 0.940). Everything lands in runs_lab/<run-name>/:
  model.keras    full float model, for the conversion script later
  best.weights.h5, history.csv, results.json, config.json
"""
import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["TF_USE_LEGACY_KERAS"] = "1"                            # MetaTF needs Keras 2 (tf_keras)

ROOT = Path(__file__).resolve().parent.parent                       # MNH26LLA/
sys.path.insert(0, str(ROOT / "reference_pipeline"))                # reuse the `landing` package

import pandas as pd
import tensorflow as tf
import tf_keras as keras

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

from landing import data                                            # noqa: E402
from landing.config import CACHE_DIR                                # noqa: E402
from landing.metrics import ValScores, masked_bce, scores           # noqa: E402

from .check_v1 import check, receptive_field                        # noqa: E402
from .models import ARCHS                                           # noqa: E402

RUNS_DIR = ROOT / "runs_lab"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", required=True, choices=list(ARCHS))
    p.add_argument("--run-name", default=None, help="default: the arch name")
    p.add_argument("--kw", nargs="*", default=[], help="builder arguments, e.g. n_ctx=6 l2=1e-5")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3, help="peak learning rate")
    p.add_argument("--warmup-epochs", type=int, default=0, help="linear ramp 0 -> lr before the cosine decay")
    p.add_argument("--augment", default="flip_rot90", choices=["none", "flip_rot90"],
                   help="use 'none' on a preprocess/ rotation dataset (already augmented)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="256 train / 128 val crops, 2 epochs")
    a = p.parse_args()
    a.kw = {k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in a.kw)}
    a.run_name = (a.run_name or a.arch) + ("_quick" if a.quick else "")
    if a.quick:
        a.epochs, a.warmup_epochs = 2, 0
    return a


def lr_schedule(lr, epochs, warmup_epochs, steps_per_epoch):
    """Cosine decay from lr to 0 over the run, with an optional linear warm-up at the start."""
    warm = warmup_epochs * steps_per_epoch
    decay = max(epochs * steps_per_epoch - warm, 1)
    if warm == 0:
        return keras.optimizers.schedules.CosineDecay(lr, decay)
    return keras.optimizers.schedules.CosineDecay(0.0, decay, warmup_target=lr, warmup_steps=warm)


def main():
    a = parse_args()
    keras.utils.set_random_seed(a.seed)
    out = RUNS_DIR / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(a), "data": str(CACHE_DIR)}, indent=2))
    print("GPUs:", tf.config.list_physical_devices("GPU") or "none - training on CPU")
    print("data:", CACHE_DIR)

    # model + Akida v1 rule check (stop before wasting GPU time on an illegal model)
    model = ARCHS[a.arch](**a.kw)
    model.summary(line_length=100)
    errors, warnings = check(model)
    for w in warnings:
        print("v1 warning:", w)
    if errors:
        sys.exit("Akida v1 rule check failed:\n  " + "\n  ".join(errors))
    rf = receptive_field(model)
    print(f"receptive field: {rf} px per output cell | {model.count_params():,} params")

    # data
    limit = (256, 128) if a.quick else (None, None)
    train, val = data.load("train", limit[0]), data.load("val", limit[1])
    train_ds = data.make_dataset(train, a.batch_size, shuffle=True, augment=a.augment, seed=a.seed)
    print(f"train {len(train['x'])} crops | val {len(val['x'])} crops | base rate {train['y'].mean():.3f}")

    # train: keep the weights of the epoch with the best val AUC
    ckpt = out / "best.weights.h5"
    model.compile(optimizer=keras.optimizers.Adam(lr_schedule(a.lr, a.epochs, a.warmup_epochs, len(train_ds))),
                  loss=masked_bce)
    callbacks = [ValScores(val),                                    # must run before the checkpoint
                 keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_auc", mode="max",
                                                 save_best_only=True, save_weights_only=True),
                 keras.callbacks.CSVLogger(str(out / "history.csv"))]
    t0 = time.time()
    model.fit(train_ds, epochs=a.epochs, callbacks=callbacks, verbose=2)
    minutes = (time.time() - t0) / 60
    model.load_weights(str(ckpt))
    model.save(out / "model.keras")

    res = scores(model.predict(val["x"], verbose=0), val["y"], val["valid"])
    res.update(arch=a.arch, kw=a.kw, params=int(model.count_params()), receptive_field=rf,
               epochs=a.epochs, minutes=round(minutes, 1), sec_per_epoch=round(60 * minutes / a.epochs, 1),
               best_epoch=int(pd.read_csv(out / "history.csv")["val_auc"].idxmax()) + 1)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(f"\n{a.run_name}: val AUC {res['auc']:.4f} (reference float 0.9400) | rec@1%FPR {res['rec_at_1fpr']:.4f} "
          f"| best epoch {res['best_epoch']}/{a.epochs} | {res['params']:,} params | {res['minutes']} min -> {out}")


if __name__ == "__main__":
    main()
