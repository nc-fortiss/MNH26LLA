"""Step 2: the whole pipeline, float model -> Akida v1 model, with a score after every stage.

    python train.py                                  # reference-size baseline
    python train.py --run-name wide --widths 32 64 128 --extra-blocks 128 128
    python train.py --quick                          # 2-minute smoke test
    python train.py --run-name rot_lowsun --augment rot+lowsun
    python train.py --run-name rot_relight --augment rot+relight   (after precompute_relit.py)

Stages (each is scored on val, so you can see where accuracy is lost):
  1. float     train the normal 32-bit Keras model
  2. ptq       post-training quantization to 4 bit (QuantizeML, Akida v1 rules)
  3. qat       a few epochs of quantization-aware training to win accuracy back
  4. akida     convert to an Akida model (.fbz), check it maps onto an AKD1000,
               and run it in the bit-accurate chip simulator
Everything lands in runs/<run-name>/.
"""
import argparse
import json
import os
import time
from dataclasses import asdict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["TF_USE_LEGACY_KERAS"] = "1"                            # MetaTF needs Keras 2 (tf_keras)

import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras as keras

if os.environ.get("LANDING_CPU_ONLY"):                              # setup/cpu_run.sh: leave the GPU alone
    tf.config.set_visible_devices([], "GPU")
for gpu in tf.config.list_physical_devices("GPU"):                 # don't grab all 6 GB up front
    tf.config.experimental.set_memory_growth(gpu, True)

from landing import akida_tools, data, stress
from landing.config import Config
from landing.metrics import ValScores, masked_bce, scores
from landing.model import build_model, receptive_field


def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c = Config()
    p.add_argument("--run-name", default=c.run_name)
    p.add_argument("--seed", type=int, default=c.seed)
    p.add_argument("--stem-filters", type=int, default=c.stem_filters)
    p.add_argument("--widths", type=int, nargs=3, default=list(c.widths))
    p.add_argument("--extra-blocks", type=int, nargs="*", default=list(c.extra_blocks))
    p.add_argument("--epochs", type=int, default=c.epochs)
    p.add_argument("--batch-size", type=int, default=c.batch_size)
    p.add_argument("--lr", type=float, default=c.lr)
    p.add_argument("--augment", default=c.augment, help="none | flip_rot90 | rot | lowsun | relight | albedo, combine with +")
    p.add_argument("--lowsun-p", type=float, default=c.lowsun_p)
    p.add_argument("--relight-p", type=float, default=c.relight_p)
    p.add_argument("--albedo-p", type=float, default=c.albedo_p)
    p.add_argument("--albedo-sigma", type=float, default=c.albedo_sigma)
    p.add_argument("--sun-range", type=float, nargs=2, default=list(c.sun_range),
                   help="target sun elevations (deg) for the lowsun shading augmentation")
    p.add_argument("--train-cache", default=c.train_cache,
                   help="prepared dataset folder with train/ (e.g. Ahmed's rotation sets); use with --augment none")
    p.add_argument("--epoch-crops", type=int, default=c.epoch_crops,
                   help="crops per epoch (0 = whole set); 5972 gives prepared datasets the usual number of steps")
    p.add_argument("--qat-epochs", type=int, default=c.qat_epochs)
    p.add_argument("--qat-lr", type=float, default=c.qat_lr)
    p.add_argument("--akida-eval-n", type=int, default=c.akida_eval_n)
    p.add_argument("--quick", action="store_true")
    a = vars(p.parse_args())
    a["widths"], a["extra_blocks"] = tuple(a["widths"]), tuple(a["extra_blocks"])
    a["sun_range"] = tuple(a["sun_range"])
    cfg = Config(**a)
    if cfg.quick:                                                   # tiny everything: does the pipeline run?
        cfg.run_name, cfg.epochs, cfg.qat_epochs = cfg.run_name + "_quick", 2, 1
        cfg.calib_samples, cfg.akida_eval_n = 64, 32
    return cfg


def fit(model, train_ds, val, epochs, lr, ckpt, steps_per_epoch=None):
    """Train with a cosine-decaying learning rate; keep the weights with the best val AUC."""
    steps = epochs * (steps_per_epoch or len(train_ds))
    model.compile(optimizer=keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(lr, steps)),
                  loss=masked_bce)
    callbacks = [ValScores(val),                                    # must run before the checkpoint
                 keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_auc", mode="max",
                                                 save_best_only=True, save_weights_only=True)]
    hist = model.fit(train_ds, epochs=epochs, steps_per_epoch=steps_per_epoch, callbacks=callbacks, verbose=2)
    model.load_weights(str(ckpt))
    return pd.DataFrame(hist.history)


def main():
    cfg = parse_args()
    keras.utils.set_random_seed(cfg.seed)
    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print("GPUs:", tf.config.list_physical_devices("GPU") or "none - training on CPU")

    limit = (256, 128) if cfg.quick else (None, None)
    if cfg.train_cache and "relight" in cfg.augment:
        raise SystemExit("--train-cache can't be combined with --augment relight (relit copies index CACHE_DIR rows)")
    train = data.load("train", limit[0], root=cfg.train_cache or None, mmap=bool(cfg.train_cache))
    val = data.load("val", limit[1])
    relit = data.load_relit("train", limit[0]) if "relight" in cfg.augment else None
    train_ds = data.make_dataset(train, cfg.batch_size, shuffle=True, augment=cfg.augment, seed=cfg.seed,
                                 lowsun_p=cfg.lowsun_p, relit=relit, relight_p=cfg.relight_p,
                                 sun_range=cfg.sun_range, albedo_p=cfg.albedo_p, albedo_sigma=cfg.albedo_sigma)
    spe = cfg.epoch_crops // cfg.batch_size if cfg.epoch_crops else None
    if spe:
        train_ds = train_ds.repeat()                                # epochs of epoch_crops, reshuffled each pass
    print(f"train {len(train['x'])} crops | val {len(val['x'])} crops | base rate {train['y'].mean():.3f}")
    results, t0 = {}, time.time()

    # 1. float ---------------------------------------------------------------------------
    model = build_model(cfg)
    model.summary(line_length=100)
    print(f"receptive field: {receptive_field(cfg)} px per output cell")
    h_float = fit(model, train_ds, val, cfg.epochs, cfg.lr, out / "float.weights.h5", spe)
    results["float"] = scores(model.predict(val["x"], verbose=0), val["y"], val["valid"])
    print("float:", results["float"])

    # 2. post-training quantization -----------------------------------------------------
    calib_idx = np.random.default_rng(cfg.seed).choice(len(train["x"]), min(cfg.calib_samples, len(train["x"])),
                                                       replace=False)
    qmodel = akida_tools.quantize_v1(model, train["x"][np.sort(calib_idx)])
    results["ptq"] = scores(qmodel.predict(val["x"], verbose=0), val["y"], val["valid"])
    print("ptq:", results["ptq"])

    # 3. quantization-aware training -----------------------------------------------------
    h_qat = fit(qmodel, train_ds, val, cfg.qat_epochs, cfg.qat_lr, out / "qat.weights.h5", spe)
    q_logits = qmodel.predict(val["x"], verbose=0)
    results["qat"] = scores(q_logits, val["y"], val["valid"])
    print("qat:", results["qat"])

    # 4. convert to Akida, check the hardware fit, run the chip simulator ----------------
    fbz = out / "model.fbz"
    akida_tools.convert_v1(qmodel).save(str(fbz))
    results["hardware"] = akida_tools.hardware_report(fbz)          # raises if it doesn't fit the AKD1000
    print("hardware (virtual AKD1000):", results["hardware"])
    n = cfg.akida_eval_n or len(val["x"])
    a_logits = akida_tools.akida_predict(fbz, val["x"][:n])
    results["akida"] = scores(a_logits, val["y"][:n], val["valid"][:n])
    results["akida"]["max_abs_diff_vs_qat"] = float(np.abs(a_logits - q_logits[:n]).max())
    print("akida:", results["akida"])

    # 5. general robustness: rotation + lighting sweep (landing/stress.py) -- what we select by
    if not cfg.quick:
        results["stress"] = stress.evaluate_fbz(fbz, stress.build(val), sun=val["sun"])
        stress.print_table({cfg.run_name: results["stress"]})

    results["params"], results["minutes"] = int(model.count_params()), round((time.time() - t0) / 60, 1)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    pd.concat({"float": h_float, "qat": h_qat}, names=["stage", "epoch"]).to_csv(out / "history.csv")

    print(f"\n{'stage':8s} {'AUC':>7s} {'rec@1%FPR':>10s} {'bal_acc':>8s}")
    for k in ("float", "ptq", "qat", "akida"):
        r = results[k]
        print(f"{k:8s} {r['auc']:7.4f} {r['rec_at_1fpr']:10.4f} {r['bal_acc']:8.4f}")
    hw = results["hardware"]
    print(f"NPs (incl. HRC): {hw['Minimal']['nps_incl_hrc']} minimal / {hw['AllNps']['nps_incl_hrc']} default mode "
          f"| {results['params']:,} params | {results['minutes']} min | saved to {out}")


if __name__ == "__main__":
    main()
