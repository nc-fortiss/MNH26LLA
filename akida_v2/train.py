"""Train one Akida v2 model and test it in the bit-accurate simulator, with a score after every stage.

    python train.py --quick                                        # 2-minute smoke test
    python train.py --run-name v2_port                             # v1 submission network, v2 layers, 4 bit
    python train.py --run-name v2_8bit --bits 8                    # 8-bit weights + activations
    python train.py --run-name v2_gelu --bits 8 --activation gelu  # look-up-table activation
    python train.py --run-name v2_res --bits 8 --extra-blocks --res-blocks 6   # residual context stack
    python train.py --run-name v2_invres --bits 8 --activation gelu --extra-blocks --res-blocks 6 --res-type invres

Same stages and the same data, augmentation, metrics and robustness sets as
pipeline/train.py (imported from there), so v1 and v2 numbers are directly comparable:
  1. float     train the normal 32-bit Keras model
  2. ptq       post-training quantization with the v2 rules
  3. qat       quantization-aware training to win accuracy back
  4. akida     convert to an Akida v2 model (.fbz), run it in the chip simulator; optional fit
               report on virtual IPv2 devices
  5. stress    rotation + lighting sweep (landing/stress.py)
Everything lands in akida_v2/runs/<run-name>/.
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

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

import landing_v2  # noqa: F401  (puts pipeline on the path)
from landing import data, stress
from landing.metrics import ValScores, masked_bce, scores
from landing_v2 import akida_tools
from landing_v2.config import V2Config
from landing_v2.model import build_model, receptive_field


def parse_args() -> V2Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c = V2Config()
    p.add_argument("--run-name", default="v2_port")
    p.add_argument("--seed", type=int, default=c.seed)
    p.add_argument("--stem-filters", type=int, default=c.stem_filters)
    p.add_argument("--widths", type=int, nargs=3, default=list(c.widths))
    p.add_argument("--extra-blocks", type=int, nargs="*", default=list(c.extra_blocks))
    p.add_argument("--res-blocks", type=int, default=c.res_blocks, help="residual blocks (Add) at 16x16")
    p.add_argument("--res-type", default=c.res_type, choices=["res", "invres"],
                   help="res: dw3x3 + 1x1 | invres: ConvNeXt-like, dw kxk + expand + linear projection")
    p.add_argument("--res-kernel", type=int, default=c.res_kernel, choices=[3, 5, 7])
    p.add_argument("--res-expand", type=int, default=c.res_expand)
    p.add_argument("--skip32", type=int, default=c.skip32, help="channels of a 32x32 shortcut (Concatenate), 0 = off")
    p.add_argument("--context", action="store_true", help="coarse-context branch 16 -> 4 -> 16 (DepthwiseConv2DTranspose)")
    p.add_argument("--stem-kernel", type=int, default=c.stem_kernel, choices=[3, 5, 7])
    p.add_argument("--activation", default=c.activation, choices=["relu6", "relu", "gelu", "silu", "leaky"])
    p.add_argument("--bits", type=int, default=c.weight_bits, choices=[4, 8],
                   help="weight and activation bits (first layer weights are always 8 bit)")
    p.add_argument("--epochs", type=int, default=c.epochs)
    p.add_argument("--batch-size", type=int, default=c.batch_size)
    p.add_argument("--lr", type=float, default=c.lr)
    p.add_argument("--augment", default=c.augment, help="none | flip_rot90 | rot | lowsun | relight, combine with +")
    p.add_argument("--lowsun-p", type=float, default=c.lowsun_p)
    p.add_argument("--relight-p", type=float, default=c.relight_p)
    p.add_argument("--sun-range", type=float, nargs=2, default=list(c.sun_range))
    p.add_argument("--qat-epochs", type=int, default=c.qat_epochs)
    p.add_argument("--qat-lr", type=float, default=c.qat_lr)
    p.add_argument("--akida-eval-n", type=int, default=c.akida_eval_n)
    p.add_argument("--quick", action="store_true")
    a = vars(p.parse_args())
    a["weight_bits"] = a["activation_bits"] = a.pop("bits")
    a["widths"], a["extra_blocks"], a["sun_range"] = tuple(a["widths"]), tuple(a["extra_blocks"]), tuple(a["sun_range"])
    cfg = V2Config(**a)
    if cfg.quick:
        cfg.run_name, cfg.epochs, cfg.qat_epochs = cfg.run_name + "_quick", 2, 1
        cfg.calib_samples, cfg.akida_eval_n = 64, 32
    return cfg


def fit(model, train_ds, val, epochs, lr, ckpt):
    """Same as pipeline/train.py: cosine learning rate, keep the best val-AUC weights."""
    steps = epochs * len(train_ds)
    model.compile(optimizer=keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(lr, steps)),
                  loss=masked_bce)
    callbacks = [ValScores(val),
                 keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_auc", mode="max",
                                                 save_best_only=True, save_weights_only=True)]
    hist = model.fit(train_ds, epochs=epochs, callbacks=callbacks, verbose=2)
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
    train, val = data.load("train", limit[0]), data.load("val", limit[1])
    relit = data.load_relit("train", limit[0]) if "relight" in cfg.augment else None
    train_ds = data.make_dataset(train, cfg.batch_size, shuffle=True, augment=cfg.augment, seed=cfg.seed,
                                 lowsun_p=cfg.lowsun_p, relit=relit, relight_p=cfg.relight_p,
                                 sun_range=cfg.sun_range)
    print(f"train {len(train['x'])} crops | val {len(val['x'])} crops | base rate {train['y'].mean():.3f}")
    results, t0 = {}, time.time()

    # 1. float ---------------------------------------------------------------------------
    model = build_model(cfg)
    model.summary(line_length=100)
    print(f"receptive field: {receptive_field(cfg)} px per output cell")
    h_float = fit(model, train_ds, val, cfg.epochs, cfg.lr, out / "float.weights.h5")
    results["float"] = scores(model.predict(val["x"], verbose=0), val["y"], val["valid"])
    print("float:", results["float"])

    # 2. post-training quantization (v2 rules) -------------------------------------------
    calib_idx = np.random.default_rng(cfg.seed).choice(len(train["x"]), min(cfg.calib_samples, len(train["x"])),
                                                       replace=False)
    qmodel = akida_tools.quantize_v2(model, train["x"][np.sort(calib_idx)], cfg)
    results["ptq"] = scores(qmodel.predict(val["x"], verbose=0), val["y"], val["valid"])
    print("ptq:", results["ptq"])

    # 3. quantization-aware training -----------------------------------------------------
    h_qat = fit(qmodel, train_ds, val, cfg.qat_epochs, cfg.qat_lr, out / "qat.weights.h5")
    q_logits = qmodel.predict(val["x"], verbose=0)
    results["qat"] = scores(q_logits, val["y"], val["valid"])
    print("qat:", results["qat"])

    # 4. convert to Akida v2, run the chip simulator; fit report is informational ---------
    fbz = out / "model.fbz"
    akida_tools.convert_v2(qmodel).save(str(fbz))
    n = cfg.akida_eval_n or len(val["x"])
    a_logits = akida_tools.akida_predict(fbz, val["x"][:n])
    results["akida"] = scores(a_logits, val["y"][:n], val["valid"][:n])
    results["akida"]["max_abs_diff_vs_qat"] = float(np.abs(a_logits - q_logits[:n]).max())
    print("akida (v2 simulator):", results["akida"])
    results["hardware"] = akida_tools.hardware_report(fbz)
    print("fit on virtual IPv2 devices:", results["hardware"])

    # 5. general robustness: rotation + lighting sweep -----------------------------------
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
    print(f"{results['params']:,} params | receptive field {receptive_field(cfg)} px | "
          f"{results['minutes']} min | saved to {out}")


if __name__ == "__main__":
    main()
