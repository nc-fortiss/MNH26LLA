"""Take a trained lab run to Akida v1: float -> PTQ -> QAT -> .fbz -> virtual AKD1000 -> simulator.

Run from MNH26LLA/ (in the container, with akida / cnn2snn / quantizeml installed):
    python -m cnn_lab.convert_lab --run B_soft75
    python -m cnn_lab.convert_lab --run A_simple --qat-epochs 5
    python -m cnn_lab.convert_lab --run B_soft75 --quick          # tiny smoke test

Same stages as reference_pipeline/train.py (2-4), reusing its tools unchanged
(landing/akida_tools.py), so the numbers compare 1:1 with the reference's results.json:
  float  the saved runs_lab/<run>/model.keras
  ptq    post-training quantization, 8-bit input weights / 4-bit weights + activations, per tensor,
         calibrated on real training crops
  qat    quantization-aware training: a few epochs at a low learning rate, best val AUC kept
  akida  cnn2snn conversion to .fbz, mapping onto a virtual AKD1000 (hw_only, both map modes)
         and the bit-accurate chip simulator on val

The QAT data defaults to the dataset the float run was trained on (from its config.json).
Everything lands in runs_lab/<run>/akida/.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["TF_USE_LEGACY_KERAS"] = "1"                            # MetaTF needs Keras 2 (tf_keras)

ROOT = Path(__file__).resolve().parent.parent                       # MNH26LLA/
sys.path.insert(0, str(ROOT / "reference_pipeline"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run name under runs_lab/")
    p.add_argument("--runs-dir", default=str(ROOT / "runs_lab"))
    p.add_argument("--data", default=None, help="dataset dir for calibration/QAT (default: the run's own)")
    p.add_argument("--augment", default=None, choices=["none", "flip_rot90"], help="default: the run's own")
    p.add_argument("--calib-samples", type=int, default=1024)
    p.add_argument("--qat-epochs", type=int, default=10)
    p.add_argument("--qat-lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--akida-eval-n", type=int, default=0, help="0 = whole val split in the simulator")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="256 train / 128 val crops, 1 QAT epoch")
    a = p.parse_args()
    a.run_dir = Path(a.runs_dir).expanduser() / a.run
    cfg = json.loads((a.run_dir / "config.json").read_text())
    a.data = a.data or cfg["data"]
    a.augment = a.augment or cfg.get("augment", "none")
    if a.quick:
        a.qat_epochs, a.calib_samples, a.akida_eval_n = 1, 64, 32
    return a


def main():
    a = parse_args()
    os.environ["LANDING_CACHE"] = str(Path(a.data).expanduser())   # must be set before landing.config is imported

    import numpy as np
    import pandas as pd
    import tensorflow as tf
    import tf_keras as keras

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    from landing import akida_tools, data
    from landing.metrics import ValScores, masked_bce, scores

    keras.utils.set_random_seed(a.seed)
    out = a.run_dir / "akida"
    out.mkdir(parents=True, exist_ok=True)
    print("GPUs:", tf.config.list_physical_devices("GPU") or "none - running on CPU")
    print(f"run: {a.run_dir} | data: {os.environ['LANDING_CACHE']} | augment: {a.augment}")

    limit = (256, 128) if a.quick else (None, None)
    train, val = data.load("train", limit[0]), data.load("val", limit[1])
    train_ds = data.make_dataset(train, a.batch_size, shuffle=True, augment=a.augment, seed=a.seed)
    results, t0 = {}, time.time()

    def score(name, logits):
        results[name] = scores(logits, val["y"], val["valid"])
        print(f"{name}: AUC {results[name]['auc']:.4f} | rec@1%FPR {results[name]['rec_at_1fpr']:.4f}")

    # 1. float ---------------------------------------------------------------------------
    model = keras.models.load_model(a.run_dir / "model.keras", compile=False)
    score("float", model.predict(val["x"], verbose=0))

    # 2. post-training quantization, calibrated on real crops ---------------------------
    idx = np.sort(np.random.default_rng(a.seed).choice(len(train["x"]), min(a.calib_samples, len(train["x"])),
                                                       replace=False))
    qmodel = akida_tools.quantize_v1(model, train["x"][idx])
    score("ptq", qmodel.predict(val["x"], verbose=0))

    # 3. quantization-aware training (same loop as train.py's fit) -----------------------
    ckpt = out / "qat.weights.h5"
    steps = a.qat_epochs * len(train_ds)
    qmodel.compile(optimizer=keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(a.qat_lr, steps)),
                   loss=masked_bce)
    hist = qmodel.fit(train_ds, epochs=a.qat_epochs, verbose=2,
                      callbacks=[ValScores(val),                    # must run before the checkpoint
                                 keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_auc", mode="max",
                                                                 save_best_only=True, save_weights_only=True)])
    qmodel.load_weights(str(ckpt))
    pd.DataFrame(hist.history).to_csv(out / "qat_history.csv")
    q_logits = qmodel.predict(val["x"], verbose=0)
    score("qat", q_logits)

    # 4. convert, check the hardware fit, run the chip simulator -------------------------
    fbz = out / "model.fbz"
    akida_tools.convert_v1(qmodel).save(str(fbz))
    try:
        results["hardware"] = akida_tools.hardware_report(fbz)      # raises if it doesn't fit the AKD1000
        print("hardware (virtual AKD1000):", results["hardware"])
    except Exception as e:                                          # keep going: the simulator still works
        results["hardware"] = {"error": str(e)}
        print("MAPPING FAILED:", e)
    n = a.akida_eval_n or len(val["x"])
    a_logits = akida_tools.akida_predict(fbz, val["x"][:n])
    results["akida"] = scores(a_logits, val["y"][:n], val["valid"][:n])
    results["akida"]["max_abs_diff_vs_qat"] = float(np.abs(a_logits - q_logits[:n]).max())
    print(f"akida: AUC {results['akida']['auc']:.4f} | rec@1%FPR {results['akida']['rec_at_1fpr']:.4f} "
          f"| max |akida - qat| {results['akida']['max_abs_diff_vs_qat']:.3f}")

    results["minutes"] = round((time.time() - t0) / 60, 1)
    results["settings"] = {k: str(v) for k, v in vars(a).items()}
    (out / "results.json").write_text(json.dumps(results, indent=2))

    print(f"\n{a.run}: {'stage':6s} {'AUC':>7s} {'rec@1%FPR':>10s}")
    for k in ("float", "ptq", "qat", "akida"):
        print(f"{'':{len(a.run) + 1}s} {k:6s} {results[k]['auc']:7.4f} {results[k]['rec_at_1fpr']:10.4f}")
    hw = results["hardware"]
    if "error" in hw:
        print("NPs: mapping failed (see above)")
    else:
        print(f"NPs (incl. HRC): {hw['Minimal']['nps_incl_hrc']} minimal / {hw['AllNps']['nps_incl_hrc']} default"
              f" | program {hw['Minimal']['program_kb']} KB | 1 sequence: {hw['Minimal']['sequences'] == 1}")
    print(f"{results['minutes']} min -> {out}")


if __name__ == "__main__":
    main()
