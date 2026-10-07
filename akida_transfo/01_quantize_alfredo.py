#!/usr/bin/env python3
from __future__ import annotations

import os
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from quantizeml.models import quantize, QuantizationParams

import alfredo_dataloader


os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["CNN2SNN_TARGET_AKIDA_VERSION"] = "v1"

SEED = 42

RUN_DIR = Path(
    "runs_alfredo_akida1/"
    "akd1000_4label_noaug_bs64_ws512_st256_seed42"
)

ARTIFACT_DIR = RUN_DIR / "artifacts"

FLOAT_MODEL_PATH = ARTIFACT_DIR / "best_model.keras"
MEAN_PATH = ARTIFACT_DIR / "norm_mean.npy"
STD_PATH = ARTIFACT_DIR / "norm_std.npy"

OUTPUT_DIR = RUN_DIR / "quant_ptq"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

QUANT_MODEL_PATH = OUTPUT_DIR / "alfredo_quantized_8w4a.keras"

NUM_CALIBRATION_SAMPLES = 256

NUM_CLASSES = alfredo_dataloader.NUM_CLASSES
IDX_TO_LABEL = alfredo_dataloader.IDX_TO_LABEL


def set_seed(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)

    np.random.seed(seed)
    tf.random.set_seed(seed)

    try:
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def prepare_datasets():

    print("Preparing Alfredo dataset")


    paths = alfredo_dataloader.load_npz_paths(
        alfredo_dataloader.DATA_DIR
    )

    train_paths, val_paths = (
        alfredo_dataloader.split_runs_train_val(
            paths,
            val_ratio=0.2,
        )
    )

    print(f"Train runs : {len(train_paths)}")
    print(f"Val runs   : {len(val_paths)}")

    if not MEAN_PATH.exists():
        raise FileNotFoundError(
            f"Saved normalization mean not found:\n{MEAN_PATH}"
        )

    if not STD_PATH.exists():
        raise FileNotFoundError(
            f"Saved normalization std not found:\n{STD_PATH}"
        )

    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)

    print("\nLoaded original normalization:")
    print(" mean shape:", mean.shape)
    print(" std shape :", std.shape)

    train_ds = alfredo_dataloader.build_dataset(
        train_paths,
        mean,
        std,
        shuffle=False,
    )

    val_ds = alfredo_dataloader.build_dataset(
        val_paths,
        mean,
        std,
        shuffle=False,
    )

    # Original dataset:
    #
    #     (B, 512, 14)
    #
    # CNN expects:
    #
    #     (B, 512, 14, 1)

    train_ds = train_ds.map(
        lambda x, y: (
            tf.expand_dims(x, axis=-1),
            y,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    val_ds = val_ds.map(
        lambda x, y: (
            tf.expand_dims(x, axis=-1),
            y,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds


def collect_calibration_samples(
    train_ds,
    max_samples=256,
):
    """
    Collect representative uint8 telemetry windows.

    Expected shape:

        (N, 512, 14, 1)

    QuantizeML uses these samples to determine activation
    quantization ranges.
    """
    print("Collecting calibration samples")

    samples = []

    collected = 0

    for xb, _ in train_ds:

        x_np = xb.numpy()

        if x_np.dtype != np.uint8:
            raise TypeError(
                f"Expected uint8 calibration input, "
                f"got {x_np.dtype}"
            )

        remaining = max_samples - collected

        if remaining <= 0:
            break

        take = min(
            remaining,
            x_np.shape[0],
        )

        samples.append(
            x_np[:take]
        )

        collected += take

        if collected >= max_samples:
            break

    if len(samples) == 0:
        raise RuntimeError(
            "Could not collect calibration samples."
        )

    calib_x = np.concatenate(
        samples,
        axis=0,
    )

    print("Calibration samples collected:", len(calib_x))
    print("Calibration shape:", calib_x.shape)
    print("Calibration dtype:", calib_x.dtype)
    print(
        "Calibration range:",
        calib_x.min(),
        "->",
        calib_x.max(),
    )

    expected_shape = (
        alfredo_dataloader.WINDOW_SIZE,
        len(alfredo_dataloader.EXPECTED_CHANNELS),
        1,
    )

    if calib_x.shape[1:] != expected_shape:
        raise ValueError(
            f"Unexpected calibration shape.\n"
            f"Got:      {calib_x.shape[1:]}\n"
            f"Expected: {expected_shape}"
        )

    return calib_x


def evaluate_classifier(
    model,
    dataset,
    model_name,
):

    print(f"Evaluating: {model_name}")


    y_true = []
    y_pred = []

    for xb, yb in dataset:

        logits = model(
            xb,
            training=False,
        )

        logits = np.asarray(logits)

        pred = np.argmax(
            logits,
            axis=1,
        )

        true = np.argmax(
            yb.numpy(),
            axis=1,
        )

        y_true.extend(
            true.tolist()
        )

        y_pred.extend(
            pred.tolist()
        )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    class_names = [
        IDX_TO_LABEL[i]
        for i in range(NUM_CLASSES)
    ]

    print(
        "\nAccuracy:",
        f"{accuracy:.6f}",
        f"({accuracy * 100:.2f}%)",
    )

    print("\nClassification report:")

    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print(report_text)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
    )

    print("Confusion matrix:")
    print(cm)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        digits=6,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "num_samples": int(len(y_true)),
    }


def main():

    set_seed(SEED)

    print("ALFREDO AKIDA PTQ")

    print("\nTensorFlow version:")
    print(tf.__version__)

    print("\nFloat model:")
    print(FLOAT_MODEL_PATH)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    if not FLOAT_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Float model does not exist:\n"
            f"{FLOAT_MODEL_PATH}"
        )



    train_ds, val_ds = prepare_datasets()

    print("Loading FP32 model")


    model_float = keras.models.load_model(
        FLOAT_MODEL_PATH,
        compile=False,
    )

    print("\nModel loaded.")

    print("Input shape :", model_float.input_shape)
    print("Output shape:", model_float.output_shape)

    model_float.summary()


    fp32_metrics = evaluate_classifier(
        model_float,
        val_ds,
        "FP32 baseline",
    )


    calib_x = collect_calibration_samples(
        train_ds,
        max_samples=NUM_CALIBRATION_SAMPLES,
    )


    print("Quantizing model")


    print(
        "\nQuantization configuration:\n"
        " input weight bits : 8\n"
        " weight bits       : 4\n"
        " activation bits   : 4\n"
        " activations       : per tensor\n"
    )

    qparams = QuantizationParams(
        input_weight_bits=8,
        weight_bits=4,
        activation_bits=4,
        per_tensor_activations=True,
    )

    model_quant = quantize(
        model_float,
        qparams=qparams,
        samples=calib_x,
    )

    print("\nQuantization complete.")

    print("\nQuantized model summary:")
    model_quant.summary()


    print("\nSaving quantized model...")

    model_quant.save(
        QUANT_MODEL_PATH
    )

    print(
        "Saved:",
        QUANT_MODEL_PATH,
    )

    summary_path = (
        OUTPUT_DIR /
        "quantized_model_summary.txt"
    )

    with open(summary_path, "w") as f:
        model_quant.summary(
            print_fn=lambda x: f.write(
                x + "\n"
            )
        )

    ptq_metrics = evaluate_classifier(
        model_quant,
        val_ds,
        "PTQ 8/4/4",
    )


    fp32_acc = fp32_metrics["accuracy"]
    ptq_acc = ptq_metrics["accuracy"]

    drop = fp32_acc - ptq_acc

    print("\n")
    print("PTQ RESULTS")

    print(
        f"FP32 accuracy : "
        f"{fp32_acc * 100:.2f}%"
    )

    print(
        f"PTQ accuracy  : "
        f"{ptq_acc * 100:.2f}%"
    )

    print(
        f"Accuracy drop : "
        f"{drop * 100:.2f} percentage points"
    )

    results = {
        "quantization": {
            "input_weight_bits": 8,
            "weight_bits": 4,
            "activation_bits": 4,
            "per_tensor_activations": True,
            "calibration_samples": NUM_CALIBRATION_SAMPLES,
        },

        "fp32": fp32_metrics,

        "ptq": ptq_metrics,

        "comparison": {
            "fp32_accuracy": fp32_acc,
            "ptq_accuracy": ptq_acc,
            "accuracy_drop": drop,
            "accuracy_drop_percentage_points": drop * 100.0,
        },
    }

    metrics_path = (
        OUTPUT_DIR /
        "ptq_results.json"
    )

    with open(metrics_path, "w") as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    print("\nSaved metrics:")
    print(metrics_path)

    print("\nSaved quantized model:")
    print(QUANT_MODEL_PATH)
    print("PTQ FINISHED")



if __name__ == "__main__":
    main()