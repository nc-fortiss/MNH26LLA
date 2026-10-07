from __future__ import annotations

import os
import json
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["CNN2SNN_TARGET_AKIDA_VERSION"] = "v1"

import numpy as np
import tensorflow as tf
import keras
import cnn2snn
import akida

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

import alfredo_dataloader


SEED = 42

RUN_DIR = Path(
    "runs_alfredo_akida1/"
    "akd1000_4label_noaug_bs64_ws512_st256_seed42"
)

ARTIFACT_DIR = RUN_DIR / "artifacts"
QAT_DIR = RUN_DIR / "quant_qat"
AKIDA_DIR = RUN_DIR / "akida"
AKIDA_DIR.mkdir(parents=True, exist_ok=True)

MEAN_PATH = ARTIFACT_DIR / "norm_mean.npy"
STD_PATH = ARTIFACT_DIR / "norm_std.npy"

BEST_QAT_MODEL_PATH = QAT_DIR / "alfredo_qat_best.keras"
LAST_QAT_MODEL_PATH = QAT_DIR / "alfredo_qat_last.keras"

AKIDA_MODEL_PATH = AKIDA_DIR / "alfredo_akida.fbz"
RESULTS_PATH = AKIDA_DIR / "conversion_results.json"
SUMMARY_PATH = AKIDA_DIR / "akida_model_summary.txt"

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


def prepare_validation_dataset():
    paths = alfredo_dataloader.load_npz_paths(
        alfredo_dataloader.DATA_DIR
    )

    _, val_paths = alfredo_dataloader.split_runs_train_val(
        paths,
        val_ratio=0.2,
    )

    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)

    val_ds = alfredo_dataloader.build_dataset(
        val_paths,
        mean,
        std,
        shuffle=False,
    )

    val_ds = val_ds.map(
        lambda x, y: (
            tf.expand_dims(x, axis=-1),
            y,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    return val_ds


def calculate_metrics(y_true, y_pred, name):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    accuracy = accuracy_score(y_true, y_pred)

    class_names = [
        IDX_TO_LABEL[i]
        for i in range(NUM_CLASSES)
    ]

    print("\n==========================================")
    print(name)
    print("==========================================")
    print(
        f"Accuracy: {accuracy:.6f} "
        f"({accuracy * 100:.2f}%)"
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print("\nClassification report:")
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


def evaluate_keras(model, dataset):
    y_true = []
    y_pred = []

    for xb, yb in dataset:
        logits = model(
            xb,
            training=False,
        )

        pred = np.argmax(
            np.asarray(logits),
            axis=1,
        )

        true = np.argmax(
            yb.numpy(),
            axis=1,
        )

        y_true.extend(true.tolist())
        y_pred.extend(pred.tolist())

    return calculate_metrics(
        y_true,
        y_pred,
        "QAT Keras",
    )


def evaluate_akida(model, dataset):
    y_true = []
    y_pred = []

    for batch_idx, (xb, yb) in enumerate(dataset):
        x_np = xb.numpy()

        output = model.predict(x_np)
        output = np.asarray(output)

        if output.ndim == 1:
            pred = output.astype(np.int64)
        else:
            pred = np.argmax(
                output,
                axis=-1,
            )

        pred = np.asarray(pred).reshape(-1)

        true = np.argmax(
            yb.numpy(),
            axis=1,
        )

        y_true.extend(true.tolist())
        y_pred.extend(pred.tolist())

        if (batch_idx + 1) % 10 == 0:
            print(
                f"Processed {len(y_true)} samples"
            )

    return calculate_metrics(
        y_true,
        y_pred,
        "Akida software",
    )


def main():
    set_seed(SEED)

    print("\nALFREDO CNN2SNN CONVERSION")
    print("TensorFlow:", tf.__version__)
    print("Akida:", akida.__version__)

    if not BEST_QAT_MODEL_PATH.exists():
        raise FileNotFoundError(BEST_QAT_MODEL_PATH)

    if not MEAN_PATH.exists():
        raise FileNotFoundError(MEAN_PATH)

    if not STD_PATH.exists():
        raise FileNotFoundError(STD_PATH)

    print("\nPreparing validation dataset...")

    val_ds = prepare_validation_dataset()

    print("\nLoading QAT model:")
    print(BEST_QAT_MODEL_PATH)

    try:
        qat_model = keras.models.load_model(
            BEST_QAT_MODEL_PATH,
            compile=False,
        )
    except Exception as e:
        print(e)
        print("\nTrying last QAT model:")
        print(LAST_QAT_MODEL_PATH)

        qat_model = keras.models.load_model(
            LAST_QAT_MODEL_PATH,
            compile=False,
        )

    print("\nQAT model loaded.")

    qat_metrics = evaluate_keras(
        qat_model,
        val_ds,
    )

    print("\nConverting to Akida...")

    akida_model = cnn2snn.convert(
        qat_model
    )

    print("Conversion successful.")

    summary = str(akida_model.summary())

    print(summary)

    with open(SUMMARY_PATH, "w") as f:
        f.write(summary)

    akida_model.save(
        str(AKIDA_MODEL_PATH)
    )

    print("\nSaved:")
    print(AKIDA_MODEL_PATH)

    print("\nRunning Akida software inference...")

    akida_metrics = evaluate_akida(
        akida_model,
        val_ds,
    )

    qat_accuracy = qat_metrics["accuracy"]
    akida_accuracy = akida_metrics["accuracy"]

    conversion_drop = (
        qat_accuracy - akida_accuracy
    )

    print("\n==========================================")
    print("RESULTS")
    print("==========================================")

    print(
        f"QAT Keras      : "
        f"{qat_accuracy * 100:.2f}%"
    )

    print(
        f"Akida software : "
        f"{akida_accuracy * 100:.2f}%"
    )

    print(
        f"Conversion drop: "
        f"{conversion_drop * 100:+.2f} pp"
    )

    results = {
        "qat": qat_metrics,
        "akida": akida_metrics,
        "comparison": {
            "qat_accuracy": qat_accuracy,
            "akida_accuracy": akida_accuracy,
            "conversion_drop": conversion_drop,
        },
        "artifacts": {
            "qat_model": str(BEST_QAT_MODEL_PATH),
            "akida_model": str(AKIDA_MODEL_PATH),
            "akida_summary": str(SUMMARY_PATH),
        },
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    print("\nDone.")
    print("Akida model:", AKIDA_MODEL_PATH)
    print("Results:", RESULTS_PATH)


if __name__ == "__main__":
    main()