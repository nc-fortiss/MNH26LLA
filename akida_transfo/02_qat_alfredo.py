from __future__ import annotations

import os
import json
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["CNN2SNN_TARGET_AKIDA_VERSION"] = "v1"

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


SEED = 42

RUN_DIR = Path(
    "runs_alfredo_akida1/"
    "akd1000_4label_noaug_bs64_ws512_st256_seed42"
)

ARTIFACT_DIR = RUN_DIR / "artifacts"

FLOAT_MODEL_PATH = ARTIFACT_DIR / "best_model.keras"
MEAN_PATH = ARTIFACT_DIR / "norm_mean.npy"
STD_PATH = ARTIFACT_DIR / "norm_std.npy"

QAT_DIR = RUN_DIR / "quant_qat"
QAT_DIR.mkdir(parents=True, exist_ok=True)

BEST_QAT_MODEL_PATH = QAT_DIR / "alfredo_qat_best.keras"
LAST_QAT_MODEL_PATH = QAT_DIR / "alfredo_qat_last.keras"
HISTORY_PATH = QAT_DIR / "qat_history.json"
RESULTS_PATH = QAT_DIR / "qat_results.json"
SUMMARY_PATH = QAT_DIR / "qat_model_summary.txt"

QAT_LR = 1e-6
QAT_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10

INPUT_WEIGHT_BITS = 8
WEIGHT_BITS = 4
ACTIVATION_BITS = 4

FP32_REFERENCE_ACCURACY = 0.9268
PTQ_REFERENCE_ACCURACY = 0.8218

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

    print("\nPreparing Alfredo dataset for QAT")

    paths = alfredo_dataloader.load_npz_paths(
        alfredo_dataloader.DATA_DIR
    )

    train_paths, val_paths = alfredo_dataloader.split_runs_train_val(
        paths,
        val_ratio=0.2,
    )

    print("Train runs:", len(train_paths))
    print("Val runs:", len(val_paths))

    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)

    train_ds = alfredo_dataloader.build_dataset(
        train_paths,
        mean,
        std,
        shuffle=True,
    )

    val_ds = alfredo_dataloader.build_dataset(
        val_paths,
        mean,
        std,
        shuffle=False,
    )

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


def compile_qat_model(model):

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=QAT_LR,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-8,
        clipnorm=1.0,
    )

    loss = tf.keras.losses.CategoricalCrossentropy(
        from_logits=True
    )

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(
                name="accuracy"
            )
        ],
    )


def evaluate_classifier(model, dataset, model_name):

    print(f"\nEvaluating: {model_name}")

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

        y_true.extend(true.tolist())
        y_pred.extend(pred.tolist())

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
        f"\nAccuracy: {accuracy:.6f} "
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


def save_history(history):

    history_dict = {}

    for key, values in history.history.items():
        history_dict[key] = [
            float(value)
            for value in values
        ]

    with open(HISTORY_PATH, "w") as f:
        json.dump(
            history_dict,
            f,
            indent=2,
        )


def main():

    set_seed(SEED)

    print("\nALFREDO AKIDA QAT")
    print("TensorFlow:", tf.__version__)

    print("\nFP32 model:")
    print(FLOAT_MODEL_PATH)

    print("\nQAT output:")
    print(QAT_DIR)

    if not FLOAT_MODEL_PATH.exists():
        raise FileNotFoundError(FLOAT_MODEL_PATH)

    if not MEAN_PATH.exists():
        raise FileNotFoundError(MEAN_PATH)

    if not STD_PATH.exists():
        raise FileNotFoundError(STD_PATH)

    train_ds, val_ds = prepare_datasets()

    print("\nLoading FP32 model...")

    model_float = keras.models.load_model(
        FLOAT_MODEL_PATH,
        compile=False,
    )

    print("FP32 model loaded.")
    print("Input:", model_float.input_shape)
    print("Output:", model_float.output_shape)

    print("\nCreating quantized model for QAT...")

    qparams = QuantizationParams(
        input_weight_bits=INPUT_WEIGHT_BITS,
        weight_bits=WEIGHT_BITS,
        activation_bits=ACTIVATION_BITS,
        per_tensor_activations=True,
    )

    model_qat = quantize(
        model_float,
        qparams=qparams,
        samples=None,
    )

    print("Quantized model created.")

    model_qat.summary()

    with open(SUMMARY_PATH, "w") as f:
        model_qat.summary(
            print_fn=lambda x: f.write(x + "\n")
        )

    compile_qat_model(model_qat)

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_QAT_MODEL_PATH),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-8,
        verbose=1,
    )

    terminate_nan = tf.keras.callbacks.TerminateOnNaN()

    print("\nStarting QAT")
    print("Learning rate:", QAT_LR)
    print("Epochs:", QAT_EPOCHS)

    history = model_qat.fit(
        train_ds,
        validation_data=val_ds,
        epochs=QAT_EPOCHS,
        callbacks=[
            checkpoint,
            early_stopping,
            reduce_lr,
            terminate_nan,
        ],
        verbose=1,
    )

    model_qat.save(
        LAST_QAT_MODEL_PATH
    )

    save_history(history)

    val_losses = history.history.get(
        "val_loss",
        [],
    )

    if val_losses:
        best_epoch = int(
            np.argmin(val_losses)
        ) + 1

        best_val_loss = float(
            np.min(val_losses)
        )
    else:
        best_epoch = None
        best_val_loss = None

    print("\nEvaluating best QAT weights...")

    qat_metrics = evaluate_classifier(
        model_qat,
        val_ds,
        "Best QAT 8/4/4",
    )

    qat_accuracy = qat_metrics["accuracy"]

    recovery_from_ptq = (
        qat_accuracy
        - PTQ_REFERENCE_ACCURACY
    )

    gap_from_fp32 = (
        FP32_REFERENCE_ACCURACY
        - qat_accuracy
    )

    print("\n==========================================")
    print("QAT RESULTS")
    print("==========================================")

    print(
        f"FP32 reference : "
        f"{FP32_REFERENCE_ACCURACY * 100:.2f}%"
    )

    print(
        f"PTQ reference  : "
        f"{PTQ_REFERENCE_ACCURACY * 100:.2f}%"
    )

    print(
        f"QAT accuracy   : "
        f"{qat_accuracy * 100:.2f}%"
    )

    print(
        f"QAT recovery   : "
        f"{recovery_from_ptq * 100:+.2f} pp"
    )

    print(
        f"Gap from FP32  : "
        f"{gap_from_fp32 * 100:.2f} pp"
    )

    print(
        f"Best epoch     : "
        f"{best_epoch}"
    )

    print(
        f"Best val loss  : "
        f"{best_val_loss}"
    )

    results = {
        "quantization": {
            "input_weight_bits": INPUT_WEIGHT_BITS,
            "weight_bits": WEIGHT_BITS,
            "activation_bits": ACTIVATION_BITS,
            "per_tensor_activations": True,
        },
        "qat_configuration": {
            "learning_rate": QAT_LR,
            "max_epochs": QAT_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        },
        "training": {
            "epochs_completed": len(
                history.history.get("loss", [])
            ),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        },
        "reference_results": {
            "fp32_accuracy": FP32_REFERENCE_ACCURACY,
            "ptq_accuracy": PTQ_REFERENCE_ACCURACY,
        },
        "qat": qat_metrics,
        "comparison": {
            "qat_accuracy": qat_accuracy,
            "recovery_from_ptq": recovery_from_ptq,
            "gap_from_fp32": gap_from_fp32,
        },
        "artifacts": {
            "float_model": str(FLOAT_MODEL_PATH),
            "best_qat_model": str(BEST_QAT_MODEL_PATH),
            "last_qat_model": str(LAST_QAT_MODEL_PATH),
        },
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    print("\nQAT finished.")
    print("Best QAT model:", BEST_QAT_MODEL_PATH)
    print("Last QAT model:", LAST_QAT_MODEL_PATH)
    print("Results:", RESULTS_PATH)


if __name__ == "__main__":
    main()