#!/usr/bin/env python3
from __future__ import annotations

import os
import json
import math
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras
from keras import layers, regularizers
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

import alfredo_dataloader
import cnn2snn
import akida as ak


SEED = 42
EPOCHS = 25
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
RUN_ROOT = "./runs_alfredo_akida1"

NUM_CLASSES = alfredo_dataloader.NUM_CLASSES
WINDOW_SIZE = alfredo_dataloader.WINDOW_SIZE
BATCH_SIZE = alfredo_dataloader.BATCH_SIZE
EXPECTED_CHANNELS = alfredo_dataloader.EXPECTED_CHANNELS
IDX_TO_LABEL = alfredo_dataloader.IDX_TO_LABEL

USE_AUGMENTATION = False
CLIP_NORM_VALUE = 5.0

# 4-label setup:
# 0 nominal
# 1 thermistor
# 2 mechanical
# 3 electronics
CLASS_WEIGHT = None

os.environ["MPLBACKEND"] = "Agg"

def set_global_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def make_run_dir():
    aug_tag = "aug" if USE_AUGMENTATION else "noaug"
    run_name = (
        f"akd1000_4label_{aug_tag}_"
        f"bs{BATCH_SIZE}_ws{WINDOW_SIZE}_st{alfredo_dataloader.STRIDE}_seed{SEED}"
    )
    out_dir = Path(RUN_ROOT) / run_name
    (out_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    return out_dir


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def random_time_shift(x, max_shift=12):
    shift = tf.random.uniform([], -max_shift, max_shift + 1, dtype=tf.int32)
    return tf.roll(x, shift=shift, axis=1)


def random_time_mask(x, max_mask_width=8):
    b = tf.shape(x)[0]
    t = tf.shape(x)[1]
    c = tf.shape(x)[2]

    width = tf.random.uniform([], 0, max_mask_width + 1, dtype=tf.int32)
    start = tf.random.uniform([], 0, tf.maximum(1, t - width + 1), dtype=tf.int32)

    left = tf.ones((b, start, c), dtype=x.dtype)
    mid = tf.zeros((b, width, c), dtype=x.dtype)
    right = tf.ones((b, t - start - width, c), dtype=x.dtype)
    mask = tf.concat([left, mid, right], axis=1)
    return x * mask


def telemetry_augment(x, y):
    """
    x shape: (B, T, C_total)
    first 7  = raw channels
    next 7   = diff channels
    """
    x = tf.cast(x, tf.float32)
    raw = x[:, :, :7]
    diff = x[:, :, 7:]

    raw_cont_idx = tf.constant([0, 1, 2, 4, 6], dtype=tf.int32)
    raw_disc_idx = tf.constant([3, 5], dtype=tf.int32)

    raw_cont = tf.gather(raw, raw_cont_idx, axis=-1)
    raw_disc = tf.gather(raw, raw_disc_idx, axis=-1)

    raw_cont = raw_cont + tf.random.normal(
        tf.shape(raw_cont), mean=0.0, stddev=0.01 * 255.0, dtype=x.dtype
    )
    raw_disc = raw_disc + tf.random.normal(
        tf.shape(raw_disc), mean=0.0, stddev=0.002 * 255.0, dtype=x.dtype
    )
    diff = diff + tf.random.normal(
        tf.shape(diff), mean=0.0, stddev=0.01 * 255.0, dtype=x.dtype
)


    raw_ch = {
        0: raw_cont[:, :, 0:1],
        1: raw_cont[:, :, 1:2],
        2: raw_cont[:, :, 2:3],
        3: raw_disc[:, :, 0:1],
        4: raw_cont[:, :, 3:4],
        5: raw_disc[:, :, 1:2],
        6: raw_cont[:, :, 4:5],
    }
    raw = tf.concat([raw_ch[i] for i in range(7)], axis=-1)

    x = tf.concat([raw, diff], axis=-1)
    x = random_time_shift(x, max_shift=12)
    x = random_time_mask(x, max_mask_width=8)
    x = tf.clip_by_value(x, 0.0, 255.0)
    x = tf.cast(tf.round(x), tf.uint8)

    return x, y


def adapt_dataset_for_conv2d(ds):
    return ds.map(
        lambda x, y: (tf.expand_dims(x, axis=-1), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)


def build_small_akida_friendly_model():
    inp = keras.Input(
    shape=(WINDOW_SIZE, len(EXPECTED_CHANNELS), 1),
    dtype="uint8",
    name="input",
    )

    x = layers.Rescaling(
        scale=1.0 / 255.0,
        offset=0.0,
        name="rescaling",
    )(inp)
    x = layers.Conv2D(
        24, (5, 5),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(WEIGHT_DECAY),
        name="conv1",
    )(x)

    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(max_value=6.0, name="relu1")(x)

    x = layers.Conv2D(
        32, (3, 3),
        strides=(2, 2),
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(WEIGHT_DECAY),
        name="conv2",
    )(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(max_value=6.0, name="relu2")(x)

    x = layers.Conv2D(
        48, (3, 3),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(WEIGHT_DECAY),
        name="conv3",
    )(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.ReLU(max_value=6.0, name="relu3")(x)

    x = layers.MaxPooling2D(
        pool_size=(2, 2),
        strides=(2, 2),
        padding="same",
        name="pool1",
    )(x)

    x = layers.Conv2D(
        64, (3, 3),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(WEIGHT_DECAY),
        name="conv4",
    )(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.ReLU(max_value=6.0, name="relu4")(x)

    x = layers.MaxPooling2D(
        pool_size=(2, 2),
        strides=(2, 2),
        padding="same",
        name="pool2",
    )(x)

    x = layers.Conv2D(
        80, (1, 1),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(WEIGHT_DECAY),
        name="conv5_postpool",
    )(x)
    x = layers.BatchNormalization(name="bn5")(x)
    x = layers.ReLU(max_value=6.0, name="relu5")(x)

    x = layers.Flatten(name="flatten")(x)

    x = layers.Dense(
        32,
        activation=None,
        use_bias=False,
        kernel_regularizer=regularizers.l2(WEIGHT_DECAY),
        name="fc1",
    )(x)
    x = layers.BatchNormalization(name="fc1_bn")(x)
    x = layers.ReLU(max_value=6.0, name="fc1_relu")(x)

    out = layers.Dense(
        NUM_CLASSES,
        activation=None,
        use_bias=False,
        name="logits",
    )(x)

    return keras.Model(inp, out, name="alfredo_small_akida_classifier_akd1000")


def compile_model(model):
    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    model.compile(
        optimizer=optimizer,
        loss=keras.losses.CategoricalCrossentropy(from_logits=True),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
        ],
    )
    return model


def check_akida_compatibility(model):
    print("\nakida compatibility check:")
    try:
        cnn2snn.check_model_compatibility(model, device=ak.AKD1000())
        print("Model IS compatible with AKD1000")
        return True
    except Exception as e:
        print("Model is NOT compatible with AKD1000")
        print("Reason:")
        print(e)
        return False


def plot_history(history, out_dir):
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, hist["loss"], label="train_loss")
    plt.plot(epochs, hist["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training / Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(out_dir) / "plots" / "loss_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, hist["accuracy"], label="train_accuracy")
    plt.plot(epochs, hist["val_accuracy"], label="val_accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training / Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(out_dir) / "plots" / "accuracy_curve.png", dpi=180)
    plt.close()


def evaluate_and_plot(model, ds, out_dir, split_name="val"):
    y_true = []
    y_pred = []

    for xb, yb in ds:
        logits = model.predict(xb, verbose=0)
        probs = tf.nn.softmax(logits, axis=1).numpy()

        y_true.extend(np.argmax(yb.numpy(), axis=1).tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    class_names = [IDX_TO_LABEL[i] for i in range(NUM_CLASSES)]

    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"{split_name.capitalize()} Confusion Matrix")
    plt.colorbar()

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(Path(out_dir) / "plots" / f"{split_name}_confusion_matrix.png", dpi=180)
    plt.close()

    np.save(Path(out_dir) / "artifacts" / f"{split_name}_confusion_matrix.npy", cm)

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    save_json(
        report,
        Path(out_dir) / "artifacts" / f"{split_name}_classification_report.json",
    )

    print(f"\n{split_name.upper()} classification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )


def train_model(model, train_fit_ds, val_ds, out_dir, steps_per_epoch):
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(Path(out_dir) / "artifacts" / "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=2,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=2,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=2,
        ),
        keras.callbacks.CSVLogger(str(Path(out_dir) / "artifacts" / "history.csv")),
    ]

    history = model.fit(
        train_fit_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
        class_weight=CLASS_WEIGHT,
        verbose=2,
    )
    return history


def main():
    set_global_seed(SEED)
    os.environ["CNN2SNN_TARGET_AKIDA_VERSION"] = "v1"

    out_dir = make_run_dir()
    print(f"Outputs will be saved in: {out_dir}")
    print("Num GPUs Available:", len(tf.config.list_physical_devices("GPU")))
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print("TF version: ", tf.__version__)
    print("Akida package version: ", ak.__version__)
    print("Akida target version: ", cnn2snn.get_akida_version())

    train_ds, val_ds, train_paths, val_paths, mean, std = alfredo_dataloader.get_datasets()

    if USE_AUGMENTATION:
        train_ds = train_ds.map(
            telemetry_augment,
            num_parallel_calls=tf.data.AUTOTUNE
        )

    train_ds = adapt_dataset_for_conv2d(train_ds)
    val_ds = adapt_dataset_for_conv2d(val_ds)

    train_fit_ds = train_ds.repeat()

    num_train_windows, train_fine_counts, train_coarse_counts = alfredo_dataloader.count_total_windows(
        train_paths, mean, std
    )
    num_val_windows, val_fine_counts, val_coarse_counts = alfredo_dataloader.count_total_windows(
        val_paths, mean, std
    )
    steps_per_epoch = math.ceil(num_train_windows / BATCH_SIZE)

    print(f"Train windows      : {num_train_windows}")
    print(f"Validation windows : {num_val_windows}")
    print(f"Steps per epoch    : {steps_per_epoch}")
    print(f"Class weights      : {CLASS_WEIGHT}")

    print("\nTrain windows by fine class:")
    for k in ["nominal", "offset", "scalefactor", "slope", "step", "thermistor"]:
        print(f"  {k:12s}: {train_fine_counts[k]}")

    print("\nValidation windows by fine class:")
    for k in ["nominal", "offset", "scalefactor", "slope", "step", "thermistor"]:
        print(f"  {k:12s}: {val_fine_counts[k]}")

    print("\nTrain windows by coarse class:")
    for k in ["nominal", "thermistor", "mechanical", "electronics"]:
        print(f"  {k:12s}: {train_coarse_counts[k]}")

    print("\nValidation windows by coarse class:")
    for k in ["nominal", "thermistor", "mechanical", "electronics"]:
        print(f"  {k:12s}: {val_coarse_counts[k]}")

    save_json(
        {
            "seed": SEED,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "window_size": WINDOW_SIZE,
            "stride": alfredo_dataloader.STRIDE,
            "batch_size": BATCH_SIZE,
            "num_classes": NUM_CLASSES,
            "idx_to_label": IDX_TO_LABEL,
            "expected_channels": EXPECTED_CHANNELS,
            "use_augmentation": USE_AUGMENTATION,
            "num_train_windows": num_train_windows,
            "num_val_windows": num_val_windows,
            "steps_per_epoch": steps_per_epoch,
            "train_windows_per_fine_class": dict(train_fine_counts),
            "val_windows_per_fine_class": dict(val_fine_counts),
            "train_windows_per_coarse_class": dict(train_coarse_counts),
            "val_windows_per_coarse_class": dict(val_coarse_counts),
            "class_weight": CLASS_WEIGHT,
            "fric_detect_threshold": alfredo_dataloader.FRIC_DETECT_THRESHOLD,
            "fric_fail_threshold": alfredo_dataloader.FRIC_FAIL_THRESHOLD,
            "fric_min_consecutive": alfredo_dataloader.FRIC_MIN_CONSECUTIVE,
        },
        Path(out_dir) / "artifacts" / "config.json",
    )

    np.save(Path(out_dir) / "artifacts" / "norm_mean.npy", mean)
    np.save(Path(out_dir) / "artifacts" / "norm_std.npy", std)

    model = build_small_akida_friendly_model()

    is_compatible = check_akida_compatibility(model)
    if not is_compatible:
        raise RuntimeError("Model is not AKD1000 compatible. Fix architecture before training.")

    model = compile_model(model)
    model.summary()

    history = train_model(
        model=model,
        train_fit_ds=train_fit_ds,
        val_ds=val_ds,
        out_dir=out_dir,
        steps_per_epoch=steps_per_epoch,
    )

    best_model_path = Path(out_dir) / "artifacts" / "best_model.keras"
    if best_model_path.exists():
        model = keras.models.load_model(best_model_path)
        print(f"Loaded best model from: {best_model_path}")

    plot_history(history, out_dir)
    evaluate_and_plot(model, val_ds, out_dir, split_name="val")

    final_model_path = Path(out_dir) / "artifacts" / "final_model.keras"
    model.save(final_model_path)
    print(f"Saved final model: {final_model_path}")


if __name__ == "__main__":
    main()