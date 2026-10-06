"""Loss and scores. Positive class = landable (y = 1); invalid cells are ignored everywhere."""
import numpy as np
import tensorflow as tf
import tf_keras as keras
from sklearn.metrics import roc_auc_score, roc_curve


def masked_bce(target, logits):
    """Binary cross-entropy on logits, averaged over valid cells only.
    target[..., 0] = label, target[..., 1] = valid mask (see data.pack_target)."""
    label, valid = target[..., 0:1], target[..., 1:2]
    loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=label, logits=tf.cast(logits, tf.float32))
    return tf.reduce_sum(loss * valid) / tf.maximum(tf.reduce_sum(valid), 1.0)


def scores(logits: np.ndarray, y: np.ndarray, valid: np.ndarray) -> dict:
    """AUC: chance a random landable cell scores above a random unlandable one.
    rec@1%FPR: share of landable cells found while accepting only 1% of unlandable cells
    as landable -- the safety-relevant operating point."""
    s = np.asarray(logits, np.float32).reshape(len(y), -1)
    m = valid.reshape(len(y), -1).astype(bool)
    s, t = s[m], y.reshape(len(y), -1)[m].astype(int)
    fpr, tpr, _ = roc_curve(t, s)
    pred = s > 0                                                    # logit 0 = probability 0.5
    return {
        "auc": float(roc_auc_score(t, s)),
        "rec_at_1fpr": float(np.interp(0.01, fpr, tpr)),
        "bal_acc": float(0.5 * (pred[t == 1].mean() + (~pred[t == 0]).mean())),
        "n_cells": int(m.sum()),
    }


class ValScores(keras.callbacks.Callback):
    """Adds val_auc / val_rec_at_1fpr to the epoch logs (so checkpoints can track them)."""

    def __init__(self, val: dict, batch_size: int = 64):
        super().__init__()
        self.val, self.batch_size = val, batch_size

    def on_epoch_end(self, epoch, logs=None):
        logits = self.model.predict(self.val["x"], batch_size=self.batch_size, verbose=0)
        sc = scores(logits, self.val["y"], self.val["valid"])
        logs["val_auc"], logs["val_rec_at_1fpr"] = sc["auc"], sc["rec_at_1fpr"]
        print(f" - val_auc {sc['auc']:.4f} - val_rec@1%FPR {sc['rec_at_1fpr']:.4f}")
