"""Mission-oriented metrics, beyond AUC (numpy + scikit-learn only, no TensorFlow).

Positive class = landable. The dangerous error is a FALSE POSITIVE: a hazardous cell called safe.

Cell level
  rec_at_1fpr / rec_at_01fpr  share of landable cells found while only 1 % / 0.1 % of hazardous
                              cells are called landable (the safe end of the ROC curve)
  pauc_1fpr                   partial AUC over false-positive rates <= 1 % (McClish-standardized:
                              0.5 = chance, 1 = perfect), one number for the whole safe end
  fpr_at_thr, rec_at_thr      false-positive rate and recall at a FIXED threshold `thr`, chosen on
                              val for 1 % false positives and then kept, as a mission fixes it
                              before flight. On other data, fpr_at_thr shows whether 1 % holds.
Site level (per crop: what a lander picking ONE site would experience)
  best_site_safe              the cell with the highest score is truly landable (crops with at
                              least one valid cell)
  site_offered                the best cell passes `thr`, i.e. the model offers a landing site
  wrong_site                  of the offered sites, the share that is hazardous (would land on a hazard)
  divert                      crops that contain landable ground, but no cell passes `thr`
                              (the lander diverts unnecessarily)
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def _flat(logits, y, valid):
    s = np.asarray(logits, np.float32).reshape(len(y), -1)
    return s, y.reshape(len(y), -1).astype(int), valid.reshape(len(y), -1).astype(bool)


def threshold_at_fpr(logits, y, valid, fpr: float = 0.01) -> float:
    """Score above which only `fpr` of the hazardous valid cells lie."""
    s, t, m = _flat(logits, y, valid)
    return float(np.quantile(s[m & (t == 0)], 1 - fpr))


def mission_metrics(logits, y, valid, thr: float) -> dict:
    s, t, m = _flat(logits, y, valid)
    sv, tv = s[m], t[m]
    fpr, tpr, _ = roc_curve(tv, sv)
    cells = {
        "auc": float(roc_auc_score(tv, sv)),
        "rec_at_1fpr": float(np.interp(0.01, fpr, tpr)),
        "rec_at_01fpr": float(np.interp(0.001, fpr, tpr)),
        "pauc_1fpr": float(roc_auc_score(tv, sv, max_fpr=0.01)),
        "fpr_at_thr": float((sv[tv == 0] >= thr).mean()),
        "rec_at_thr": float((sv[tv == 1] >= thr).mean()),
    }
    masked = np.where(m, s, -np.inf)                                # invalid cells can't be chosen
    has_valid, has_safe = m.any(1), (m & (t == 1)).any(1)
    top = masked.argmax(1)
    top_safe = t[np.arange(len(t)), top] == 1
    offered = masked.max(1) >= thr
    sites = {
        "best_site_safe": float(top_safe[has_valid].mean()),
        "site_offered": float(offered[has_valid].mean()),
        "wrong_site": float((~top_safe[offered & has_valid]).mean()) if (offered & has_valid).any() else float("nan"),
        "divert": float((~offered[has_safe]).mean()),
        "n_crops": int(has_valid.sum()),
    }
    return {**cells, **sites, "thr": thr}
