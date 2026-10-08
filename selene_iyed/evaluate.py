"""Scoring, the way the challenge scores: per cell on the 16x16 grid.

auc(scores, y, valid)        -- perception quality (milestone: >= 0.88 on val)
success_at_1(scores, y, valid) -- landing decision: is the single best cell of
                                  each crop really landable?
"""
import numpy as np


def auc(scores, y, valid=None):
    """Area under the ROC curve over all valid cells (rank formula, ties averaged)."""
    s = np.asarray(scores, np.float64).ravel()
    t = np.asarray(y).ravel().astype(bool)
    if valid is not None:
        m = np.asarray(valid).ravel().astype(bool)
        s, t = s[m], t[m]
    n_pos, n_neg = t.sum(), (~t).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks of tied scores
    s_sorted = s[order]
    _, start, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    for st, c in zip(start[counts > 1], counts[counts > 1]):
        ranks[order[st:st + c]] = ranks[order[st:st + c]].mean()
    return float((ranks[t].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def success_at_1(scores, y, valid=None):
    """Share of crops whose highest-scoring valid cell is truly landable."""
    s = np.asarray(scores, np.float64).reshape(len(scores), -1).copy()
    t = np.asarray(y).reshape(len(y), -1)
    if valid is not None:
        s[np.asarray(valid).reshape(len(valid), -1) == 0] = -np.inf
    best = s.argmax(1)
    return float(t[np.arange(len(t)), best].mean())


def report(name, scores, y, valid):
    a, s1 = auc(scores, y, valid), success_at_1(scores, y, valid)
    print(f"{name:12s} AUC {a:.4f}   success@1 {s1:.4f}   base rate {np.asarray(y)[np.asarray(valid) == 1].mean():.3f}")
    return a, s1


if __name__ == "__main__":
    # self-test against the brute-force definition of AUC
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = np.round(y * 0.5 + rng.random(400), 1)  # rounded -> many ties
    pos, neg = s[y == 1], s[y == 0]
    brute = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    assert abs(auc(s, y) - brute) < 1e-12, (auc(s, y), brute)
    assert auc(y, y) == 1.0 and auc(-y, y) == 0.0
    yy = np.zeros((2, 4, 4), np.uint8)
    yy[0, 1, 1] = 1
    sc = np.zeros((2, 4, 4))
    sc[0, 1, 1] = 5
    sc[1, 2, 2] = 5
    assert success_at_1(sc, yy) == 0.5
    print("evaluate self-test OK")
