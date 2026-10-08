"""Two result figures for the pitch, in a light (docs) and a dark (slides) version.

    python analysis/slide_figures.py

21_test_ranking: hidden-test AUC of every model, one dot each, grouped by model family.
22_test_low_sun: test AUC at the lowest and highest test sun: best reference model vs ours.
Light versions in docs/figures/, dark versions (transparent background) in docs/figures/slides/.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
HIDDEN = ROOT.parent.parent / "mnh26lla" / "release_v4-20261005T104215Z-1-001" / "release_v4" / "hidden test"
TRUTH, INDEX = next(HIDDEN.glob("_truth_test*/_truth_test")), next(HIDDEN.glob("test-*/test")) / "index.csv"
FIG = ROOT.parent / "docs" / "figures"
te = json.loads((ROOT / "runs" / "test_eval.json").read_text())
auc = {k: v["test"]["auc"] for k, v in te.items()}

SMALL = ["noaug", "rot", "rot_s1", "rot90", "rot_lowsun", "rot_lowsun315", "rot_relight", "rot_ctx2"]
ROT = ["rot_big", "rot_big_s1", "rot_big_s2", "big_rotframe", "big_rotframe_s1", "big_rotframe_s2"]
LIGHT = [k for k in auc if k.startswith("big_") and ("relight" in k or "lowsun" in k)]
GROUPS = [  # bottom to top
    ("Organizers' reference models", [k for k in auc if k.startswith("ref_")], "ref"),
    ("Ours · small (14k–50k parameters)", SMALL, "small"),
    ("Ours · 188k · no augmentation", ["big_noaug"], "none"),
    ("Ours · 188k · rotation", ROT, "rot"),
    ("Ours · 188k · rotation + lighting", LIGHT, "light"),
    ("Ours · Akida v2 (simulation)", [k for k in auc if k.startswith("v2_")], "v2"),
]
BEST3 = ["big_rotframe_relight", "big_rotframe_relight_s1", "big_rotframe_relight_s2"]
best_ref = max(auc[k] for k in GROUPS[0][1])

y, valid = np.load(TRUTH / "y.npy"), np.load(TRUTH / "valid.npy")
sun = pd.read_csv(INDEX).sun_elevation_deg.to_numpy()


def band_auc(run, m):
    lg = np.load(ROOT / "runs" / "test_logits" / f"{run}.npy").reshape(len(y), -1)
    v = valid.reshape(len(y), -1)[m].astype(bool)
    return roc_auc_score(y.reshape(len(y), -1)[m][v], lg[m][v])


low, high = sun < 6, sun >= 8
refs = GROUPS[0][1]
ref_low = max(refs, key=lambda r: band_auc(r, low))
bars = {  # (label, auc 4-6, auc 8-10)
    "best reference": (band_auc(ref_low, low), band_auc(ref_low, high)),
    "ours, no augmentation": (band_auc("big_noaug", low), band_auc("big_noaug", high)),
    "ours, best recipe": (np.mean([band_auc(r, low) for r in BEST3]), np.mean([band_auc(r, high) for r in BEST3])),
}

THEMES = {
    "light": dict(bg="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9", transparent=False),
    "dark": dict(bg="#08111f", ink="#f2f4f7", ink2="#c3cad6", muted="#8a94a6", grid="#1f2a3c", transparent=True),
}
COL = {"ref": "#898781", "small": "#7fb3e6", "none": "#c9c8c0", "rot": "#c9a227", "light": "#2a78d6", "v2": "#1baf7a"}
ACCENT = "#eb6834"


def style(t):
    plt.rcParams.update({"figure.facecolor": t["bg"], "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"],
                         "text.color": t["ink"], "axes.labelcolor": t["ink2"], "axes.edgecolor": t["muted"],
                         "xtick.color": t["ink2"], "ytick.color": t["ink2"], "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 12})


for name, t in THEMES.items():
    style(t)
    out = FIG if name == "light" else FIG / "slides"
    out.mkdir(exist_ok=True)
    suffix = "" if name == "light" else "_dark"

    # 21 · every model on the hidden test
    fig, ax = plt.subplots(figsize=(11, 5.2), layout="constrained")
    rng = np.random.default_rng(0)
    ypos = {}                                                       # where each model's dot sits (jittered)
    for i, (label, runs, key) in enumerate(GROUPS):
        xs = np.array([auc[r] for r in runs])
        ys = i + rng.uniform(-0.18, 0.18, len(xs))
        ypos.update(zip(runs, ys))
        ax.scatter(xs, ys, s=70, color=COL[key], alpha=0.9, edgecolor=t["bg"], lw=0.8, zorder=3)
    ax.axvline(best_ref, color=t["muted"], ls="--", lw=1.3, zorder=1)
    ax.text(best_ref - 0.0015, len(GROUPS) - 0.45, f"best reference\n{best_ref:.3f}", ha="right", va="top",
            color=t["ink2"], fontsize=11)
    b = np.mean([auc[r] for r in BEST3])
    for r in BEST3:                                                 # the three seeds of the best recipe
        ax.scatter([auc[r]], [ypos[r]], s=170, facecolor="none", edgecolor=ACCENT, lw=2.2, zorder=4)
    ax.annotate(f"best recipe: {b:.3f}\n(relit frames + frame rotation,\nmean of 3 seeds)", xy=(b - 0.0015, 3.9),
                xytext=(0.858, 3.3), color=ACCENT, fontsize=11, fontweight="bold", ha="left", va="center",
                arrowprops={"arrowstyle": "->", "color": ACCENT, "lw": 1.6})
    ax.set_yticks(range(len(GROUPS)), [g[0] for g in GROUPS])
    ax.set_ylim(-0.6, len(GROUPS) + 0.15)
    ax.set_xlabel("hidden test AUC (sun 4–10°, any camera roll)")
    ax.grid(True, axis="x", color=t["grid"])
    ax.tick_params(axis="y", length=0)
    fig.savefig(out / f"21_test_ranking{suffix}.png", dpi=200, transparent=t["transparent"])
    plt.close(fig)

    # 22 · lowest vs highest test sun
    fig, ax = plt.subplots(figsize=(6.2, 4.6), layout="constrained")
    colors = [COL["ref"], COL["none"], ACCENT]
    w = 0.26
    for j, (label, (lo, hi)) in enumerate(bars.items()):
        for k, val in enumerate((lo, hi)):
            ax.bar(k + (j - 1) * w, val, w * 0.92, color=colors[j], label=label if k == 0 else None, zorder=3)
            ax.text(k + (j - 1) * w, val + 0.002, f"{val:.3f}", ha="center", va="bottom", fontsize=10, color=t["ink"])
    ax.set_xticks([0, 1], ["lowest sun\n4–6°", "highest test sun\n8–10°"])
    ax.set_ylim(0.80, 0.935)
    ax.set_ylabel("hidden test AUC")
    ax.grid(True, axis="y", color=t["grid"], zorder=0)
    ax.legend(frameon=False, fontsize=10, loc="upper left", ncol=1)
    fig.savefig(out / f"22_test_low_sun{suffix}.png", dpi=200, transparent=t["transparent"])
    plt.close(fig)

print("best reference overall", round(best_ref, 3), "| at 4-6:", ref_low, {k: tuple(round(x, 3) for x in v) for k, v in bars.items()})
print("saved figures 21, 22 in", FIG, "and", FIG / "slides")
