"""Hidden-test report: tables for docs/6b_test.md, and figures 18-20.

    python analysis/test_report.py          (after evaluate.py --all --split test and mission_metrics.py --all --split test)

Inputs: runs/test_eval.json (AUC per model), runs/robustness_eval.json (val scores), runs/mission_test.json
(mission metrics, thresholds fixed on val), runs/test_logits/<model>.npy (per-condition breakdown),
runs/hardware/2026-10-08_test_*.json (AKD1000 runs). Test labels and index: LANDING_TEST (default: the
release's "hidden test" folders).
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
HIDDEN = Path(os.environ.get("LANDING_TEST", ROOT.parent.parent / "mnh26lla" / "release_v4-20261005T104215Z-1-001"
                             / "release_v4" / "hidden test"))
TRUTH = next(HIDDEN.glob("_truth_test*/_truth_test"))
INDEX = next(HIDDEN.glob("test-*/test")) / "index.csv"
FIG = ROOT.parent / "docs" / "figures"
CANDIDATE = "big_relight_gen"

STEPS = [  # (run, label) for the big-model ladder
    ("big_noaug", "0 · none"), ("rot_big", "1 · rotation (ours)"), ("big_rotframe", "1 · rotation (frame)"),
    ("big_relight_gen", "2 · + physics relighting"), ("big_rotframe_relight", "3 · relit frames + frame rot."),
    ("big_relight_gen_albedo", "4 · step 2 + albedo"), ("big_rotframe_relight_albedo", "4 · step 3 + albedo")]

te = json.loads((RUNS / "test_eval.json").read_text())
ev = json.loads((RUNS / "robustness_eval.json").read_text())
ms = json.loads((RUNS / "mission_test.json").read_text()) if (RUNS / "mission_test.json").exists() else {}
y, valid = np.load(TRUTH / "y.npy"), np.load(TRUTH / "valid.npy")
idx = pd.read_csv(INDEX)


def family(run):
    return "v2" if run.startswith("v2_") else "reference" if run.startswith("ref_") else "v1"


def auc(run, key):
    return ev.get(run, {}).get(key, {}).get("auc", np.nan)


def cross_worst(run):
    """Worst lighting case on the simulator the model was NOT trained with (both for no lighting aug)."""
    shade, relit = auc(run, "shade_worst"), auc(run, "relit_worst")
    if "lowsun" in run:
        return relit
    if "relight" in run or run.startswith("v2_"):
        return shade
    return min(shade, relit)


# ---------------------------------------------------------------- table: every model
rows = []
for run in te:
    t = te[run]["test"]
    m = ms.get(run, {}).get("test", {})
    rows.append({"model": run, "family": family(run), "backend": te[run].get("backend", "simulator"),
                 "val": auc(run, "val"), "val_rot": auc(run, "val_rot"),
                 "cross_worst": cross_worst(run), "test": t["auc"], "test_rec1": t["rec_at_1fpr"],
                 "fpr_at_thr": m.get("fpr_at_thr", np.nan), "best_site": m.get("best_site_safe", np.nan),
                 "wrong_site": m.get("wrong_site", np.nan), "divert": m.get("divert", np.nan)})
df = pd.DataFrame(rows).sort_values("test", ascending=False).reset_index(drop=True)
print("| rank | model | family | scored on | plain val | val rotated | worst lighting (unseen sim.) | **test AUC** | "
      "test recall @ 1 % FP | test FP rate at val threshold | best site safe | wrong site | divert |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for i, r in df.iterrows():
    name = f"**`{r.model}`**" if r.model == CANDIDATE else f"`{r.model}`"
    pct = lambda v: "–" if np.isnan(v) else f"{v:.1%}"
    num = lambda v: "–" if np.isnan(v) else f"{v:.3f}"
    print(f"| {i + 1} | {name} | {r.family} | {r.backend} | {num(r.val)} | {num(r.val_rot)} | {num(r.cross_worst)} | "
          f"**{r.test:.3f}** | {r.test_rec1:.3f} | {pct(r.fpr_at_thr)} | {pct(r.best_site)} | {pct(r.wrong_site)} | {pct(r.divert)} |")

# ---------------------------------------------------------------- does val predict test?
print("\nSpearman rank correlation with test AUC (all models with val scores):\n")
ok = df.dropna(subset=["val", "val_rot", "cross_worst"])
for k, label in (("val", "plain val"), ("val_rot", "val rotated"), ("cross_worst", "worst lighting case")):
    rho, p = spearmanr(ok[k], ok["test"])
    print(f"- {label}: rho = {rho:.2f} (p = {p:.1g}, n = {len(ok)})")

# ---------------------------------------------------------------- per condition
sun_bins = [(4, 6), (6, 8), (8, 10.01)]
roll = idx.camera_roll_deg.to_numpy() % 90
roll_bins = [(0, 15, "near 0/90/180/270°"), (15, 30, "15–30° off"), (30, 45.01, "30–45° off (diagonal)")]
roll_dist = np.minimum(roll, 90 - roll)                             # distance to the nearest axis-aligned roll
KEY = [r for r, _ in STEPS if r in te] + [r for r in ("v2_res_gelu", "ref_none_seed0", "ref_rot_seed0") if r in te]


def cond_auc(run, mask):
    lg = np.load(RUNS / "test_logits" / f"{run}.npy").reshape(len(y), -1)
    m = valid.reshape(len(y), -1)[mask].astype(bool)
    return roc_auc_score(y.reshape(len(y), -1)[mask][m], lg[mask][m])


print("\ntest AUC per sun-elevation band and per camera roll (distance to the nearest axis-aligned heading):\n")
heads = [f"sun {a}–{int(b)}°" for a, b in sun_bins] + [lab for _, _, lab in roll_bins]
print("| model | " + " | ".join(heads) + " |\n|---|" + "---|" * len(heads))
cond = {}
for run in KEY:
    vals = [cond_auc(run, (idx.sun_elevation_deg >= a).to_numpy() & (idx.sun_elevation_deg < b).to_numpy()) for a, b in sun_bins]
    vals += [cond_auc(run, (roll_dist >= a) & (roll_dist < b)) for a, b, _ in roll_bins]
    cond[run] = vals
    print(f"| `{run}` | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
print("\ncrops per bin:", [int(((idx.sun_elevation_deg >= a) & (idx.sun_elevation_deg < b)).sum()) for a, b in sun_bins],
      [int(((roll_dist >= a) & (roll_dist < b)).sum()) for a, b, _ in roll_bins])

# ---------------------------------------------------------------- hardware
hw = sorted((RUNS / "hardware" / "test_chip").glob("*.json"))
if hw:
    print("\nAKD1000, hidden test (3,360 crops, end-to-end throughput as seen by the Jetson):\n")
    fps = [json.loads(f.read_text())["hardware"].get("wall_clock_fps", np.nan) for f in hw if "notebook" not in f.stem]
    print(f"{len(fps)} v1 models on the chip, throughput {np.nanmin(fps):.0f}–{np.nanmax(fps):.0f} fps")

# ---------------------------------------------------------------- figures
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COL = {"v1": "#2a78d6", "v2": "#1baf7a", "reference": "#898781"}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK,
                     "axes.labelcolor": INK2, "axes.edgecolor": "#c3c2b7", "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titleweight": "bold"})

# 18: the steps on test
steps = [(r, lab) for r, lab in STEPS if r in te]
by = df.set_index("model")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
for a, key, title in ((ax[0], "test", "AUC"), (ax[1], "test_rec1", "recall at 1 % false positives")):
    seeds = [[by.loc[s, key] for s in (r, f"{r}_s1", f"{r}_s2") if s in by.index] for r, _ in steps]
    vals = [float(np.mean(v)) for v in seeds]                       # mean over seeds where they exist
    err = [[m - min(v) for m, v in zip(vals, seeds)], [max(v) - m for m, v in zip(vals, seeds)]]
    a.bar(range(len(steps)), vals, color=["#c9c8c0"] + ["#2a78d6"] * (len(steps) - 1),
          yerr=err, error_kw={"ecolor": INK2, "capsize": 3, "lw": 1})
    for i, (v, s) in enumerate(zip(vals, seeds)):
        a.text(i, max(s), f"{v:.3f}" + (f"\n({len(s)} seeds)" if len(s) > 1 else ""), ha="center", va="bottom", fontsize=7.5)
    for fam, ls in (("reference", ":"), ("v2", "--")):
        best = df[df.family == fam][key].max()
        a.axhline(best, color=COL[fam], ls=ls, lw=1.5, label=f"best {fam} model: {best:.3f}")
    a.set_xticks(range(len(steps)), [lab for _, lab in steps], rotation=25, ha="right")
    lo = min(vals + [df[df.family == "reference"][key].min()])
    a.set_ylim(lo - (0.02 if key == "test" else 0.05), max(vals + [df[key].max()]) + (0.01 if key == "test" else 0.03))
    a.set_title(f"hidden test, {title}", loc="left")
    a.grid(True, axis="y", color=GRID)
    a.legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("Hidden test (sun 4–10°, any camera roll): the augmentation steps of the big v1 model",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.savefig(FIG / "18_test_steps.png", dpi=100)

# 19: did val predict test?
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, layout="constrained")
for a, (k, label) in zip(ax, (("val", "plain val AUC"), ("val_rot", "val rotated AUC"),
                               ("cross_worst", "worst lighting case, unseen simulator"))):
    for fam in ("reference", "v1", "v2"):
        d = ok[ok.family == fam]
        a.scatter(d[k], d["test"], s=28, color=COL[fam], label=fam, alpha=0.85, edgecolor="white", lw=0.5)
    c = ok[ok.model == CANDIDATE]
    a.scatter(c[k], c["test"], s=90, facecolor="none", edgecolor=INK, lw=1.4, label="recommended")
    rho = spearmanr(ok[k], ok["test"])[0]
    a.set_title(f"ρ = {rho:.2f}", loc="left")
    a.set_xlabel(label)
    a.grid(True, color=GRID)
ax[0].set_ylabel("hidden test AUC")
ax[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Which val measure predicted the hidden test? Every model is one point; ρ = Spearman rank correlation",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.savefig(FIG / "19_val_vs_test.png", dpi=100)

# 20: per condition
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True, layout="constrained")
palette = ["#c9c8c0", "#eb6834", "#c9a227", "#2a78d6", "#1baf7a", "#7a4fd6", "#d64f9c", "#0b6e4f", "#898781", "#52514e"]
for (run, col) in zip(KEY, palette):
    v = cond[run]
    ax[0].plot([5, 7, 9], v[:3], marker="o", color=col, lw=1.8, label=run)
    ax[1].plot([7.5, 22.5, 37.5], v[3:], marker="o", color=col, lw=1.8, label=run)
ax[0].set_xticks([5, 7, 9], ["4–6°", "6–8°", "8–10°"])
ax[0].set_xlabel("test sun elevation")
ax[1].set_xticks([7.5, 22.5, 37.5], ["0–15°", "15–30°", "30–45°"])
ax[1].set_xlabel("camera roll: distance to the nearest axis-aligned heading")
ax[0].set_ylabel("hidden test AUC")
for a in ax:
    a.grid(True, color=GRID)
ax[1].legend(frameon=False, fontsize=7.5, loc="lower left", ncol=2)
fig.suptitle("Hidden test by condition: sun elevation (left) and camera roll (right)",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.savefig(FIG / "20_test_conditions.png", dpi=100)
print("\nsaved figures 18-20 in", FIG)
