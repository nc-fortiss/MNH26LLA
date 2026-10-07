"""Tables and figure for docs/6_results.md from the general robustness evaluation.

    python analysis/robustness_report.py        (after: python evaluate.py --out runs/robustness_eval.json ...)

Prints markdown tables (all runs; sweep per sun elevation) and writes
docs/figures/16_lighting_sweep.png: AUC vs. sun elevation for the key models, one panel per simulator.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SWEEP = (2, 5, 10, 20, 30, 40)                       # = landing.stress.SWEEP (TF-free copy)

RUNS = [  # run, training augmentation, sun range used by its lighting augmentation
    ("baseline", "90° rotations + mirror", "–"),
    ("rot", "rotation", "–"),
    ("rot_s1", "rotation (2nd seed)", "–"),
    ("rot_lowsun", "rotation + sun shading", "4–10°"),
    ("rot_lowsun315", "rotation + sun shading", "3–15°"),
    ("rot_relight", "rotation + physics relighting", "3–15°"),
    ("rot_ctx2", "rotation, +2 context blocks", "–"),
    ("rot_big", "rotation, big model", "–"),
    ("big_lowsun", "big + sun shading", "3–15°"),
    ("big_relight", "big + physics relighting", "3–15°"),
    ("big_lowsun_gen", "big + sun shading", "**2–40°**"),
    ("big_relight_gen", "big + physics relighting", "**2–40°**"),
]
OWN = {"shade": {"rot_lowsun", "rot_lowsun315", "big_lowsun", "big_lowsun_gen"},
       "relit": {"rot_relight", "big_relight", "big_relight_gen"}}

ev = json.loads((ROOT / "runs" / "robustness_eval.json").read_text())


def cell(run, key, sim=None):
    v = ev[run][key]["auc"]
    s = f"{v:.3f}"
    return f"*{s}*" if sim and run in OWN[sim] else s


print("| run | training augmentation | sun range | params | NPs min / default | plain val | val rotated | shading sweep mean / worst | relit sweep mean / worst |")
print("|---|---|---|---|---|---|---|---|---|")
for run, aug, rng in RUNS:
    d = json.loads((ROOT / "runs" / run / "results.json").read_text())
    hw = d["hardware"]
    name = f"**`{run}`**" if run == "big_relight_gen" else f"`{run}`"
    print(f"| {name} | {aug} | {rng} | {d['params'] / 1000:.0f}k | {hw['Minimal']['nps_incl_hrc']} / {hw['AllNps']['nps_incl_hrc']} | "
          f"{cell(run, 'val')} | {cell(run, 'val_rot')} | "
          f"{cell(run, 'shade_mean', 'shade')} / {cell(run, 'shade_worst', 'shade')} | "
          f"{cell(run, 'relit_mean', 'relit')} / {cell(run, 'relit_worst', 'relit')} |")

KEY = [("rot", "rotation only (14k)"), ("rot_big", "big, rotation only"),
       ("big_lowsun_gen", "big + sun shading 2–40°"), ("big_relight_gen", "big + physics relighting 2–40°")]
for sim, label in (("shade", "shading"), ("relit", "relit")):
    print(f"\n{label} sweep, AUC per sun elevation:\n")
    print("| run | " + " | ".join(f"{e}°" for e in SWEEP) + " |")
    print("|---|" + "---|" * len(SWEEP))
    for run, _ in KEY:
        print(f"| `{run}` | " + " | ".join(cell(run, f"{sim}_e{e}", sim) for e in SWEEP) + " |")

print("\nval rotated, AUC per real sun-elevation band of val:\n")
bands = [k for k in ev["rot"] if k.startswith("val_rot_sun_")]
print("| run | " + " | ".join(b.replace("val_rot_sun_", "").replace("_", "–") + "°" for b in bands) + " |")
print("|---|" + "---|" * len(bands))
for run, _ in KEY:
    print(f"| `{run}` | " + " | ".join(f"{ev[run][b]['auc']:.3f}" for b in bands) + " |")

# ---- figure 14
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COLORS = ["#898781", "#eb6834", "#1baf7a", "#2a78d6"]           # grey baseline, then categorical slots
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK,
                     "axes.labelcolor": INK2, "axes.edgecolor": "#c3c2b7", "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titleweight": "bold"})
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, layout="constrained")
for ax, (sim, title) in zip(axes, (("shade", "val re-lit with first-order sun shading"), ("relit", "val re-lit with physics relighting"))):
    ax.axvspan(10, 30, color=GRID, alpha=0.6, zorder=0)
    ax.text(20, 0.858, "training data\n10–30°", ha="center", color=INK2, fontsize=8)
    for (run, label), col in zip(KEY, COLORS):
        ys = [ev[run][f"{sim}_e{e}"]["auc"] for e in SWEEP]
        own = run in OWN[sim]
        ax.plot(SWEEP, ys, color=col, lw=2.2, ls="--" if own else "-", marker="o", ms=6,
                label=label + (" (own simulator)" if own else ""))
    ax.set_title(title, loc="left")
    ax.set_xlabel("sun elevation (°), all crops also rotated")
    ax.set_xticks(SWEEP)
    ax.grid(True, axis="y", color=GRID)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
axes[0].set_ylabel("AUC (Akida simulator = chip)")
axes[0].set_ylim(0.74, 0.94)
fig.suptitle("Lighting robustness: AUC across sun elevations (dashed = scored on the simulator the model was trained with)",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
out = ROOT / "docs" / "figures" / "16_lighting_sweep.png"
fig.savefig(out, dpi=100)
print("\nsaved", out)
