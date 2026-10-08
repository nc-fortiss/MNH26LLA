"""Tables and figure for docs/6a_validation.md from the general robustness evaluation.

    python analysis/robustness_report.py        (after: python evaluate.py ... -> runs/robustness_eval.json)

Prints markdown tables (all runs, in augmentation-step order; sweep per sun elevation; per real sun
band; the black-corner check) and writes docs/figures/16_lighting_sweep.png: AUC vs sun elevation
for the big-model steps, one panel per lighting simulator.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
SWEEP = (2, 5, 10, 20, 30, 40)                       # = landing.stress.SWEEP (TF-free copy)

RUNS = [  # step, run, training augmentation, sun range of its lighting augmentation
    ("0", "noaug", "none", "–"),
    ("1", "rot90", "90° rotations + mirror", "–"),
    ("1", "rot", "rotation (ours)", "–"),
    ("1", "rot_s1", "rotation (ours), 2nd seed", "–"),
    ("2", "rot_lowsun", "rotation + sun shading", "4–10°"),
    ("2", "rot_lowsun315", "rotation + sun shading", "3–15°"),
    ("2", "rot_relight", "rotation + physics relighting", "3–15°"),
    ("1", "rot_ctx2", "rotation, +2 context blocks (50k)", "–"),
    ("0", "big_noaug", "none", "–"),
    ("1", "rot_big", "rotation (ours)", "–"),
    ("1", "big_rotframe", "rotation cut from the frame (Ahmed's)", "–"),
    ("2", "big_lowsun", "rotation + sun shading", "3–15°"),
    ("2", "big_relight", "rotation + physics relighting", "3–15°"),
    ("2", "big_lowsun_gen", "rotation + sun shading", "**2–40°**"),
    ("2", "big_relight_gen", "rotation + physics relighting", "**2–40°**"),
    ("3", "big_rotframe_relight", "physics relighting on frames, then frame rotation", "**2–40°**"),
    ("4", "big_relight_gen_albedo", "step 2 + albedo randomization", "**2–40°**"),
    ("4", "big_rotframe_relight_albedo", "step 3 + albedo randomization", "**2–40°**"),
]
CANDIDATE = "big_relight_gen"
OWN = {"shade": {"rot_lowsun", "rot_lowsun315", "big_lowsun", "big_lowsun_gen"},
       "relit": {"rot_relight", "big_relight", "big_relight_gen", "big_rotframe_relight",
                 "big_relight_gen_albedo", "big_rotframe_relight_albedo"}}
KEY = [("big_noaug", "step 0 · no augmentation"), ("rot_big", "step 1 · rotation (ours)"),
       ("big_rotframe", "step 1 · rotation from the frame (Ahmed's)"),
       ("big_relight_gen", "step 2 · rotation + physics relighting"),
       ("big_rotframe_relight", "step 3 · relit frames + frame rotation")]

ev = json.loads((ROOT / "runs" / "robustness_eval.json").read_text())
OWN["relit"] |= {k for k in ev if k.startswith("v2_")}               # all v2 runs: --augment rot+relight


def cell(run, key, sim=None):
    s = f"{ev[run][key]['auc']:.3f}"
    return f"*{s}*" if sim and run in OWN[sim] else s


print("| step | run | training augmentation | sun range | params | NPs min / default | plain val | val rotated | shading sweep mean / worst | relit sweep mean / worst |")
print("|---|---|---|---|---|---|---|---|---|---|")
for step, run, aug, rng in RUNS:
    d = json.loads((ROOT / "runs" / run / "results.json").read_text())
    hw = d["hardware"]
    name = f"**`{run}`**" if run == CANDIDATE else f"`{run}`"
    print(f"| {step} | {name} | {aug} | {rng} | {d['params'] / 1000:.0f}k | {hw['Minimal']['nps_incl_hrc']} / {hw['AllNps']['nps_incl_hrc']} | "
          f"{cell(run, 'val')} | {cell(run, 'val_rot')} | "
          f"{cell(run, 'shade_mean', 'shade')} / {cell(run, 'shade_worst', 'shade')} | "
          f"{cell(run, 'relit_mean', 'relit')} / {cell(run, 'relit_worst', 'relit')} |")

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

print("\nseed repeats (seeds 0, 1, 2): mean ± standard deviation, worst seed in brackets:\n")
SEEDED = ["rot_big", "big_rotframe", "big_relight_gen", "big_rotframe_relight"]
METRICS = [("val", "plain val"), ("val_rot", "val rotated"), ("shade_mean", "shading mean"),
           ("shade_worst", "shading worst"), ("relit_mean", "relit mean"), ("relit_worst", "relit worst")]
print("| run | " + " | ".join(m[1] for m in METRICS) + " |")
print("|---|" + "---|" * len(METRICS))
for run in SEEDED:
    cells = []
    for key, _ in METRICS:
        v = [ev[r][key]["auc"] for r in (run, f"{run}_s1", f"{run}_s2")]
        mean = sum(v) / 3
        sd = (sum((x - mean) ** 2 for x in v) / 2) ** 0.5
        own = (key.startswith("shade") and run in OWN["shade"]) or (key.startswith("relit") and run in OWN["relit"])
        s = f"{mean:.3f} ± {sd:.3f} ({min(v):.3f})"
        cells.append(f"*{s}*" if own else s)
    print(f"| `{run}` | " + " | ".join(cells) + " |")

print("\nall model families on the same evaluation (v1 steps, Akida v2 models, organizers' reference arms):\n")
V2_RUNS = ROOT.parent / "akida_v2" / "runs"
FAMILY = [(r, "v1") for r in ("big_noaug", "rot_big", "big_rotframe", "big_relight_gen", "big_rotframe_relight",
                              "big_relight_gen_albedo", "big_rotframe_relight_albedo")]
FAMILY += [(r, "v2") for r in sorted(k for k in ev if k.startswith("v2_"))]
FAMILY += [(r, "reference") for r in sorted(k for k in ev if k.startswith("ref_"))]
print("| model | family | params | bits (w/a) | plain val | val rotated | shading mean / worst | relit mean / worst |")
print("|---|---|---|---|---|---|---|---|")
for run, fam in FAMILY:
    params, bits = "–", "4/4"
    res = (ROOT / "runs" / run / "results.json") if fam == "v1" else (V2_RUNS / run / "results.json")
    if fam != "reference" and res.exists():
        params = f"{json.loads(res.read_text())['params'] / 1000:.0f}k"
    if fam == "v2":
        c = json.loads((V2_RUNS / run / "config.json").read_text())
        bits = f"{c['weight_bits']}/{c['activation_bits']}"
    name = f"**`{run}`**" if run == CANDIDATE else f"`{run}`"
    print(f"| {name} | {fam} | {params} | {bits} | {cell(run, 'val')} | {cell(run, 'val_rot')} | "
          f"{cell(run, 'shade_mean', 'shade')} / {cell(run, 'shade_worst', 'shade')} | "
          f"{cell(run, 'relit_mean', 'relit')} / {cell(run, 'relit_worst', 'relit')} |")

mission = ROOT / "runs" / "mission_val.json"
if mission.exists():
    ms = json.loads(mission.read_text())
    print("\nmission metrics (threshold fixed on plain val for 1 % false positives, then kept):\n")
    print("| model | rec. @ 1 % FP | rec. @ 0.1 % FP | partial AUC ≤ 1 % FP | best site safe | wrong site | divert "
          "| rotated: FP rate at the threshold | rotated: best site safe | rotated: wrong site |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for run, _ in FAMILY:
        if run not in ms:
            continue
        v, r = ms[run]["val"], ms[run]["val_rot"]
        name = f"**`{run}`**" if run == CANDIDATE else f"`{run}`"
        print(f"| {name} | {v['rec_at_1fpr']:.3f} | {v['rec_at_01fpr']:.3f} | {v['pauc_1fpr']:.3f} | {v['best_site_safe']:.1%} | "
              f"{v['wrong_site']:.1%} | {v['divert']:.1%} | {r['fpr_at_thr']:.1%} | {r['best_site_safe']:.1%} | {r['wrong_site']:.1%} |")

print("\nalbedo: rotated val without and with albedo (synthetic blobs from a different generator; real Clementine patches):\n")
print("| model | val rotated | + synthetic albedo | change | + real albedo | change |")
print("|---|---|---|---|---|---|")
for run, _ in FAMILY:
    r = ev.get(run, {})
    if "albedo_blobs" not in r:
        continue
    base = r["val_rot"]["auc"]
    b = r["albedo_blobs"]["auc"]
    real = r.get("albedo_real", {}).get("auc")
    name = f"**`{run}`**" if "albedo" in run else f"`{run}`"
    tail = f"{real:.3f} | {real - base:+.3f}" if real is not None else "– | –"
    print(f"| {name} | {base:.3f} | {b:.3f} | {b - base:+.3f} | {tail} |")

print("\nblack-corner check: rotated val cut from the frame vs each crop rotated on its own:\n")
print("| run | cut from the frame (no corners) | crop rotated alone (black corners) |")
print("|---|---|---|")
for run in ("rot90", "rot", "rot_big", "big_rotframe", "big_relight_gen", "big_rotframe_relight"):
    print(f"| `{run}` | {cell(run, 'val_rot')} | {cell(run, 'val_rot_crop')} |")

# ---- figure 16
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COLORS = ["#898781", "#eb6834", "#c9a227", "#2a78d6", "#1baf7a"]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK,
                     "axes.labelcolor": INK2, "axes.edgecolor": "#c3c2b7", "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titleweight": "bold"})
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, layout="constrained")
for ax, (sim, title) in zip(axes, (("shade", "val re-lit with first-order sun shading"), ("relit", "val re-lit with physics relighting"))):
    ax.axvspan(10, 30, color=GRID, alpha=0.6, zorder=0)
    ax.text(20, 0.77, "training data\n10–30°", ha="center", color=INK2, fontsize=8)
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
axes[0].set_ylim(0.58, 0.99)
fig.suptitle("Lighting robustness of the big model, step by step (dashed = scored on the simulator it was trained with)",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
out = ROOT.parent / "docs" / "figures" / "16_lighting_sweep.png"
fig.savefig(out, dpi=100)
print("\nsaved", out)
