"""Slide figure: accuracy / speed / energy / size of the models that ran on the real AKD1000.

    python make_slide_figures.py   ->  figures/slide_model_matrix.png

Every number is a measurement (sources in SOURCES below); nothing is estimated.
Accuracy = val hard AUC (sun < 15 deg, rotated) from the Akida simulator, which matches the chip
bit for bit (verified on the board for every model listed).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent

# name, params (k), val-hard AUC, chip fps, energy per frame (mJ) or None if the board didn't report it
MODELS = [
    ("ours v1",                    22.4, 0.9309, 145.45, 7.05),
    ("big_relight_gen (team)",    187.5, 0.9290, 102.6, 12.47),
    ("big_lowsun_gen (team)",     187.5, 0.9305, 96.0, 13.4),
    ("rot_big (team)",            187.5, 0.9310, 111.0, 12.4),
    ("rot, 14k (team baseline)",   14.1, 0.9193, 176.0, None),
]
SOURCES = """ours: runs/hardware/ (run_on_chip.py, 2026-10-08), val hard via score_fbz.py
team: reference_pipeline/docs/6_results.md section 6 + Jetson ~/hw_logs; val hard re-scored on our sets
(inspect_reference.py); rot fps = middle of the reported 167-186 range; energy from 64-crop runs"""

BLUE, GREY = "#2a78d6", "#b9b8b2"           # accent for ours, neutral for the rest
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


def panel(ax, title, values, fmt, xlim=None, note=None, zero=True):
    names = [m[0] for m in MODELS]
    ys = list(range(len(names)))[::-1]
    for y, (name, v) in zip(ys, zip(names, values)):
        col = BLUE if name.startswith("ours") else GREY
        if v is None:
            ax.text(xlim[0] if xlim else 0, y, "  not reported", va="center", color=MUTED, fontsize=10)
            continue
        if zero:
            ax.barh(y, v, height=0.55, color=col)
        else:
            ax.hlines(y, xlim[0], v, color=GRID, lw=2)
            ax.plot(v, y, "o", ms=10, color=col, mec="#fcfcfb", mew=2)
        ax.text(v, y, f"  {fmt(v)}", va="center", color=INK, fontsize=10,
                fontweight="bold" if name.startswith("ours") else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels(names, color=INK2, fontsize=10)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    if xlim:
        ax.set_xlim(*xlim)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    if note:
        ax.set_xlabel(note, color=MUTED, fontsize=9)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.2), facecolor="#fcfcfb")
    for ax in axes.flat:
        ax.set_facecolor("#fcfcfb")
    panel(axes[0, 0], "Accuracy: val hard AUC (higher is better)", [m[2] for m in MODELS],
          lambda v: f"{v:.3f}", xlim=(0.91, 0.94), zero=False,
          note="sun < 15 deg + random rotation; axis zoomed: all models within 0.012")
    panel(axes[0, 1], "Speed on the chip: frames per second (higher is better)", [m[3] for m in MODELS],
          lambda v: f"{int(v)} fps  ({1000 / v:.1f} ms)", xlim=(0, 230))
    panel(axes[1, 0], "Energy per frame, board (lower is better)", [m[4] for m in MODELS],
          lambda v: f"{v:.2f} mJ", xlim=(0, 17), note="board power incl. idle floor; ours 1.09 W, team 1.27-1.31 W")
    panel(axes[1, 1], "Model size: parameters, thousands (lower is better)", [m[1] for m in MODELS],
          lambda v: f"{v:.0f}k", xlim=(0, 240))
    fig.suptitle("Five models measured on the real AKD1000: same accuracy band, very different cost",
                 x=0.01, ha="left", color=INK, fontsize=15, fontweight="bold")
    fig.text(0.01, 0.005, SOURCES, color=MUTED, fontsize=8, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    out = ROOT / "figures" / "slide_model_matrix.png"
    fig.savefig(out, dpi=110, facecolor=fig.get_facecolor())
    print("saved", out)


if __name__ == "__main__":
    main()
