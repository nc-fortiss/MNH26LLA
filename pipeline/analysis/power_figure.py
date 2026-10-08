"""Power draw against frame rate, for every hardware option we measured (pitch figure 23).

    python analysis/power_figure.py        -> docs/figures/23_power_vs_rate.png (+ slides/ dark version)

Average power at f frames per second = idle power + energy per frame x f, up to the measured
maximum frame rate (where each line ends). All values measured on 2026-10-08 (docs/6c_hardware_power.md):
AKD1000 board (idle 0.92 W) with the 188k network in the default (fast) and minimal (compact) map
mode and with the 14k network; Jetson AGX Orin GPU module (idle 7.1 W) with the same 188k network
in TensorRT. Energies are above idle (board / module level).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).resolve().parents[2] / "docs" / "figures"
OPTIONS = [  # label, idle W, energy per frame J (above idle), max fps, colour, line style
    ("AKD1000 · 188k network, fast mapping", 0.92, 3.73e-3, 113, "#eb6834", "-"),
    ("AKD1000 · 188k network, compact mapping", 0.92, 4.59e-3, 32, "#eb6834", "--"),
    ("AKD1000 · 14k network", 0.92, 1.28e-3, 205, "#c9a227", "-"),
    ("Jetson Orin GPU · FP16, one frame at a time", 7.10, 2.28e-3, 7941, "#2a78d6", "-"),
    ("Jetson Orin GPU · INT8, batches of 64", 7.10, 1.27e-3, 32287, "#2a78d6", "--"),
]
THEMES = {
    "light": dict(bg="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9", band="#eeede6", transparent=False),
    "dark": dict(bg="#08111f", ink="#f2f4f7", ink2="#c3cad6", muted="#8a94a6", grid="#1f2a3c", band="#13213a", transparent=True),
}

for name, t in THEMES.items():
    plt.rcParams.update({"figure.facecolor": t["bg"], "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"],
                         "text.color": t["ink"], "axes.labelcolor": t["ink2"], "axes.edgecolor": t["muted"],
                         "xtick.color": t["ink2"], "ytick.color": t["ink2"], "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 12})
    fig, ax = plt.subplots(figsize=(11, 5.4), layout="constrained")
    ax.axvspan(1, 10, color=t["band"], zorder=0)
    ax.text(3.2, 55, "a descent or orbit camera:\n1–10 frames per second", ha="center", va="top", color=t["ink2"], fontsize=11)
    for label, idle, e, fmax, col, ls in OPTIONS:
        f = np.logspace(0, np.log10(fmax), 200)
        ax.plot(f, idle + e * f, color=col, ls=ls, lw=2.6, label=label, zorder=3)
        ax.scatter([fmax], [idle + e * fmax], color=col, s=45, zorder=4)
    ax.annotate("≈ 1 W", xy=(10, 0.96), xytext=(25, 0.62), color="#eb6834", fontsize=15, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "#eb6834", "lw": 1.5})
    ax.annotate("≈ 7 W", xy=(10, 7.12), xytext=(25, 3.6), color="#2a78d6", fontsize=15, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "#2a78d6", "lw": 1.5})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 50000)
    ax.set_ylim(0.5, 60)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    ax.set_xlabel("frames per second (dot = the highest rate measured)")
    ax.set_ylabel("power draw of board / module (W)")
    ax.grid(True, which="major", color=t["grid"])
    ax.legend(frameon=False, fontsize=10.5, loc="lower right")
    out = FIG if name == "light" else FIG / "slides"
    fig.savefig(out / f"23_power_vs_rate{'' if name == 'light' else '_dark'}.png", dpi=200, transparent=t["transparent"])
    plt.close(fig)
print("saved figure 23 in", FIG, "and", FIG / "slides")
