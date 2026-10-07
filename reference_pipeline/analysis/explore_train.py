"""Visual tour of the Selene v4 training split.

Run:  python analysis/explore_train.py
Writes PNGs to docs/figures/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "mnh26lla" / "release_v4-20261005T104215Z-1-001" / "release_v4" / "train"
OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"
OUT.mkdir(exist_ok=True)

# ---- palette (reference dataviz palette, light mode) ----
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ_BLUE = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#0d366b"])
# diverging around the 500 m clearance threshold: red = too close to a hazard, blue = room to spare
DIV = LinearSegmentedColormap.from_list("div", ["#a32f2e", "#e34948", "#f0efec", "#3987e5", "#104281"])
LABEL_CMAP = ListedColormap([ORANGE, BLUE])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": "#c3c2b7",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
})

CELL = 16  # px per label cell
CLEAR_T = 500.0  # m


def load():
    X = np.load(DATA / "X.npy", mmap_mode="r")
    y = np.load(DATA / "y.npy")
    clear = np.load(DATA / "clear.npy")
    slope = np.load(DATA / "slope.npy")
    valid = np.load(DATA / "valid.npy")
    idx = pd.read_csv(DATA / "index.csv")
    return X, y, clear, slope, valid, idx


def norm(img):
    """Baseline normalisation from the README: divide by own 99th pct, clip to [0,1]."""
    img = np.asarray(img, np.float32)
    return np.clip(img / max(np.percentile(img, 99), 1e-6), 0, 1)


def frame(X, f):
    """Reassemble the 512x512 frame from its four crops (0=TL, 1=TR, 2=BL, 3=BR)."""
    q = [np.asarray(X[4 * f + i], np.float32) for i in range(4)]
    return np.block([[q[0], q[1]], [q[2], q[3]]])


def overlay_labels(ax, img, lab, alpha=0.38):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    big = np.kron(lab, np.ones((CELL, CELL)))
    ax.imshow(big, cmap=LABEL_CMAP, vmin=0, vmax=1, alpha=alpha, interpolation="nearest")
    for k in range(0, 257, CELL * 4):
        ax.axhline(k - 0.5, color=SURFACE, lw=0.4, alpha=0.6)
        ax.axvline(k - 0.5, color=SURFACE, lw=0.4, alpha=0.6)
    ax.set_xticks([]); ax.set_yticks([])


def grid_axes(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


LABEL_LEGEND = [Patch(facecolor=BLUE, alpha=0.6, label="landable (y=1)"),
                Patch(facecolor=ORANGE, alpha=0.6, label="not landable (y=0)")]


# ---------------------------------------------------------------- 1. anatomy
def fig_anatomy(X, y, clear, slope, idx):
    f = 40
    i = 4 * f + 1
    r = idx.iloc[i]
    fig = plt.figure(figsize=(15, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1])

    ax = fig.add_subplot(gs[:, 0:2])
    fr = frame(X, f)
    ax.imshow(norm(fr), cmap="gray", vmin=0, vmax=1)
    ax.axhline(255.5, color=AQUA, lw=1); ax.axvline(255.5, color=AQUA, lw=1)
    for q, (yy, xx) in enumerate([(0, 0), (0, 256), (256, 0), (256, 256)]):
        ax.text(xx + 8, yy + 22, f"quadrant {q}", color=SURFACE, fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", fc=INK, ec="none", alpha=0.6))
    ax.add_patch(plt.Rectangle((256, 0), 255, 255, fill=False, ec=AQUA, lw=2.5))
    ax.set_title(f"One full frame (512×512 px ≈ {512 * r.gsd_m_px / 1000:.0f} km across) = 4 crops\n"
                 f"{r.frame_id} · sun {r.sun_elevation_deg:.1f}° from {r.pass_side}", loc="left")
    ax.set_xticks([]); ax.set_yticks([])

    raw = np.asarray(X[i], np.float32)
    a = fig.add_subplot(gs[0, 2])
    im = a.imshow(raw, cmap="gray"); a.set_xticks([]); a.set_yticks([])
    a.set_title("X[i]: raw radiance (float16)", loc="left")
    fig.colorbar(im, ax=a, shrink=0.8)

    a = fig.add_subplot(gs[0, 3])
    a.imshow(norm(raw), cmap="gray", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])
    a.set_title("normalised: ÷ own p99, clip [0,1]", loc="left")

    a = fig.add_subplot(gs[0, 4])
    overlay_labels(a, norm(raw), y[i])
    a.set_title(f"y[i]: 16×16 label grid ({y[i].mean():.0%} landable)", loc="left")
    a.legend(handles=LABEL_LEGEND, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, frameon=False, fontsize=8)

    a = fig.add_subplot(gs[1, 2])
    im = a.imshow(slope[i], cmap=SEQ_BLUE, vmin=0, vmax=20); grid_axes(a)
    a.set_title("slope[i]: cell slope (°)", loc="left")
    cb = fig.colorbar(im, ax=a, shrink=0.8, extend="max", ticks=[0, 7, 14, 20])
    cb.ax.axhline(7, color=ORANGE, lw=2); cb.ax.set_yticklabels(["0", "7 (hazard)", "14", "20"])

    a = fig.add_subplot(gs[1, 3])
    im = a.imshow(clear[i], cmap=DIV, norm=TwoSlopeNorm(CLEAR_T, 0, 1500)); grid_axes(a)
    a.set_title("clear[i]: median clearance (m)", loc="left")
    fig.colorbar(im, ax=a, shrink=0.8, extend="max", ticks=[0, 250, 500, 1000, 1500])

    a = fig.add_subplot(gs[1, 4])
    a.imshow((clear[i] >= CLEAR_T).astype(int), cmap=LABEL_CMAP, vmin=0, vmax=1); grid_axes(a)
    agree = ((clear[i] >= CLEAR_T) == y[i].astype(bool)).mean()
    a.set_title(f"clear ≥ 500 m  ⇔  y = 1 ({agree:.0%} match)", loc="left")

    fig.suptitle("Anatomy of one training sample: image in, 16×16 landability grid out "
                 "(1 cell = 16×16 px ≈ 0.9 km)", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(OUT / "01_anatomy.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 2. gallery
def fig_gallery(X, y, idx):
    # spread picks over landable fraction so we see easy and hard cases
    frac = y.reshape(len(y), -1).mean(1)
    order = np.argsort(frac, kind="stable")
    picks = [order[int(q * (len(order) - 1))] for q in np.linspace(0.02, 0.98, 12)]
    fig, axes = plt.subplots(3, 8, figsize=(17, 7.2), layout="constrained")
    for k, i in enumerate(picks):
        r = idx.iloc[i]
        img = norm(X[i])
        a_img, a_lab = axes[k // 4, (k % 4) * 2], axes[k // 4, (k % 4) * 2 + 1]
        a_img.imshow(img, cmap="gray", vmin=0, vmax=1); a_img.set_xticks([]); a_img.set_yticks([])
        a_img.set_title(f"#{i} · sun {r.sun_elevation_deg:.0f}° {r.pass_side}", loc="left", fontsize=8, fontweight="normal")
        overlay_labels(a_lab, img, y[i], alpha=0.45)
        a_lab.set_title(f"{frac[i]:.0%} landable", loc="left", fontsize=8)
    fig.legend(handles=LABEL_LEGEND, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Twelve training crops: image (left) and the same crop with its label grid (right), "
                 "ordered from almost nothing landable to almost everything",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(OUT / "02_gallery.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 3. lighting
def fig_lighting(X, y, idx):
    """Same ground, different sun: find frame pairs whose centres nearly coincide."""
    fr = idx.groupby("frame_id").first().reset_index()
    lat, lon = fr.center_lat_deg.values, fr.center_lon_deg.values
    d = np.hypot(lat[:, None] - lat[None], lon[:, None] - lon[None])
    np.fill_diagonal(d, 9)
    morn = (fr.pass_side.values == "morning")
    diff_side = morn[:, None] != morn[None]
    d_side = np.where(diff_side, d, 9)
    a, b = np.unravel_index(np.argmin(d_side), d.shape)
    # a third view of the same spot, preferring a very different sun elevation
    near = np.where(d[a] < 0.08)[0]
    c = near[np.argmax(np.abs(fr.sun_elevation_deg.values[near] - fr.sun_elevation_deg.values[a]))] if len(near) else b
    trio = [a, b, c] if c not in (a, b) else [a, b]
    fid2row = {f: k for k, f in enumerate(idx.frame_id.unique())}

    fig, axes = plt.subplots(1, len(trio), figsize=(5.2 * len(trio), 5.6), layout="constrained")
    for ax, k in zip(axes, trio):
        r = fr.iloc[k]
        f = fid2row[r.frame_id]
        ax.imshow(norm(frame(X, f)), cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"sun {r.sun_elevation_deg:.1f}° elevation, from the {'east' if r.sun_azimuth_deg < 180 else 'west'} "
                     f"({r.pass_side})\ncentre {r.center_lat_deg:.3f}°N {r.center_lon_deg:.3f}°E", loc="left")
    fig.suptitle("Same patch of ground, two lighting conditions: shadows flip with the sun direction and lengthen as it drops.\n"
                 "The labels come from the elevation model, so they are identical in both.",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(OUT / "03_lighting.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 4. dataset stats
def fig_stats(X, y, clear, slope, idx):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")

    # (a) where the frames are
    a = axes[0, 0]
    fr = idx.groupby("frame_id").first()
    for (tile, col) in zip(sorted(fr.tile.unique()), [BLUE, ORANGE, AQUA]):
        s = fr[fr.tile == tile]
        a.scatter(s.center_lon_deg, s.center_lat_deg, s=8, color=col, alpha=0.7, label=tile, edgecolor="none")
    a.set_xlabel("longitude (°E)"); a.set_ylabel("latitude (°N)")
    a.set_title("(a) Frame centres: 3 tiles, western band of each", loc="left")
    a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3); a.grid(True); a.set_aspect("equal")

    # (b) sun elevation by pass side
    a = axes[0, 1]
    bins = np.arange(10, 30.5, 1)
    a.hist([fr.sun_elevation_deg[fr.pass_side == sd] for sd in ("morning", "evening")], bins=bins, stacked=True,
           color=[BLUE, ORANGE], label=["morning (sun from E)", "evening (sun from W)"], edgecolor=SURFACE, linewidth=1.5)
    a.axvspan(2, 40, color=GRID, alpha=0.5, zorder=0)
    a.text(21, a.get_ylim()[1] * 0.93, "lighting augmentation covers 2–40°", ha="center", fontsize=8, color=INK2)
    a.set_xlim(0, 42); a.set_xlabel("sun elevation (°)"); a.set_ylabel("frames")
    a.set_title("(b) Lighting conditions in train (frames)", loc="left"); a.legend(frameon=False, fontsize=8, loc="lower right")
    a.grid(True, axis="y")

    # (c) raw brightness vs sun -> why per-crop normalisation
    a = axes[0, 2]
    sub = np.arange(0, len(idx), 3)
    med = np.array([np.median(np.asarray(X[i], np.float32)) for i in sub])
    sun = idx.sun_elevation_deg.values[sub]
    a.scatter(sun, med, s=5, color=BLUE, alpha=0.35, edgecolor="none")
    be = np.arange(10, 31, 2.5); bc = (be[:-1] + be[1:]) / 2
    bm = [np.median(med[(sun >= lo) & (sun < hi)]) for lo, hi in zip(be[:-1], be[1:])]
    a.plot(bc, bm, color=INK, lw=2, marker="o", ms=5, label="median per 2.5° bin")
    a.set_yscale("log"); a.set_ylim(0.02, 2); a.legend(frameon=False, fontsize=8, loc="lower right")
    a.set_xlabel("sun elevation (°)"); a.set_ylabel("median raw radiance of crop (log)")
    a.set_title("(c) Crops get ~3× brighter from 10° to 30° sun:\n"
                "     normalise per crop (lower sun = darker images)", loc="left"); a.grid(True)

    # (d) landable fraction per crop
    a = axes[1, 0]
    frac = y.reshape(len(y), -1).mean(1)
    a.hist(frac, bins=np.linspace(0, 1, 33), color=BLUE, edgecolor=SURFACE, linewidth=1)
    a.axvline(y.mean(), color=INK, lw=1.2, ls="--")
    a.text(y.mean() + 0.01, a.get_ylim()[1] * 0.92, f"overall base rate {y.mean():.1%}", fontsize=8, color=INK2)
    a.set_xlabel("fraction of the crop's 256 cells that are landable"); a.set_ylabel("crops")
    a.set_title("(d) Crops range from all-hazard to all-safe", loc="left"); a.grid(True, axis="y")

    # (e) slope vs clearance, coloured by label -> the label is non-local
    a = axes[1, 1]
    rng = np.random.default_rng(0)
    pick = rng.choice(y.size, 30000, replace=False)
    s_, c_, l_ = slope.ravel()[pick], clear.ravel()[pick], y.ravel()[pick]
    for val, col, name in [(0, ORANGE, "not landable"), (1, BLUE, "landable")]:
        m = l_ == val
        a.scatter(s_[m], np.maximum(c_[m], 1), s=3, color=col, alpha=0.35, edgecolor="none", label=name)
    a.set_yscale("log"); a.axhline(CLEAR_T, color=INK, lw=1, ls="--"); a.axvline(7, color=INK, lw=1, ls=":")
    a.text(11.8, CLEAR_T * 1.12, "500 m clearance = label threshold", fontsize=8, color=INK2, ha="right")
    a.text(7.2, 50, "7° hazard slope", fontsize=8, color=INK2)
    a.set_xlim(0, 12); a.set_ylim(40, 8000); a.set_xlabel("cell slope (°)"); a.set_ylabel("cell median clearance (m, log)")
    a.set_title("(e) Gentle slope is not enough: a flat cell next\n     to a hazard is still unlandable", loc="left")
    a.legend(frameon=False, fontsize=8, markerscale=4, loc="upper right"); a.grid(True)

    # (f) P(landable) vs slope
    a = axes[1, 2]
    edges = np.arange(0, 10.5, 0.5)
    sb = np.digitize(slope.ravel(), edges) - 1
    p = np.array([y.ravel()[sb == k].mean() if (sb == k).any() else np.nan for k in range(len(edges) - 1)])
    n = np.array([(sb == k).sum() for k in range(len(edges) - 1)])
    a.bar(edges[:-1] + 0.25, p, width=0.42, color=BLUE)
    a.axvline(7, color=INK, lw=1, ls=":")
    a.set_xlabel("cell slope (°)"); a.set_ylabel("share of cells labelled landable")
    a.set_ylim(0, 1); a.grid(True, axis="y")
    a.set_title("(f) Landability vanishes by ~4°, far below the 7° hazard\n"
                "     threshold: the 250 m buffer around hazards at work", loc="left")

    fig.suptitle(f"Training split at a glance · {idx.frame_id.nunique():,} frames · {len(idx):,} crops · "
                 f"{y.size:,} labelled cells", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(OUT / "04_stats.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    X, y, clear, slope, valid, idx = load()
    print("valid cells:", valid.mean(), "| y == (clear>=500):", ((clear >= CLEAR_T) == y.astype(bool)).mean())
    fig_anatomy(X, y, clear, slope, idx)
    fig_gallery(X, y, idx)
    fig_lighting(X, y, idx)
    fig_stats(X, y, clear, slope, idx)
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
