"""Figures and ablation numbers for docs/5_relighting.md (physics relighting write-up).

    python analysis/relight_doc_figures.py        (akida-gpu env, ~5-10 min on CPU)

Writes docs/figures/09-15_*.png and analysis/relight_ablation.json. Every number quoted in
docs/5_relighting.md comes from this script.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from landing.config import DATA_DIR  # noqa: E402
from landing.relight import (RelightParams, canonicalize, cast_shadow, load_frames,  # noqa: E402
                             relight_canonical, relight_frame, render)
from landing.relight_eval import Alignment  # noqa: E402
from relight_synthetic_test import E1, GSD, N_TRUE, fake_terrain, low_sun_float, metrics  # noqa: E402

FIG = HERE.parents[1] / "docs" / "figures"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": "#c3c2b7",
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": GRID, "font.size": 9})

# the history of the method: each step adds one fix (see docs/5_relighting.md section 6)
VARIANTS = {
    "first version": RelightParams(floor_dims=False, flat_win=31, hp_km=3.0, smooth_rows=3, max_slope_deg=90.0),
    "+ floor dims with sun": RelightParams(flat_win=31, hp_km=3.0, smooth_rows=3, max_slope_deg=90.0),
    "+ larger windows": RelightParams(smooth_rows=3, max_slope_deg=90.0),
    "+ slope cap (final)": RelightParams(),
}
results = {}


def norm(img):
    return np.clip(img / np.percentile(img, 99), 0, 1)


def shadow_share(img):
    return float((norm(img) < 0.05).mean())


# ---------------------------------------------------------------- 09 geometry
def fig_geometry():
    x = np.linspace(0, 14, 1400)                                     # km
    h = 40 * np.sin(x / 1.7) + 25 * np.sin(x / 0.6 + 1)              # rolling ground, m
    for xc, D in ((5.0, 2.6), (10.5, 1.2)):                          # two simple craters
        r, R = np.abs(x - xc), D / 2
        h += np.where(r < R, 0.04 * D * 1000 + 0.2 * D * 1000 * ((r / R) ** 2 - 1),
                      0.04 * D * 1000 * (R / np.maximum(r, R)) ** 3)
    dx = (x[1] - x[0]) * 1000
    s = np.arctan(np.gradient(h, dx))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), layout="constrained", sharex=True)
    for ax, e in zip(axes, (25.0, 7.0)):
        self_sh = np.sin(np.radians(e) + s) <= 0
        cast = cast_shadow(h[None], dx, e, soft_deg=0)[0] > 0.5
        ax.fill_between(x, h.min() - 40, h, color="#ecebe6", lw=0)
        ax.plot(x, h, color=INK2, lw=1)
        for mask, col, lab in ((cast & ~self_sh, BLUE, "cast shadow (terrain upstream blocks the sun)"),
                               (self_sh, ORANGE, "self-shadow (slope faces away by more than e)")):
            ax.plot(x, np.where(mask, h, np.nan), color=col, lw=4, solid_capstyle="butt", label=lab)
        i_rim = np.argmax(np.where(np.abs(x - 3.7) < 0.3, h, -np.inf))  # sun-side rim of the big crater
        xr = np.linspace(x[i_rim], x[i_rim] + 3.5, 50)
        ax.plot(xr, h[i_rim] - (xr - x[i_rim]) * 1000 * np.tan(np.radians(e)), color="#eda100", lw=1.2, ls="--",
                label="grazing sun ray over the rim")
        ax.set_title(f"sun elevation e = {e:.0f}° (light from the left)  ·  shadow length L = Δh / tan e "
                     f"= {1 / np.tan(np.radians(e)):.1f} × Δh  ·  {(cast | self_sh).mean():.0%} of the profile dark",
                     loc="left")
        ax.set_ylabel("height (m)"); ax.set_ylim(h.min() - 40, h.max() + 60); ax.grid(True, axis="y")
    axes[0].legend(loc="upper right", frameon=False, fontsize=8, ncol=3)
    axes[1].set_xlabel("distance along the sun direction (km)  ·  vertical exaggeration ≈ 15×")
    fig.suptitle("Why low sun is hard: the same terrain at 25° and 7°", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(FIG / "09_relight_geometry.png", dpi=100); plt.close(fig)


# ---------------------------------------------------------------- 14/15 vector diagrams for section 2
SUN = "#d08c00"
S_DEG, E_DEG = 15.0, 25.0                                           # exaggerated so the angles are readable
MATH = {"mathtext.fontset": "cm", "font.size": 12}


def arc(ax, r, a0, a1, color, label, lr=None):
    """Arc around the origin from angle a0 to a1 (degrees), labelled at its middle."""
    t = np.radians(np.linspace(a0, a1, 60))
    ax.plot(r * np.cos(t), r * np.sin(t), color=color, lw=1.2)
    m = np.radians((a0 + a1) / 2); lr = lr or r + 0.12
    ax.text(lr * np.cos(m), lr * np.sin(m), label, color=color, ha="center", va="center")


def vec(ax, v, color, label, lpos, ha="center"):
    ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, shrinkA=0, shrinkB=0,
                                               mutation_scale=15))
    ax.text(*lpos, label, color=color, ha=ha, va="center")


def ground_and_normal(ax, s, L=1.25):
    """Ground line through the origin at slope angle s, its unit tangent t and unit normal n."""
    sr = np.radians(s)
    t, n = np.array([np.cos(sr), np.sin(sr)]), np.array([-np.sin(sr), np.cos(sr)])
    ax.add_patch(plt.Polygon([-L * t, L * t, (L * t[0], -1), (-L * t[0], -1)], color="#ecebe6", lw=0))
    ax.plot(*np.array([-L * t, L * t]).T, color=INK2, lw=1.8)
    ax.plot([-L, L], [0, 0], color=MUTED, lw=0.7, ls=":")
    ax.plot([0, 0], [0, 1.05], color=MUTED, lw=0.7, ls=":")
    vec(ax, n, BLUE, r"$\hat{n} = (-\sin s,\ \cos s)$", n + [0.02, 0.1])
    return t, n


def right_angle(ax, a, b, size=0.07):
    a, b = np.asarray(a) * size, np.asarray(b) * size
    ax.plot(*np.array([a, a + b, b]).T, color=INK2, lw=0.9)


def finish(ax, path, ylim):
    ax.set_aspect("equal"); ax.set_xlim(-1.25, 1.25); ax.set_ylim(*ylim); ax.axis("off")
    ax.figure.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.03); plt.close(ax.figure)


def fig_slope_angle():
    s = S_DEG
    with plt.rc_context(MATH):
        fig, ax = plt.subplots(figsize=(4.6, 2.6))
        t, n = ground_and_normal(ax, s)
        vec(ax, t, ORANGE, r"$\hat{t} = (\cos s,\ \sin s)$", (0.3, 0.42), ha="left")
        right_angle(ax, t, n)
        dx = 1.12                                                    # rise-over-run triangle on the ground line
        dh = dx * np.tan(np.radians(s))
        ax.plot([dx, dx], [0, dh], color=INK, lw=1.1)
        ax.text(dx / 2, -0.04, r"$\Delta x$", ha="center", va="top")
        ax.text(dx + 0.03, dh / 2, r"$\Delta h$", ha="left", va="center")
        arc(ax, 0.42, 0, s, INK, r"$s$", lr=0.53)
        arc(ax, 0.42, 90, 90 + s, INK, r"$s$", lr=0.53)
        ax.text(1.22, -0.22, r"$+x$", color=MUTED, ha="right", va="top", fontsize=10)
        finish(ax, FIG / "14_relight_slope_angle.png", (-0.3, 1.2))


def fig_incidence():
    s, e = S_DEG, E_DEG
    with plt.rc_context(MATH):
        fig, ax = plt.subplots(figsize=(4.6, 2.6))
        t, n = ground_and_normal(ax, s)
        u = np.array([-np.cos(np.radians(e)), np.sin(np.radians(e))])
        vec(ax, u, SUN, r"$\hat{u} = (-\cos e,\ \sin e)$", u + [0.0, 0.13])
        right_angle(ax, -t, n)
        arc(ax, 0.55, 180 - e, 180, SUN, r"$e$", lr=0.65)
        arc(ax, 0.55, 180, 180 + s, INK2, r"$s$", lr=0.65)
        arc(ax, 0.85, 180 - e, 180 + s, INK, r"$e+s$", lr=1.07)
        arc(ax, 0.3, 90 + s, 180 - e, BLUE, r"$i$", lr=0.4)
        ax.text(1.22, -0.22, r"$+x$", color=MUTED, ha="right", va="top", fontsize=10)
        finish(ax, FIG / "15_relight_incidence.png", (-0.3, 1.2))


# ---------------------------------------------------------------- pairs
def find_pairs(k=20):
    fr = pd.read_csv(DATA_DIR / "train" / "index.csv").iloc[::4].reset_index(drop=True)
    km = np.pi * 1737.4 / 180
    lat, lon = fr.center_lat_deg.to_numpy(), fr.center_lon_deg.to_numpy()
    d = np.hypot((lat[:, None] - lat[None]) * km, (lon[:, None] - lon[None]) * np.cos(np.radians(lat))[:, None] * km)
    e = fr.sun_elevation_deg.to_numpy(); side = np.asarray(fr.pass_side, str)
    ok = (d < 5) & (side[:, None] == side[None]) & (e[:, None] - e[None] > 7) & (e[None] < 14)
    return sorted(zip(*np.nonzero(ok)), key=lambda ij: d[ij])[:k]


def load_pair(i, j):
    imgs, m = load_frames("train", frames=[i, j])
    return imgs[0], imgs[1], m.iloc[0], m.iloc[1]


def real_in_hi_grid(hi, lo, mh, ml):
    """The real low-sun frame resampled into the high-sun frame's pixel grid (NaN = not covered),
    so it can be shown next to images derived from the high-sun frame."""
    back = Alignment(lo, hi, float(ml.gsd_m_px), float(mh.gsd_m_px))   # maps lo -> hi grid
    return back(lo)


def show_gray(ax, img, crop=(slice(None), slice(None))):
    """Normalise over finite pixels; uncovered (NaN) area drawn as light grey."""
    finite = np.isfinite(img)
    n = np.clip(img / np.percentile(img[finite], 99), 0, 1)
    rgb = np.repeat(np.where(finite, n, 0)[..., None], 3, -1)
    rgb[~finite] = (0.88, 0.88, 0.85)
    ax.imshow(rgb[crop]); ax.axis("off")


# ---------------------------------------------------------------- 10 pipeline stages
def fig_pipeline(pairs):
    i, j = pairs[1]
    hi, lo, mh, ml = load_pair(i, j)
    st = {}
    relight_canonical(canonicalize(hi, mh.sun_azimuth_deg), float(mh.sun_elevation_deg), float(ml.sun_elevation_deg),
                      float(mh.gsd_m_px), RelightParams(), steps=st)
    flip = lambda a: canonicalize(a, mh.sun_azimuth_deg)            # back to image orientation
    panels = [
        (norm(st["input"]), "gray", (0, 1), f"1 input, sun {mh.sun_elevation_deg:.1f}°"),
        (st["flat"] / np.percentile(st["input"], 99), "gray", (0, 1), "2 flat-ground level (127 px mean of lit px)"),
        (st["ratio"], "gray", (0, 2), "3 brightness ratio R = I / I_flat"),
        (st["slope_deg"], "RdBu_r", (-25, 25), "4 slope along the sun direction (°)"),
        (st["relief_m"], "RdBu_r", (-np.percentile(np.abs(st["relief_m"]), 99), np.percentile(np.abs(st["relief_m"]), 99)),
         "5 relief: integrated + high-passed (m)"),
        (1 - st["cast"], "gray", (0, 1), f"6 cast shadows at {ml.sun_elevation_deg:.1f}° (black)"),
        (norm(st["output"]), "gray", (0, 1), f"7 OUTPUT relit to {ml.sun_elevation_deg:.1f}°"),
        (None, "gray", (0, 1), f"8 REAL frame at {ml.sun_elevation_deg:.1f}° (aligned)"),
    ]
    fig, ax = plt.subplots(2, 4, figsize=(17, 9), layout="constrained")
    for a, (img, cmap, (lo_v, hi_v), t) in zip(ax.ravel(), panels):
        a.set_title(t, loc="left"); a.axis("off")
        if img is None:                                             # real frame, already in image orientation
            show_gray(a, real_in_hi_grid(hi, lo, mh, ml)); continue
        im = a.imshow(flip(img), cmap=cmap, vmin=lo_v, vmax=hi_v)
        if cmap == "RdBu_r":
            fig.colorbar(im, ax=a, shrink=0.75)
    fig.suptitle("The relighting pipeline step by step on one real frame (sun from the left)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(FIG / "10_relight_pipeline_stages.png", dpi=80); plt.close(fig)


# ---------------------------------------------------------------- 11 fixes on real frames
def fig_fixes(pairs):
    rows = [(pairs[1], (slice(140, 400), slice(200, 460)), "crater"),
            (pairs[0], (slice(60, 320), slice(252, 512)), "overexposed patch")]
    fig, ax = plt.subplots(len(rows), 6, figsize=(19, 7.2), layout="constrained")
    for r, ((i, j), crop, what) in enumerate(rows):
        hi, lo, mh, ml = load_pair(i, j)
        e2 = float(ml.sun_elevation_deg)
        lo_al = real_in_hi_grid(hi, lo, mh, ml)
        imgs = [(hi, f"input, sun {mh.sun_elevation_deg:.1f}°")]
        imgs += [(relight_frame(hi, mh, e2, p)[0], f"{name}") for name, p in VARIANTS.items()]
        imgs += [(lo_al, f"REAL at {e2:.1f}° (aligned)")]
        for c, (img, t) in enumerate(imgs):
            show_gray(ax[r, c], img, crop)
            ax[r, c].set_title(t, loc="left")
        ax[r, 0].text(-0.06, 0.5, what, transform=ax[r, 0].transAxes, rotation=90, va="center", ha="right",
                      fontsize=11, fontweight="bold", color=INK2)
    fig.suptitle("Each fix, applied in turn, on two real frames (relit to the sun of a real low-sun frame of the same ground)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(FIG / "11_relight_fixes_real.png", dpi=85); plt.close(fig)


# ---------------------------------------------------------------- 12 synthetic + ablation
def synthetic():
    h = fake_terrain()
    src = render(h, GSD, E1, n=N_TRUE, floor=0.02 * np.sin(np.radians(E1)) ** N_TRUE)
    table, imgs = {}, {}
    for e2 in (10.0, 7.0, 4.0):
        truth = render(h, GSD, e2, n=N_TRUE, floor=0.02 * np.sin(np.radians(e2)) ** N_TRUE)
        cands = {"raw (do nothing)": src, "low-sun shading": low_sun_float(src, E1, e2)}
        cands.update({k: relight_canonical(src, E1, e2, GSD, p)[0] for k, p in VARIANTS.items()})
        for k, img in cands.items():
            r, iou, share = metrics(img, truth)
            table.setdefault(k, {})[f"{e2:.0f}"] = {"r": round(float(r), 3), "shadow_iou": round(float(iou), 3)}
        table.setdefault("true shadow share", {})[f"{e2:.0f}"] = round(float(share), 3)
        imgs[e2] = (truth, cands)
    results["synthetic"] = table
    fig, ax = plt.subplots(3, 4, figsize=(15, 11.6), layout="constrained")
    sl = (slice(128, 384), slice(128, 384))
    for r, e2 in enumerate((10.0, 7.0, 4.0)):
        truth, cands = imgs[e2]
        for c, (k, img) in enumerate([("TRUE", truth), ("low-sun shading", cands["low-sun shading"]),
                                      ("first version", cands["first version"]), ("+ slope cap (final)", cands["+ slope cap (final)"])]):
            ax[r, c].imshow(img[sl], cmap="gray", vmin=0, vmax=np.percentile(img, 99)); ax[r, c].axis("off")
            sc = "ground truth" if k == "TRUE" else f"r {table[k][f'{e2:.0f}']['r']:.2f} · shadow IoU {table[k][f'{e2:.0f}']['shadow_iou']:.2f}"
            name = {"TRUE": "TRUE rendering", "first version": "relighting, first version",
                    "+ slope cap (final)": "relighting, final"}.get(k, k)
            ax[r, c].set_title(f"{name} → {e2:.0f}°" + "\n" + sc, loc="left")
    fig.suptitle(f"Synthetic terrain with known heights: input rendered at {E1:.0f}°, relit to 10°, 7°, 4° (centre 256×256)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(FIG / "12_relight_synthetic_grid.png", dpi=75); plt.close(fig)


# ---------------------------------------------------------------- 13 calibration on real pairs
def real_pairs(pairs):
    data = [load_pair(i, j) for i, j in pairs]
    real = np.array([shadow_share(lo) for _, lo, _, _ in data])
    src = np.array([shadow_share(hi) for hi, _, _, _ in data])
    lows = np.array([shadow_share(low_sun_float(hi, mh.sun_elevation_deg, ml.sun_elevation_deg)) for hi, _, mh, ml in data])
    variants = {k: float(np.mean([shadow_share(relight_frame(hi, mh, float(ml.sun_elevation_deg), replace(p, soft_deg=0))[0])
                                  for hi, _, mh, ml in data])) for k, p in VARIANTS.items()}
    results["real_pairs"] = {"n_pairs": len(pairs), "sun_from": float(np.mean([d[2].sun_elevation_deg for d in data])),
                             "sun_to": float(np.mean([d[3].sun_elevation_deg for d in data])),
                             "real_low_sun": float(real.mean()), "high_sun_source": float(src.mean()),
                             "low_sun_shading": float(lows.mean()), "variants": variants}
    sweep = {}
    for n in (1.0, 2.0):
        for w in (31, 63, 127, 255, 511):
            p = RelightParams(n=n, flat_win=w, soft_deg=0)
            sweep[(n, w)] = float(np.mean([shadow_share(relight_frame(hi, mh, float(ml.sun_elevation_deg), p)[0])
                                           for hi, _, mh, ml in data]))
    results["flat_win_sweep"] = {f"n={n:.0f},win={w}": v for (n, w), v in sweep.items()}

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), layout="constrained")
    wins = [31, 63, 127, 255, 511]
    for n, col in ((2.0, BLUE), (1.0, ORANGE)):
        ys = [sweep[(n, w)] * 100 for w in wins]
        ax[0].plot(wins, ys, color=col, lw=2, marker="o", ms=7, label=f"brightness exponent n = {n:.0f}")
    ax[0].legend(loc="upper left", frameon=False)
    ax[0].axhline(real.mean() * 100, color=INK, ls="--", lw=1)
    ax[0].text(511, real.mean() * 100 - 0.7, f"real low-sun frames: {real.mean():.1%}", color=INK2, ha="right")
    ax[0].axhline(src.mean() * 100, color=MUTED, ls=":", lw=1)
    ax[0].text(31, src.mean() * 100 + 0.4, f"high-sun input: {src.mean():.1%}", color=INK2)
    ax[0].set_xscale("log", base=2); ax[0].set_xticks(wins, [str(w) for w in wins]); ax[0].grid(True, axis="y")
    ax[0].set_xlabel("flat-field window (px)  ·  hp 8 km, relief gain 1"); ax[0].set_ylabel("shadow share (%)")
    ax[0].set_title("Shadow share of relit frames vs the flat-field window", loc="left")
    names = ["high-sun input", "low-sun shading"] + list(variants) + ["REAL low sun"]
    vals = [src.mean(), lows.mean()] + list(variants.values()) + [real.mean()]
    cols = [MUTED, ORANGE] + [BLUE] * len(variants) + [INK]
    ax[1].barh(range(len(vals)), [v * 100 for v in vals], color=cols, height=0.62)
    for k, v in enumerate(vals):
        ax[1].text(v * 100 + 0.15, k, f"{v:.1%}", va="center", color=INK2)
    ax[1].set_yticks(range(len(vals)), names); ax[1].invert_yaxis(); ax[1].grid(True, axis="x")
    ax[1].set_xlabel("shadow share (%)"); ax[1].set_title("Each fix in turn, against the real low-sun frames", loc="left")
    fig.suptitle(f"Calibration on {len(pairs)} same-ground train pairs, sun {results['real_pairs']['sun_from']:.1f}° → "
                 f"{results['real_pairs']['sun_to']:.1f}° (alignment-free)", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(FIG / "13_relight_calibration.png", dpi=95); plt.close(fig)


if __name__ == "__main__":
    only = set(sys.argv[1:])                                        # e.g. "10 11" to redo just those figures
    want = lambda k: not only or k in only
    pairs = find_pairs() if want("10") or want("11") or want("13") else None
    if want("09"): fig_geometry(); print("09 done")
    if want("14"): fig_slope_angle(); print("14 done")
    if want("15"): fig_incidence(); print("15 done")
    if want("10"): fig_pipeline(pairs); print("10 done")
    if want("11"): fig_fixes(pairs); print("11 done")
    if want("12"): synthetic(); print("12 done")
    if want("13"): real_pairs(pairs); print("13 done")
    if not only:
        (HERE / "relight_ablation.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
