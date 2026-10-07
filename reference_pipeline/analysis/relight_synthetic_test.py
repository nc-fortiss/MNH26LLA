"""Physics relighting, build step 1: synthetic unit test with a known height map.

Render fake lunar terrain at e1 = 20 deg, relight it to a lower e2 with landing/relight.py, and
compare against the *true* rendering at e2. Also compares the low-sun shading augmentation and "do nothing" (raw).
Catches sign, mirror and drift bugs before touching real data.

    python analysis/relight_synthetic_test.py       (akida-gpu env; numpy + scipy only)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from landing.relight import RelightParams, canonicalize, relight_canonical, relight_frame, render  # noqa: E402

GSD, N_TRUE, E1 = 58.5, 2.0, 20.0
rng = np.random.default_rng(0)


def fake_terrain(size=512):
    """Simple craters (depth 0.2 D, rim 0.04 D) on gently rolling ground, heights in metres."""
    y, x = np.mgrid[0:size, 0:size] * GSD
    h = gaussian_filter(rng.normal(size=(size, size)), 25) * 1.2e4      # rolling ground, few-degree slopes
    for _ in range(45):
        D = np.exp(rng.uniform(np.log(300), np.log(4000)))
        cx, cy = rng.uniform(0, size * GSD, 2)
        r, R = np.hypot(x - cx, y - cy), D / 2
        rim, depth = 0.04 * D, 0.2 * D
        h += np.where(r < R, rim + depth * ((r / R) ** 2 - 1), rim * (R / np.maximum(r, R)) ** 3)
    return h.astype(np.float32)


def low_sun_float(img, e1, e2, win=31):
    """Low-sun shading (same formula as landing.data.low_sun), on float images."""
    flat = uniform_filter(img, win)
    g = np.tan(np.radians(e1)) / np.tan(np.radians(e2))
    return flat * np.maximum(1 + g * (img / np.maximum(flat, 1e-9) - 1), 0)


def metrics(img, truth, margin=64):
    """Pearson r and shadow IoU, ignoring the sun-side margin (no upstream terrain there)."""
    a, b = img[:, margin:], truth[:, margin:]
    r = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    sa, sb = a < 0.15 * np.median(a), b < 0.15 * np.median(b)
    iou = (sa & sb).sum() / max((sa | sb).sum(), 1)
    return r, iou, sb.mean()



def main():
    h = fake_terrain()
    slope_deg = np.degrees(np.arctan(np.hypot(*np.gradient(h, GSD))))
    print(f"terrain: relief std {h.std():.0f} m, slopes median {np.median(slope_deg):.1f} deg, "
          f"{(slope_deg > 7).mean():.0%} of pixels steeper than 7 deg")
    src = render(h, GSD, E1, n=N_TRUE, floor=0.02 * np.sin(np.radians(E1)) ** N_TRUE)

    print(f"\n{'e2':>4s} {'method':22s} {'pearson r':>9s} {'shadow IoU':>10s}   (true shadow share)")
    rows = {}
    for e2 in (10.0, 7.0, 4.0):
        truth = render(h, GSD, e2, n=N_TRUE, floor=0.02 * np.sin(np.radians(e2)) ** N_TRUE)
        cands = {"raw (do nothing)": src, "low-sun shading": low_sun_float(src, E1, e2)}
        for n_inv in (2.0, 1.0):
            for hp in (3.0, 8.0):
                out, d = relight_canonical(src, E1, e2, GSD, RelightParams(n=n_inv, hp_km=hp))
                cands[f"relight n={n_inv:.0f} hp={hp:.0f}km"] = out
        for name, img in cands.items():
            r, iou, share = metrics(img, truth)
            rows[(e2, name)] = (r, iou)
            print(f"{e2:4.0f} {name:22s} {r:9.3f} {iou:10.3f}   ({share:.1%})")

    # orientation test: the same terrain lit from the right (morning) must give the mirrored result
    meta = type("M", (), {"sun_azimuth_deg": 90.0, "sun_elevation_deg": E1, "gsd_m_px": GSD})()
    mirrored_src = canonicalize(src, 90.0)                              # what a morning frame looks like
    out_m, _ = relight_frame(mirrored_src, meta, 7.0)
    out_c, _ = relight_canonical(src, E1, 7.0, GSD)
    print(f"\norientation check (morning frame = mirrored evening frame): max diff "
          f"{np.abs(canonicalize(out_m, 90.0) - out_c).max():.2e}")

    # figure
    e2 = 7.0
    truth = render(h, GSD, e2, n=N_TRUE, floor=0.02 * np.sin(np.radians(e2)) ** N_TRUE)
    panels = [(src, f"input: rendered at {E1:.0f}°"), (truth, f"TRUE rendering at {e2:.0f}°"),
              (low_sun_float(src, E1, e2), f"low-sun shading → {e2:.0f}° (r={rows[(e2, 'low-sun shading')][0]:.2f})"),
              (relight_canonical(src, E1, e2, GSD)[0], f"relight → {e2:.0f}° (r={rows[(e2, 'relight n=2 hp=8km')][0]:.2f})")]
    fig, ax = plt.subplots(1, 4, figsize=(18, 5), layout="constrained")
    for a, (img, t) in zip(ax, panels):
        a.imshow(img[128:384, 128:384], cmap="gray", vmin=0, vmax=np.percentile(img, 99)); a.set_title(t); a.axis("off")
    fig.suptitle("Physics relighting, synthetic test: sun from the left, known terrain (centre 256×256 shown)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    out = Path(__file__).resolve().parent.parent / "docs" / "figures" / "07_relight_synthetic.png"
    fig.savefig(out, dpi=80)
    print("saved", out)


if __name__ == "__main__":
    main()
