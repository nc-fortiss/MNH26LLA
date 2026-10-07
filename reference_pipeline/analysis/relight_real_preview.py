"""Physics relighting, build step 2: first look on real frames (no alignment yet, visual only).

Finds same-ground, same-sun-side pairs in train (one high sun, one low sun), relights the
high-sun frame down to the low frame's elevation (low-sun shading and physics relighting), and shows them next to the real
low-sun frame. Writes docs/figures/08_relight_real_preview.png.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from landing.relight import load_frames, relight_frame  # noqa: E402

_, meta = load_frames("train", frames=[0])                          # cheap: only to get metadata shape
import pandas as pd                                                  # noqa: E402
from landing.config import DATA_DIR                                  # noqa: E402
fr = pd.read_csv(DATA_DIR / "train" / "index.csv").iloc[::4].reset_index(drop=True)
km = np.pi * 1737.4 / 180
lat, lon = fr.center_lat_deg.to_numpy(), fr.center_lon_deg.to_numpy()
d = np.hypot((lat[:, None] - lat[None]) * km, (lon[:, None] - lon[None]) * np.cos(np.radians(lat))[:, None] * km)
e = fr.sun_elevation_deg.to_numpy(); side = np.asarray(fr.pass_side, str)
ok = (d < 4) & (side[:, None] == side[None]) & (e[:, None] > 20) & (e[None] < 13)
pairs = sorted(zip(*np.nonzero(ok)), key=lambda ij: d[ij])[:3]
print("pairs (hi, lo):", [(int(i), int(j), f"{e[i]:.1f}->{e[j]:.1f} deg, {d[i, j]:.1f} km apart") for i, j in pairs])


def low_sun_float(img, e1, e2, win=31):
    flat = uniform_filter(img, win)
    g = np.tan(np.radians(e1)) / np.tan(np.radians(e2))
    return flat * np.maximum(1 + g * (img / np.maximum(flat, 1e-9) - 1), 0)


def norm(img):
    return np.clip(img / np.percentile(img, 99), 0, 1)


fig, ax = plt.subplots(len(pairs), 4, figsize=(17, 4.5 * len(pairs)), layout="constrained")
for r, (i, j) in enumerate(pairs):
    imgs, m = load_frames("train", frames=[i, j])
    hi, lo = imgs
    relit, diag = relight_frame(hi, m.iloc[0], float(m.sun_elevation_deg[1]))
    print(f"pair {r}: relight diagnostics {diag}")
    for k, (img, t) in enumerate([(hi, f"real, sun {m.sun_elevation_deg[0]:.1f}° ({m.pass_side[0]})"),
                                  (low_sun_float(hi, m.sun_elevation_deg[0], m.sun_elevation_deg[1]), f"low-sun shading → {m.sun_elevation_deg[1]:.1f}°"),
                                  (relit, f"relight → {m.sun_elevation_deg[1]:.1f}°"),
                                  (lo, f"REAL, sun {m.sun_elevation_deg[1]:.1f}° (≈ same ground, not aligned)")]):
        ax[r, k].imshow(norm(img), cmap="gray", vmin=0, vmax=1); ax[r, k].set_title(t, fontsize=10); ax[r, k].axis("off")
fig.suptitle("Physics relighting on real frames: relight a high-sun frame to its low-sun partner's elevation (full 512×512 frames)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
out = Path(__file__).resolve().parent.parent / "docs" / "figures" / "08_relight_real_preview.png"
fig.savefig(out, dpi=70)
print("saved", out)
