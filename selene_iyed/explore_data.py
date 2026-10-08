"""Look at the data: images (X), labels (y), and the float -> uint8 conversion.

    python explore_data.py            # val split, saves PNGs into figures/
    python explore_data.py train
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocess import to_uint8

split = sys.argv[1] if len(sys.argv) > 1 else "val"
root = Path(__file__).parent
out = root / "figures"
out.mkdir(exist_ok=True)

X = np.load(root / split / "X.npy", mmap_mode="r")      # (N, 256, 256) float16
y = np.load(root / split / "y.npy", mmap_mode="r")      # (N, 16, 16) uint8
valid = np.load(root / split / "valid.npy", mmap_mode="r")
slope = np.load(root / split / "slope.npy", mmap_mode="r")
clear = np.load(root / split / "clear.npy", mmap_mode="r")
idx = pd.read_csv(root / split / "index.csv")

print(f"{split}: X {X.shape} {X.dtype} | y {y.shape} {y.dtype}")
print(f"landable fraction (base rate): {np.asarray(y).mean():.4f}")
print(f"ignored cells (valid==0): {(np.asarray(valid) == 0).mean():.4f}")

# ---------------------------------------------------------------- 1. samples
# pick crops with a mix of landable / not landable, at different sun angles
frac = np.asarray(y).reshape(len(y), -1).mean(1)
mixed = np.where((frac > 0.3) & (frac < 0.7))[0]
order = mixed[np.argsort(idx.sun_elevation_deg.values[mixed])]
picks = order[np.linspace(0, len(order) - 1, 4).astype(int)]

fig, axes = plt.subplots(len(picks), 5, figsize=(20, 4.2 * len(picks)))
for r, i in enumerate(picks):
    raw = np.asarray(X[i], dtype=np.float32)
    u8 = to_uint8(raw)
    row = idx.iloc[i]

    a = axes[r, 0]
    im = a.imshow(raw, cmap="gray")
    a.set_title(f"X raw float  #{i}\nmin {raw.min():.2f} max {raw.max():.2f}")
    fig.colorbar(im, ax=a, fraction=0.046)

    a = axes[r, 1]
    a.imshow(u8, cmap="gray", vmin=0, vmax=255)
    a.set_title(f"X as uint8 (what Akida sees)\nsun {row.sun_elevation_deg:.1f}°  "
                f"{(u8 == 255).mean():.1%} saturated")

    a = axes[r, 2]
    a.imshow(u8, cmap="gray", vmin=0, vmax=255)
    # each label cell = 16x16 image pixels -> stretch the 16x16 grid over 256x256
    overlay = np.zeros((16, 16, 4))
    overlay[np.asarray(y[i]) == 1] = [0, 1, 0, 0.35]   # green = landable
    overlay[np.asarray(y[i]) == 0] = [1, 0, 0, 0.35]   # red = not landable
    a.imshow(overlay, extent=(0, 256, 256, 0), interpolation="nearest")
    for k in range(0, 257, 16):
        a.axhline(k, color="w", lw=0.3)
        a.axvline(k, color="w", lw=0.3)
    a.set_title(f"y on top of X (green = landable)\n{np.asarray(y[i]).mean():.0%} landable")

    a = axes[r, 3]
    im = a.imshow(slope[i], cmap="magma")
    a.set_title("slope per cell (deg)  [not a model input]")
    fig.colorbar(im, ax=a, fraction=0.046)

    a = axes[r, 4]
    im = a.imshow(clear[i], cmap="viridis")
    a.contour(clear[i], levels=[500], colors="w", linewidths=1)
    a.set_title("clearance per cell (m), white = 500 m\n[not a model input]")
    fig.colorbar(im, ax=a, fraction=0.046)

for a in axes.flat:
    a.set_xticks([])
    a.set_yticks([])
fig.tight_layout()
fig.savefig(out / f"{split}_samples.png", dpi=70)
print("saved", out / f"{split}_samples.png")

# --------------------------------------------- 2. rebuild one full 512 frame
# each 512x512 rendered frame was cut into 4 crops (quadrant 0..3)
fid = idx.frame_id.iloc[picks[1]]
rows = idx.index[idx.frame_id == fid].tolist()
q = {int(idx.quadrant[k]): np.asarray(X[k], dtype=np.float32) for k in rows}
if len(q) == 4:
    # check on RAW values which layout makes the seams continuous:
    # 0 1 / 2 3 (row-major) or 0 2 / 1 3 (col-major). Measured: row-major.
    seam_rm = np.abs(q[0][:, -1] - q[1][:, 0]).mean()
    seam_cm = np.abs(q[0][-1, :] - q[1][0, :]).mean()
    layout = [[0, 1], [2, 3]] if seam_rm <= seam_cm else [[0, 2], [1, 3]]
    print(f"quadrant seam check: row-major {seam_rm:.3f} vs col-major {seam_cm:.3f}"
          f" -> layout {layout}")
    # normalise the stitched frame as ONE image so the seams stay invisible
    frame = to_uint8(np.block([[q[layout[0][0]], q[layout[0][1]]],
                               [q[layout[1][0]], q[layout[1][1]]]]))
    fig, a = plt.subplots(figsize=(8, 8))
    a.imshow(frame, cmap="gray")
    a.axhline(256, color="y", lw=1)
    a.axvline(256, color="y", lw=1)
    for rr in range(2):
        for cc in range(2):
            a.text(cc * 256 + 8, rr * 256 + 24, f"quadrant {layout[rr][cc]}", color="y")
    a.set_title(f"full frame {fid} (4 crops stitched)")
    a.set_xticks([])
    a.set_yticks([])
    fig.savefig(out / f"{split}_full_frame.png", dpi=70, bbox_inches="tight")
    print("saved", out / f"{split}_full_frame.png")

# ------------------------------------- 3. what float -> uint8 does to values
n = min(300, len(X))
sub = np.asarray(X[:n], dtype=np.float32)
u8 = to_uint8(sub)
p99 = np.percentile(sub, 99, axis=(1, 2))
levels = np.array([len(np.unique(c)) for c in u8])
back = u8.astype(np.float32) / 255.0                       # what the network sees after Rescaling(1/255)
ref = np.clip(sub / np.maximum(p99[:, None, None], 1e-6), 0, 1)
print(f"raw values: min {sub.min():.3f}  median {np.median(sub):.3f}  max {sub.max():.3f}")
print(f"per-crop p99: {p99.min():.3f} .. {p99.max():.3f}  (brightness varies {p99.max() / p99.min():.0f}x)")
print(f"uint8 distinct levels per crop: median {np.median(levels):.0f} (min {levels.min()})")
print(f"saturated pixels (==255): {(u8 == 255).mean():.2%}   black (==0): {(u8 == 0).mean():.2%}")
print(f"rounding error float->uint8: mean {np.abs(back - ref).mean():.5f}, max {np.abs(back - ref).max():.5f}"
      f"  (max possible 1/510 = {1 / 510:.5f})")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].hist(sub.ravel(), bins=200, log=True)
axes[0].set_title("raw float radiance (all pixels, 300 crops)")
axes[1].hist(p99, bins=40)
axes[1].set_title("per-crop 99th percentile: why we normalise per crop")
axes[2].hist(u8.ravel(), bins=256, log=True)
axes[2].set_title("after to_uint8: 0..255")
fig.tight_layout()
fig.savefig(out / f"{split}_histograms.png", dpi=70)
print("saved", out / f"{split}_histograms.png")
