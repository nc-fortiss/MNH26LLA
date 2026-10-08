"""Train vs test: what changes? (test set is NOT in this copy -> test is SIMULATED
here from real train crops: random roll + darker, longer shadows.)

    python show_shift.py   ->  figures/train_vs_test.png, figures/sun_shift.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from augment import GRID, IMG, contrast, rotate
from preprocess import normalize, quantize

root = Path(__file__).parent
X = np.load(root / "train" / "X.npy", mmap_mode="r")
Y = np.load(root / "train" / "y.npy", mmap_mode="r")
V = np.load(root / "train" / "valid.npy", mmap_mode="r")
idx = pd.read_csv(root / "train" / "index.csv")
el = idx.sun_elevation_deg.values
frac = np.asarray(Y).reshape(len(Y), -1).mean(1)

# four crops with a mix of safe/unsafe, at sun 28, 22, 16, 10.5 deg
picks = []
for target in (28, 22, 16, 10.5):
    ok = np.where((np.abs(el - target) < 1.0) & (frac > 0.3) & (frac < 0.7))[0]
    picks.append(ok[len(ok) // 3])


def overlay(a, yy, vv):
    ov = np.zeros((GRID, GRID, 4))
    ov[(yy == 1) & (vv == 1)] = [0, 1, 0, 0.30]
    ov[(yy == 0) & (vv == 1)] = [1, 0, 0, 0.30]
    ov[vv == 0] = [0, 0, 1, 0.55]
    a.imshow(ov, extent=(0, IMG, IMG, 0), interpolation="nearest")


def show(a, img_u8, title, ov=None):
    a.imshow(img_u8, cmap="gray", vmin=0, vmax=255)
    if ov is not None:
        overlay(a, *ov)
    a.set_title(title, fontsize=10)
    a.set_xticks([])
    a.set_yticks([])


rng = np.random.default_rng(7)
fig, axes = plt.subplots(2, 4, figsize=(17, 9.4))
for c, i in enumerate(picks):
    raw = np.asarray(X[i], np.float32)
    show(axes[0, c], quantize(normalize(raw)),
         f"TRAIN   sun {el[i]:.0f}°   camera roll 0°\nshadows fall left/right only", (Y[i], V[i]))

    # simulated test: random roll + the low-sun look (harsher contrast, more black)
    ang = rng.uniform(20, 340)
    r_img, ry, rv = rotate(raw, Y[i], V[i], ang)
    sim = contrast(normalize(r_img), gamma=1.8, black=0.08)
    show(axes[1, c], quantize(sim),
         f"TEST-LIKE (simulated)   sun ~{max(4, el[i] - 12):.0f}°   roll {ang:.0f}°\n"
         "shadows fall any direction, darker", (ry, rv))
axes[0, 0].set_ylabel("what we train on", fontsize=12)
axes[1, 0].set_ylabel("what the hidden test looks like", fontsize=12)
fig.suptitle("Same ground, two worlds   (green = safe, red = not safe, blue = ignored corner)\n"
             "bottom row is a SIMULATION built from the top row: the real test set is not in our copy",
             fontsize=12)
fig.tight_layout()
fig.savefig(root / "figures" / "train_vs_test.png", dpi=65)
print("saved figures/train_vs_test.png")

# ---------------------------------------------------------------- the numbers
vidx = pd.read_csv(root / "val" / "index.csv")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
bins = np.arange(0, 32, 1)
ax[0].hist(idx.sun_elevation_deg, bins, alpha=.8, label="train 10–30°")
ax[0].hist(vidx.sun_elevation_deg, bins, alpha=.8, label="val 10–30°")
ax[0].axvspan(4, 10, color="tab:red", alpha=.25, label="TEST 4–10° (never seen)")
ax[0].set_xlabel("sun elevation above horizon (degrees)")
ax[0].set_ylabel("number of crops")
ax[0].set_title("Sun height: test is lower than anything in training")
ax[0].legend()

# roll: arrows
for k, (name, angs, col) in enumerate([("train / val: always 0°", [0], "tab:blue"),
                                       ("test: uniform 0–360°", np.arange(0, 360, 15), "tab:red")]):
    pass
th = np.deg2rad(np.arange(0, 360, 15))
ax[1].set_aspect("equal")
ax[1].quiver(np.zeros_like(th), np.zeros_like(th), np.sin(th), np.cos(th),
             angles="xy", scale_units="xy", scale=1, color="tab:red", alpha=.45, width=.006,
             label="TEST: any roll")
ax[1].quiver([0], [0], [0], [1], angles="xy", scale_units="xy", scale=1, color="tab:blue",
             width=.014, label="TRAIN / VAL: always 'up'")
ax[1].set_xlim(-1.3, 1.3)
ax[1].set_ylim(-1.3, 1.3)
ax[1].axis("off")
ax[1].set_title("Camera roll (where 'up' points)")
ax[1].legend(loc="lower center", ncol=1, fontsize=9)

# brightness spread of black pixels vs sun
s = np.arange(0, len(X), 12)
xs = normalize(np.asarray(X[s], np.float32))
black = (quantize(xs) == 0).mean((1, 2)) * 100
ax[2].scatter(el[s], black, s=6, alpha=.4)
bins2 = np.arange(10, 31, 2.5)
m = [np.median(black[(el[s] >= a) & (el[s] < a + 2.5)]) for a in bins2[:-1]]
ax[2].plot(bins2[:-1] + 1.25, m, "r-o", label="median")
ax[2].set_xlabel("sun elevation (degrees)")
ax[2].set_ylabel("pure-black pixels (%)")
ax[2].set_title("Lower sun = more shadow\n(test would be further left)")
ax[2].set_xlim(3, 31)
ax[2].legend()
fig.tight_layout()
fig.savefig(root / "figures" / "sun_shift.png", dpi=65)
print("saved figures/sun_shift.png")
