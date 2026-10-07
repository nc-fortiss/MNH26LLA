"""Sanity checks + figure for the rotation and low-sun shading augmentations in landing/data.py.

    python analysis/check_augment.py        (akida-gpu env, after prepare_data.py)

Check 1: paint each label cell into the image, rotate image and labels separately, and test that
         they still agree. A wrong rotation direction or centre would drop agreement to ~50 %.
Writes docs/figures/06_rotation_lowsun.png.
"""
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from landing import data

train = data.load("train", limit=600)
t = data.pack_target(train["y"], train["valid"])

# ---- check 1: image and labels rotate together -----------------------------------------
agree, invalid = [], []
for i, ang in zip(range(0, 600, 50), np.linspace(0.3, 6.0, 12)):
    painted = (np.kron(train["y"][i], np.ones((16, 16))) * 255).astype(np.uint8)[..., None]
    xr, tr = (np.asarray(v) for v in data.rotate(painted, t[i], ang))
    cell_mean = xr[..., 0].reshape(16, 16, 16, 16).mean(axis=(1, 3))      # average each 16x16 block
    v = tr[..., 1] > 0
    agree.append(((cell_mean > 127) == (tr[..., 0] > 0.5))[v].mean())
    invalid.append(1 - v.mean())
print(f"check 1: rotated image vs rotated labels agree on {np.mean(agree):.1%} of valid cells "
      f"(min {np.min(agree):.1%}); invalid corner cells {np.mean(invalid):.1%} on average")

# ---- figure -------------------------------------------------------------------------------
i = int(np.argmin(np.abs(train["sun"] - 27)))                      # a high-sun crop shows B best
x, sun = train["x"][i], float(train["sun"][i])
ang = math.radians(35)
cm = ListedColormap(["#eb6834", "#2a78d6"])


def show(ax, img, tt=None, title=""):
    ax.imshow(np.asarray(img)[..., 0], cmap="gray", vmin=0, vmax=255)
    if tt is not None:
        tt = np.asarray(tt)
        lab = np.ma.masked_where(np.kron(tt[..., 1], np.ones((16, 16))) == 0, np.kron(tt[..., 0], np.ones((16, 16))))
        ax.imshow(lab, cmap=cm, vmin=0, vmax=1, alpha=0.35)
    ax.set_title(title, fontsize=10); ax.axis("off")


fig, ax = plt.subplots(2, 4, figsize=(16, 8.6), layout="constrained")
show(ax[0, 0], x, t[i], f"original, sun {sun:.0f}° (labels on top)")
xr, tr = data.rotate(x, t[i], ang)
show(ax[0, 1], xr, tr, "rotation 35° (corner cells invalid = no colour)")
xl = data.low_sun(x, sun, 7.0)
show(ax[0, 2], xl, None, "low-sun shading, 27° → 7°")
xlr, tlr = data.rotate(xl, t[i], ang)
show(ax[0, 3], xlr, tlr, "low-sun shading + rotation (training input)")
for k, e2 in enumerate((20, 10, 7, 4)):
    show(ax[1, k], data.low_sun(x, sun, float(e2)), None,
         f"low-sun shading {sun:.0f}° → {e2}°  (shading ×{math.tan(math.radians(sun)) / math.tan(math.radians(e2)):.1f})")
fig.suptitle("Rotation and low-sun shading augmentations (first-order shading only; cast shadows come from relighting)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
out = Path(__file__).resolve().parent.parent / "docs" / "figures" / "06_rotation_lowsun.png"
fig.savefig(out, dpi=90)
print("saved", out)
