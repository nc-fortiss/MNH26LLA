"""Figure for docs/4_augmentation.md: one training crop through every augmentation step.

    bash setup/cpu_run.sh python analysis/augmentation_ladder.py     (laptop: CPU only)

Row 1, camera heading: original | crop rotation (each crop rotated on its own) | frame rotation
(cut from the rotated frame, preprocess/rotation/). Row 2, sun elevation (source sun -> 4 deg): sun shading | physics
relighting | both combined (relit frame, then frame-based rotation) = the step-3 training input.
Writes docs/figures/17_augmentation_ladder.png.
"""
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))                                # repo root: preprocess/

import tensorflow as tf

if os.environ.get("LANDING_CPU_ONLY"):
    tf.config.set_visible_devices([], "GPU")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from landing import data  # noqa: E402
from landing.config import DATA_DIR  # noqa: E402
from landing.preprocess import to_uint8  # noqa: E402
from landing.relight import RelightParams, relight_frame, split_crops, stitch  # noqa: E402
from preprocess.rotation import rotate as frame_rot  # noqa: E402

ANGLE, E2 = 35.0, 4.0
train = data.load("train", limit=600)
i = int(np.argmin(np.abs(train["sun"] - 27)))                      # a high-sun crop shows the change best
f, q, sun = i // 4, i % 4, float(train["sun"][i])
X = np.load(DATA_DIR / "train" / "X.npy", mmap_mode="r")
meta = pd.read_csv(DATA_DIR / "train" / "index.csv").iloc[4 * f]
clear, valid = np.load(DATA_DIR / "train" / "clear.npy"), np.load(DATA_DIR / "train" / "valid.npy")
frame, clear_g, valid_g = stitch(X[4 * f:4 * f + 4]), stitch(clear[4 * f:4 * f + 4]), stitch(valid[4 * f:4 * f + 4])
t = data.pack_target(train["y"], train["valid"])[i]


def frame_cut(img):
    """Frame rotation (preprocess/rotation, Type B): rotated by ANGLE, cut from inside the frame, soft75 labels."""
    c = frame_rot.clamp_center(q, ANGLE)
    crop, lab = frame_rot.from_frame_rules(img, clear_g, valid_g, ANGLE, c, False, {"soft75": frame_rot.SOFT})
    y, v = lab["soft75"]
    return to_uint8(crop[None])[0][..., None], np.stack([y, v], -1).astype(np.float32)


relit = relight_frame(frame, meta, E2, RelightParams())[0]           # final defaults, no randomization
cm = ListedColormap(["#eb6834", "#2a78d6"])


def show(ax, img, tt=None, title="", alpha=0.35):
    ax.imshow(np.asarray(img)[..., 0], cmap="gray", vmin=0, vmax=255)
    if tt is not None:
        tt = np.asarray(tt)
        lab = np.ma.masked_where(np.kron(tt[..., 1], np.ones((16, 16))) == 0, np.kron(tt[..., 0], np.ones((16, 16))))
        ax.imshow(lab, cmap=cm, vmin=0, vmax=1, alpha=alpha)
    ax.set_title(title, fontsize=10, loc="left")
    ax.axis("off")


fig, ax = plt.subplots(2, 3, figsize=(13.5, 9.6), layout="constrained")
show(ax[0, 0], train["x"][i], t, f"step 0 · original, sun {sun:.0f}°\nblue landable, orange hazard")
xr, tr = data.rotate(train["x"][i], t, math.radians(ANGLE))
show(ax[0, 1], xr, tr, f"step 1 · crop rotation {ANGLE:.0f}°\nrotated on its own: black corners, their cells masked")
xf, tf_ = frame_cut(frame)
show(ax[0, 2], xf, tf_, f"step 1 · frame rotation {ANGLE:.0f}°\ncut from the rotated frame: no corners;\nsplit cells masked (75 % rule)")
show(ax[1, 0], data.low_sun(train["x"][i], sun, E2), None,
     f"step 2 · sun shading {sun:.0f}° → {E2:.0f}°\nmore contrast, but no new cast shadows")
show(ax[1, 1], to_uint8(split_crops(relit))[q][..., None], None,
     f"step 2 · physics relighting {sun:.0f}° → {E2:.0f}°\nrelief recovered, long cast shadows")
xc, tc = frame_cut(relit)
show(ax[1, 2], xc, tc, f"step 3 · relit frame + frame rotation ({E2:.0f}°, {ANGLE:.0f}°)\nphysical shadows, any direction, no corners", alpha=0.2)
fig.suptitle("The augmentation steps on one training crop: camera heading (top), sun elevation (bottom)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
out = ROOT.parent / "docs" / "figures" / "17_augmentation_ladder.png"
fig.savefig(out, dpi=90)
print("saved", out)
