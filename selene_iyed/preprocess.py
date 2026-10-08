"""Float radiance -> uint8, the only input type Akida v1 accepts.

Use the SAME function for training, PTQ/QAT calibration samples and Akida
inference, so the model never sees a different input than the chip does.

    python preprocess.py     # compare linear vs gamma -> figures/gamma.png
"""
import numpy as np

GAMMA = 0.5  # step 3: < 1 lifts dark tones -> more grey levels inside shadows


def normalize(x, pct=99.0):
    """Steps 1-2: divide each crop by its own `pct` percentile, clip to [0, 1]."""
    x = np.asarray(x, dtype=np.float32)
    p = np.percentile(x, pct, axis=(-2, -1), keepdims=True)
    p = np.maximum(p, 1e-6)  # guard against an all-black crop
    return np.clip(x / p, 0.0, 1.0)


def quantize(x01, gamma=GAMMA):
    """Steps 3-4: gamma, then scale to 0..255 and round to uint8."""
    if gamma != 1.0:
        x01 = x01 ** gamma
    return np.round(x01 * 255.0).astype(np.uint8)


def to_uint8(x, pct=99.0, gamma=GAMMA):
    """Per-crop percentile normalisation, gamma, then quantise to 0..255.

    x: (..., H, W) float array (one crop or a batch of crops).
    1. divide each crop by its own `pct` percentile  -> brightness-independent
    2. clip to [0, 1]                                 -> the brightest ~1% saturate
    3. ** gamma                                       -> spread the dark tones out
    4. scale to [0, 255] and round                    -> uint8
    gamma=1.0 gives the plain linear mapping.
    Training augmentations that change contrast go BETWEEN normalize and quantize.
    """
    return quantize(normalize(x, pct), gamma)


def to_uint8_batched(X, pct=99.0, gamma=GAMMA, batch=512):
    """Same as to_uint8, in chunks, so the 780 MB train array fits in memory."""
    out = np.empty(X.shape, dtype=np.uint8)
    for i in range(0, len(X), batch):
        out[i:i + batch] = to_uint8(X[i:i + batch], pct, gamma)
    return out


def _compare():
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    root = Path(__file__).parent
    X = np.load(root / "train" / "X.npy", mmap_mode="r")
    idx = pd.read_csv(root / "train" / "index.csv")

    # numbers: how many grey levels do the shadows get?
    lowsun = np.where(idx.sun_elevation_deg < 12)[0][::10][:200]
    xs = np.asarray(X[lowsun], np.float32)
    p = np.percentile(xs, 99, axis=(1, 2), keepdims=True)
    shadow = (xs / p) < 0.05  # darkest tones of each crop
    lin, gam = to_uint8(xs, gamma=1.0), to_uint8(xs)
    print(f"low-sun crops (sun < 12 deg): {len(lowsun)}")
    print(f"grey levels inside shadows: linear {len(np.unique(lin[shadow]))}, "
          f"gamma {GAMMA}: {len(np.unique(gam[shadow]))}")
    print(f"pure black pixels: linear {(lin == 0).mean():.2%}, gamma {(gam == 0).mean():.2%}")

    # picture: the darkest low-sun crop
    i = lowsun[np.argmax((lin == 0).mean((1, 2)))]
    raw = np.asarray(X[i], np.float32)
    fig, axes = plt.subplots(2, 2, figsize=(10, 10),
                             gridspec_kw={"height_ratios": [3, 1]})
    for col, (name, img) in enumerate([("linear (before)", to_uint8(raw, gamma=1.0)),
                                       (f"gamma {GAMMA} (step 3)", to_uint8(raw))]):
        axes[0, col].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(f"{name}\nsun {idx.sun_elevation_deg[i]:.1f} deg, "
                               f"black pixels {(img == 0).mean():.1%}")
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])
        axes[1, col].hist(img.ravel(), bins=256, range=(0, 256), log=True)
        axes[1, col].set_title("pixel values 0..255")
    fig.tight_layout()
    (root / "figures").mkdir(exist_ok=True)
    fig.savefig(root / "figures" / "gamma.png", dpi=70)
    print("saved figures/gamma.png")


if __name__ == "__main__":
    _compare()
