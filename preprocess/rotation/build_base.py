"""Base dataset: every training crop at 0, 90, 180 and 270 degrees (Type A, exact).

    python -m preprocess.rotation.build_base            # from the MNH26LLA folder

Writes <rotation>/base/train/{x,y,valid}.npy with 4 x 5972 crops, row k*5972 + i = crop i rotated
by 90*k degrees, and base/val/ (normalised, never rotated). Train-ready on its own:
    LANDING_CACHE=/work/.cache/landing/rotation/base python train.py --augment none
"""
import time

import numpy as np

from . import rotate
from ._common import BASE_DIR, DATA_DIR, open_out, to_uint8, write_meta
from .frames import CROP

ROTATIONS = 4
CHUNK = 256


def build_val():
    src, out = DATA_DIR / "val", BASE_DIR / "val"
    X = np.load(src / "X.npy", mmap_mode="r")
    x = open_out(out / "x.npy", len(X), CROP)
    for s in range(0, len(X), CHUNK):
        x[s:s + CHUNK] = to_uint8(np.asarray(X[s:s + CHUNK]))
    x.flush()
    for name in ("y", "valid"):
        np.save(out / f"{name}.npy", np.load(src / f"{name}.npy"))
    return len(X)


def build_train():
    src, out = DATA_DIR / "train", BASE_DIR / "train"
    X = np.load(src / "X.npy", mmap_mode="r")
    clear, valid = np.load(src / "clear.npy"), np.load(src / "valid.npy")
    n = len(X)
    x = open_out(out / "x.npy", ROTATIONS * n, CROP)
    y_out = np.empty((ROTATIONS * n, *clear.shape[1:]), np.uint8)
    v_out = np.empty_like(y_out)
    t0 = time.time()
    for s in range(0, n, CHUNK):
        # normalise first, then rotate: the 99th percentile is unchanged by rearranging pixels
        crops = to_uint8(np.asarray(X[s:s + CHUNK]))
        for j, crop in enumerate(crops):
            i = s + j
            for k in range(ROTATIONS):
                x[k * n + i], y_out[k * n + i], v_out[k * n + i] = rotate.exact(crop, clear[i], valid[i], k, flip=False)
        print(f"  {min(s + CHUNK, n)}/{n} crops, {time.time() - t0:.0f}s")
    x.flush()
    np.save(out / "y.npy", y_out)
    np.save(out / "valid.npy", v_out)
    return n, y_out, v_out


def main():
    print(f"source: {DATA_DIR}\nout:    {BASE_DIR}")
    n_val = build_val()
    n, y, v = build_train()
    write_meta(BASE_DIR / "meta.json", {
        "what": "base: Type A rotations 0/90/180/270 of every train crop; val unrotated",
        "source": str(DATA_DIR), "rotations_deg": [0, 90, 180, 270], "original_crops": n,
        "train_crops": int(len(y)), "row_order": "k*original_crops + i = crop i rotated by 90*k degrees",
        "val_crops": n_val, "landable_share": float(y[v > 0].mean()), "valid_share": float(v.mean()),
    })


if __name__ == "__main__":
    main()
