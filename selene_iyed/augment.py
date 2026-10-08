"""Data augmentation: image and 16x16 label grid always change TOGETHER.

Step 1: random rotation (0-360 deg)  -- website hint #1 "The Moon has no preferred 'up'"
Step 2: random left-right flip       -- mirrors shadow direction too
Step 4: random contrast / "lower sun" -- test sun is 4-10 deg, train only 10-30 deg

Order in the pipeline (make_sample does all of it):
    raw float crop -> flip -> rotate -> normalize -> contrast -> quantize (gamma, uint8)

    python augment.py        # self-test + figures/augment_*.png
"""
import numpy as np
from scipy.ndimage import map_coordinates

from preprocess import normalize, quantize

IMG = 256           # crop size in pixels
GRID = 16           # label grid size
CELL = IMG // GRID  # 16 px per label cell


def _source_coords(angle_deg, size=IMG):
    """For every output pixel, where to read it from in the original crop.

    Rotation is about the crop centre, counter-clockwise as displayed
    (same direction as np.rot90).
    """
    c = (size - 1) / 2.0
    t = np.deg2rad(angle_deg)
    rr, cc = np.mgrid[0:size, 0:size].astype(np.float64)
    dr, dc = rr - c, cc - c
    # inverse rotation: output pixel -> input pixel
    src_r = c + np.cos(t) * dr + np.sin(t) * dc
    src_c = c - np.sin(t) * dr + np.cos(t) * dc
    # snap tiny float errors so 90/180/270 deg are exact pixel copies
    return np.round(src_r, 6), np.round(src_c, 6)


def rotate(img, y, valid, angle_deg):
    """Rotate one crop and its labels by the same angle.

    img   (256, 256) float  -- raw radiance crop
    y     (16, 16) uint8    -- 1 = landable
    valid (16, 16) uint8    -- 0 = ignore cell
    returns rotated (img, y, valid)

    Corners that rotate in from outside the crop have no real ground truth:
    the image there is filled by mirroring (no fake black edges that look
    like shadow) and those label cells are marked valid = 0.
    """
    src_r, src_c = _source_coords(angle_deg)
    coords = np.stack([src_r, src_c])

    img_rot = map_coordinates(np.asarray(img, np.float32), coords,
                              order=1, mode="mirror")

    # labels: blow the 16x16 grid up to pixels, rotate with nearest-neighbour,
    # then shrink back by majority vote inside each new cell
    y_px = np.kron(np.asarray(y, np.float32), np.ones((CELL, CELL), np.float32))
    v_px = np.kron(np.asarray(valid, np.float32), np.ones((CELL, CELL), np.float32))
    y_rot_px = map_coordinates(y_px, coords, order=0, mode="nearest")
    v_rot_px = map_coordinates(v_px, coords, order=0, mode="nearest")
    inside = ((src_r >= -0.5) & (src_r <= IMG - 0.5) &
              (src_c >= -0.5) & (src_c <= IMG - 0.5)).astype(np.float32)

    def cells(a):
        return a.reshape(GRID, CELL, GRID, CELL).mean(axis=(1, 3))

    y_rot = (cells(y_rot_px) >= 0.5).astype(np.uint8)
    # a cell counts only if ALL of its pixels came from real, valid ground
    valid_rot = ((cells(inside) == 1.0) & (cells(v_rot_px) == 1.0)).astype(np.uint8)
    return img_rot, y_rot, valid_rot


def random_rotate(img, y, valid, rng):
    return rotate(img, y, valid, rng.uniform(0.0, 360.0))


def flip(img, y, valid, horizontal=True):
    """Mirror image and labels together. Exact: no cells are lost."""
    f = np.fliplr if horizontal else np.flipud
    return f(img).copy(), f(y).copy(), f(valid).copy()


def random_flip(img, y, valid, rng):
    """50% chance left-right mirror. (Up-down is not needed on top:
    up-down = left-right + 180 deg rotation, which random_rotate covers.)"""
    if rng.random() < 0.5:
        img, y, valid = flip(img, y, valid, horizontal=True)
    return img, y, valid


def contrast(x01, gamma=1.0, black=0.0):
    """Change contrast on a NORMALISED [0, 1] crop (so normalisation can't undo it).

    gamma > 1 : darker dark tones, harsher light/shadow contrast (low-sun look)
    gamma < 1 : flatter, softer contrast
    black     : everything below this value becomes pure black
                -> shadows grow, like a lower sun casting longer shadows
    gamma=1, black=0 changes nothing. Labels are never touched: lighting does
    not change the terrain, so landable stays landable.
    """
    if black > 0:
        x01 = np.clip((x01 - black) / (1.0 - black), 0.0, 1.0)
    if gamma != 1.0:
        x01 = x01 ** gamma
    return x01


def random_contrast(x01, rng, p=0.5):
    """With probability p: random gamma 0.7-2.0 (log-uniform) and black point 0-0.10.

    Ranges are measured, not guessed: on train, black point 0.02-0.10 lifts the
    pure-black share of a 10-12 deg crop from 1.2% to 3-6.5%, i.e. towards what
    the 1.5-2.5x longer shadows of a 4-7 deg sun should give. Half the crops
    stay clean so the model still sees real images.
    """
    if rng.random() >= p:
        return x01
    g = float(np.exp(rng.uniform(np.log(0.7), np.log(2.0))))
    b = rng.uniform(0.0, 0.10)
    return contrast(x01, g, b)


def random_augment(img, y, valid, rng):
    """Geometric augmentations, in order: flip -> rotate (on the raw float crop)."""
    img, y, valid = random_flip(img, y, valid, rng)
    return random_rotate(img, y, valid, rng)


def make_sample(raw, y, valid, rng=None):
    """Raw float crop -> (uint8 network input, labels, valid mask).

    rng=None : no augmentation (validation, PTQ calibration, Akida inference)
    rng given: flip -> rotate -> normalize -> contrast -> quantize (training)
    Both paths end in the same quantize(), so train and chip inputs match.
    """
    raw = np.asarray(raw, np.float32)
    if rng is None:
        return quantize(normalize(raw)), y, valid
    raw, y, valid = random_augment(raw, y, valid, rng)
    x01 = random_contrast(normalize(raw), rng)
    return quantize(x01), y, valid


# ------------------------------------------------- v2: rotation inside the full frame
# Idea from Ahmed (team repo, branch "ahmed", preprocess/rotation): rotating a lone 256 crop
# leaves empty corners (~20 % of label cells lost). Rotating inside the stitched 512x512 frame
# instead fills every output pixel with real ground, so no cell is lost to corners.
FRAME = 2 * IMG     # 512
FGRID = 2 * GRID    # 32 label cells across a frame


def stitch_frame(quads):
    """4 crops in quadrant order (0 TL, 1 TR, 2 BL, 3 BR) -> one frame. Works for images
    (4, 256, 256) and label grids (4, 16, 16)."""
    q = np.asarray(quads)
    return np.block([[q[0], q[1]], [q[2], q[3]]])


def rotate_in_frame(frame, y_frame, v_frame, quadrant, angle_deg, rule="soft75"):
    """Cut a 256x256 crop rotated by angle_deg out of a 512x512 frame, near quadrant's own
    position, moved inward just enough that every pixel lies inside the frame.

    frame (512, 512) float, y_frame / v_frame (32, 32) uint8 (stitched label / valid grids).
    rule: how a rotated cell gets its label from the original cells it overlaps
      "strict"  valid only if ALL its area has one label
      "soft75"  valid if >= 75 % agrees, label = majority (Ahmed: keeps more cells, same AUC)
      "majority" every cell valid, label = majority (keeps all cells, noisier borders)
    angle 0 returns exactly the original crop and labels.
    """
    t = np.deg2rad(angle_deg)
    c, s = np.cos(t), np.sin(t)
    half = (IMG - 1) / 2.0                                   # 127.5
    margin = half * (abs(c) + abs(s))                        # rotated crop's half extent
    rq, cq = divmod(int(quadrant), 2)
    cy = np.clip(half + IMG * rq, margin, FRAME - 1 - margin)
    cx = np.clip(half + IMG * cq, margin, FRAME - 1 - margin)

    rr, cc = np.mgrid[0:IMG, 0:IMG].astype(np.float64)
    dr, dc = rr - half, cc - half
    src_r = np.round(cy + c * dr + s * dc, 6)                # same convention as rotate()
    src_c = np.round(cx - s * dr + c * dc, 6)
    coords = np.stack([src_r, src_c])

    img = map_coordinates(np.asarray(frame, np.float32), coords, order=1, mode="nearest")
    ones = np.ones((CELL, CELL), np.float32)
    y_px = map_coordinates(np.kron(np.asarray(y_frame, np.float32), ones), coords, order=0, mode="nearest")
    v_px = map_coordinates(np.kron(np.asarray(v_frame, np.float32), ones), coords, order=0, mode="nearest")

    def cells(a):
        return a.reshape(GRID, CELL, GRID, CELL).mean(axis=(1, 3))

    frac, vfrac = cells(y_px), cells(v_px)
    agree = {"strict": 1.0, "soft75": 0.75, "majority": 0.5}[rule]
    sure = (frac >= agree - 1e-9) | (frac <= 1.0 - agree + 1e-9)
    y = (frac >= 0.5).astype(np.uint8)
    valid = (sure & (vfrac == 1.0)).astype(np.uint8)
    return img, y, valid


def make_sample_v2(frame, y_frame, v_frame, quadrant, rng, rule="soft75",
                   contrast_p=0.3, gamma=None):
    """v2 training sample from a (possibly relit) float frame:
    rotate inside the frame -> flip -> normalize -> mild contrast -> quantize (gamma, uint8)."""
    img, y, v = rotate_in_frame(frame, y_frame, v_frame, quadrant, rng.uniform(0, 360), rule)
    img, y, v = random_flip(img, y, v, rng)
    x01 = random_contrast(normalize(img), rng, p=contrast_p)
    q = quantize(x01) if gamma is None else quantize(x01, gamma)
    return q, y, v


# ------------------------------------------------------------------ self-test
def _self_test():
    rng = np.random.default_rng(0)
    img = rng.random((IMG, IMG)).astype(np.float32)
    y = rng.integers(0, 2, (GRID, GRID)).astype(np.uint8)
    valid = np.ones((GRID, GRID), np.uint8)

    # 1. 0 / 360 deg change nothing
    for a in (0, 360):
        i2, y2, v2 = rotate(img, y, valid, a)
        assert np.allclose(i2, img, atol=1e-5) and (y2 == y).all() and v2.all(), a

    # 2. 90/180/270 deg must equal np.rot90 exactly, for image AND labels
    for k in (1, 2, 3):
        i2, y2, v2 = rotate(img, y, valid, 90 * k)
        assert np.allclose(i2, np.rot90(img, k), atol=1e-5), f"image {90*k}"
        assert (y2 == np.rot90(y, k)).all(), f"labels {90*k}"
        assert v2.all(), f"valid {90*k}"

    # 3. labels stay glued to the image at any angle:
    #    make an image that IS the label map, rotate both, compare per cell
    img_lab = np.kron(y.astype(np.float32), np.ones((CELL, CELL), np.float32))
    worst_invalid = 0.0
    for a in rng.uniform(0, 360, 50):
        i2, y2, v2 = rotate(img_lab, y, valid, a)
        frac = i2.reshape(GRID, CELL, GRID, CELL).mean((1, 3))
        # cells split ~50/50 between two old cells can tip either way; skip them
        clear = (v2 == 1) & (np.abs(frac - 0.5) > 0.1)
        agree = ((frac >= 0.5) == y2)[clear].mean()
        assert agree == 1.0, (a, agree)
        worst_invalid = max(worst_invalid, 1 - v2.mean())
    # 4. flips mirror image and labels identically, and twice = no change
    for h in (True, False):
        i2, y2, v2 = flip(img_lab, y, valid, horizontal=h)
        assert ((i2.reshape(GRID, CELL, GRID, CELL).mean((1, 3)) >= 0.5) == y2).all()
        assert v2.all()
        i3, y3, _ = flip(i2, y2, v2, horizontal=h)
        assert np.array_equal(i3, img_lab) and np.array_equal(y3, y)

    # 5. contrast: identity at defaults, stays in [0, 1], more black with black point
    x01 = rng.random((IMG, IMG)).astype(np.float32)
    assert np.array_equal(contrast(x01), x01)
    for g, b in [(0.7, 0.0), (2.0, 0.1), (1.3, 0.05)]:
        c = contrast(x01, g, b)
        assert c.min() >= 0 and c.max() <= 1
    assert (contrast(x01, 1.0, 0.1) == 0).mean() > (x01 == 0).mean()

    # 6. make_sample: uint8 out, no-aug path == to_uint8, labels untouched by contrast
    from preprocess import to_uint8
    u, y2, v2 = make_sample(img, y, valid)
    assert u.dtype == np.uint8 and np.array_equal(u, to_uint8(img)) and (y2 == y).all()
    u, y2, v2 = make_sample(img, y, valid, rng)
    assert u.dtype == np.uint8 and u.shape == (IMG, IMG) and y2.shape == (GRID, GRID)

    # 7. v2 rotation inside the frame
    fr_img = rng.random((FRAME, FRAME)).astype(np.float32)
    fy = rng.integers(0, 2, (FGRID, FGRID)).astype(np.uint8)
    fv = np.ones((FGRID, FGRID), np.uint8)
    quads_img = [fr_img[:IMG, :IMG], fr_img[:IMG, IMG:], fr_img[IMG:, :IMG], fr_img[IMG:, IMG:]]
    quads_y = [fy[:GRID, :GRID], fy[:GRID, GRID:], fy[GRID:, :GRID], fy[GRID:, GRID:]]
    assert np.array_equal(stitch_frame(quads_img), fr_img) and np.array_equal(stitch_frame(quads_y), fy)
    for q in range(4):
        for k in range(4):   # 0/90/180/270 deg: centre needs no shift -> exact rot90 of the crop
            i2, y2, v2 = rotate_in_frame(fr_img, fy, fv, q, 90 * k)
            assert np.allclose(i2, np.rot90(quads_img[q], k), atol=1e-5), (q, k)
            assert np.array_equal(y2, np.rot90(quads_y[q], k)) and v2.all(), (q, k)
    fr_lab = np.kron(fy.astype(np.float32), np.ones((CELL, CELL), np.float32))
    lost = []
    for a in rng.uniform(0, 360, 50):
        for rule in ("strict", "soft75"):
            i2, y2, v2 = rotate_in_frame(fr_lab, fy, fv, int(rng.integers(4)), a, rule)
            frac = i2.reshape(GRID, CELL, GRID, CELL).mean((1, 3))
            sure = (v2 == 1) & (np.abs(frac - 0.5) > 0.1)
            assert ((frac >= 0.5) == y2)[sure].all(), (a, rule)
            if rule == "soft75":
                lost.append(1 - v2.mean())
    print(f"v2 frame rotation OK | cells lost (random labels, worst case): {np.mean(lost):.1%}")

    i2, y2, v2 = rotate(img_lab, y, valid, 45)
    print(f"self-test OK | invalid corner cells: 45 deg {1 - v2.mean():.1%}, "
          f"worst of 50 random {worst_invalid:.1%}")


def _figure(split="val", n_angles=4):
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from preprocess import to_uint8

    root = Path(__file__).parent
    X = np.load(root / split / "X.npy", mmap_mode="r")
    Y = np.load(root / split / "y.npy", mmap_mode="r")
    V = np.load(root / split / "valid.npy", mmap_mode="r")
    i = 1453  # crop with one big crater: easy to follow by eye
    angles = [0, 30, 90, 135, 250][:n_angles + 1]

    fig, axes = plt.subplots(1, len(angles), figsize=(4 * len(angles), 4.4))
    for a, ang in zip(axes, angles):
        im, yy, vv = rotate(np.asarray(X[i], np.float32), Y[i], V[i], ang)
        a.imshow(to_uint8(im), cmap="gray", vmin=0, vmax=255)
        ov = np.zeros((GRID, GRID, 4))
        ov[(yy == 1) & (vv == 1)] = [0, 1, 0, 0.35]
        ov[(yy == 0) & (vv == 1)] = [1, 0, 0, 0.35]
        ov[vv == 0] = [0, 0, 1, 0.55]
        a.imshow(ov, extent=(0, IMG, IMG, 0), interpolation="nearest")
        a.set_title(f"{ang} deg   ignored cells {1 - vv.mean():.0%}")
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("rotation: image + labels turn together "
                 "(green landable, red not, blue = ignored corner)")
    fig.tight_layout()
    (root / "figures").mkdir(exist_ok=True)
    fig.savefig(root / "figures" / "augment_rotation.png", dpi=70)
    print("saved figures/augment_rotation.png")

    # flips
    img0 = np.asarray(X[i], np.float32)
    versions = [("original", (img0, Y[i], V[i])),
                ("left-right flip", flip(img0, Y[i], V[i], True)),
                ("up-down flip", flip(img0, Y[i], V[i], False))]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for a, (name, (im, yy, vv)) in zip(axes, versions):
        a.imshow(to_uint8(im), cmap="gray", vmin=0, vmax=255)
        ov = np.zeros((GRID, GRID, 4))
        ov[yy == 1] = [0, 1, 0, 0.35]
        ov[yy == 0] = [1, 0, 0, 0.35]
        a.imshow(ov, extent=(0, IMG, IMG, 0), interpolation="nearest")
        a.set_title(name)
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("flip: image + labels mirror together (no cells lost)")
    fig.tight_layout()
    fig.savefig(root / "figures" / "augment_flip.png", dpi=70)
    print("saved figures/augment_flip.png")

    # contrast / lower sun
    x01 = normalize(img0)
    settings = [("original", 1.0, 0.0), ("soft (gamma 0.7)", 0.7, 0.0),
                ("harsh (gamma 2.0)", 2.0, 0.0), ("longer shadows (black 0.10)", 1.0, 0.10),
                ("both (gamma 2.0, black 0.10)", 2.0, 0.10)]
    fig, axes = plt.subplots(1, len(settings), figsize=(4 * len(settings), 4.4))
    for a, (name, g, b) in zip(axes, settings):
        u = quantize(contrast(x01, g, b))
        a.imshow(u, cmap="gray", vmin=0, vmax=255)
        a.set_title(f"{name}\nblack pixels {(u == 0).mean():.1%}")
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("contrast / lower-sun augmentation (labels unchanged)")
    fig.tight_layout()
    fig.savefig(root / "figures" / "augment_contrast.png", dpi=70)
    print("saved figures/augment_contrast.png")

    # everything together: 6 random training versions of the same crop
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 6, figsize=(24, 4.4))
    for a in axes:
        u, yy, vv = make_sample(img0, Y[i], V[i], rng)
        a.imshow(u, cmap="gray", vmin=0, vmax=255)
        ov = np.zeros((GRID, GRID, 4))
        ov[(yy == 1) & (vv == 1)] = [0, 1, 0, 0.3]
        ov[(yy == 0) & (vv == 1)] = [1, 0, 0, 0.3]
        ov[vv == 0] = [0, 0, 1, 0.5]
        a.imshow(ov, extent=(0, IMG, IMG, 0), interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("what training sees: one crop, 6 random versions (flip + rotate + contrast)")
    fig.tight_layout()
    fig.savefig(root / "figures" / "augment_all.png", dpi=70)
    print("saved figures/augment_all.png")


if __name__ == "__main__":
    _self_test()
    _figure()
