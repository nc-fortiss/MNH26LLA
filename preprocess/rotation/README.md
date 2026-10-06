# Rotation augmentation

Rotates the training images so the model sees light coming from every direction, without ever
inventing pixels or guessing labels.

## Why: light has a direction and a height

| part of the lighting | what it changes in the image | training data | test data |
|---|---|---|---|
| **direction** (sun azimuth) | which side of a slope is bright, which way shadows point | only from the **left or right** | from **any** direction (random camera roll) |
| **height** (sun elevation) | how long shadows are, how strong the contrast is | 10–30° | 4–10° (lower, darker) |

Rotating an image is the same as rotating the camera. The terrain, the sun and every shadow stay
physically correct; only the side the light comes from in the picture changes. The model can't
tell "camera turned" from "sun moved around the horizon", so **rotation fixes the direction
problem.**

Rotation does **not** change shadow length or contrast, so it does **not** fix the height problem.
That needs other tools (e.g. contrast relighting) and is not part of this module.

## Two types of rotation

**Type A: 90° steps on the original crop.** Exact: a square turned by 90° is still the same
square, and the 16×16 label cells land exactly on new cell positions. Nothing is invented,
nothing is guessed. Only 4 light directions.

```
┌────────┐   90°   ┌────────┐
│ ▲      │  ───►   │      ◄ │    same pixels, same labels, new orientation
└────────┘         └────────┘
```

**Type B: any angle, cut from the full frame.** Rotating a lone 256×256 crop by e.g. 45° leaves
empty corners, which would look like fake black shadows. Instead:

1. Stitch the 4 crops of a frame back into the original 512×512 image (`frames.py`).
2. Rotate, and cut a 256×256 crop from inside the frame (`rotate.py`), as close to the original
   quadrant as the angle allows but always far enough from the edges that every pixel is real.

```
512 × 512 frame          crop rotated by θ,           every pixel is real:
┌───┬───┐                kept inside the frame         no black corners
│ 0 │ 1 │                ┌──────────┐
├───┼───┤      ──►       │   ╱╲     │      ──►       ┌──────┐
│ 2 │ 3 │                │  ╱  ╲    │                │  ✓   │
└───┴───┘                │  ╲  ╱    │                └──────┘
                         │   ╲╱     │
                         └──────────┘
```

## Labels at odd angles: the two rules

Labels exist only per 16×16-pixel cell. At odd angles, a rotated cell lies partly on several
original cells. If those disagree (one safe, one not), the true answer is unknown, because the
dataset has nothing finer than one label per cell. We **never guess**: such cells get
`valid = 0`, and the loss ignores them.

| rule | keep a rotated cell if… | Type B cells dropped | landable share of kept cells |
|---|---|---|---|
| **strict** | **all** of its area lies on original cells with the same label | 45.5% | 0.313 |
| **soft75** | **at least 75%** of its area agrees (it gets the majority label) | 18.0% | 0.378 |
| (original data) | | – | 0.401 |

Dropped cells sit on borders between safe and unsafe ground. Safe ground often comes in small
patches, so dropping borders removes safe cells more often than unsafe ones: the rules shift the
balance towards "unsafe". Strict guesses nothing but loses the most; soft75 keeps more of the
hard border cases at the price of a little guessing.

Even strict is not a mathematical guarantee: an original cell is "safe" when its *median*
clearance is ≥ 500 m, so part of a safe cell can be unsafe. Strict removes all disagreement
between cells, which is the part we can check.

## The three datasets

One **base**, and one **extension** that can be added to it under either rule. Both rules use
the **same** rotated images (same angles, positions, mirrors), so any difference in training
comes from the labelling rule alone.

| dataset | train crops | landable share (valid cells) | valid cells |
|---|---|---|---|
| `base` | 23,888 = 4 rotations × 5,972 | 0.401 | 100% |
| `base + strict` | 35,832 = base + 2 arbitrary-angle versions × 5,972 | 0.382 | 84.8% |
| `base + soft75` | 35,832 (same images as above) | 0.394 | 94.0% |

All three share the same, unrotated val set (1,544 crops). Val is never augmented.

## How to run

Setup (environment, `LANDING_DATA`, `LANDING_CACHE`): see [../README.md](../README.md). Run from
the `MNH26LLA` folder. Outputs go to `rotation/` next to your `LANDING_CACHE` folder, written
`<cache>` below (`/work/.cache/landing` in Docker, `~/.cache/landing` by default otherwise).

```bash
python -m preprocess.rotation.build_base                    # 1. base               (~20 s)
python -m preprocess.rotation.build_extension --versions 2  # 2. extension          (~15 s)
python -m preprocess.rotation.compose --rule strict         # 3. base + strict      (needs 1 and 2)
python -m preprocess.rotation.compose --rule soft75         #    base + soft75      (needs 1 and 2)
```

```
<cache>/rotation/
├── base/                     train-ready
├── ext_arbitrary/            images + strict/ and soft75/ labels; NOT train-ready on its own
└── combined/
    ├── base_strict/          train-ready
    └── base_soft75/          train-ready
```

Train on one (from `reference_pipeline/`; `train.py` is unchanged, and `--augment none` because
the rotations are already in the data):

```bash
LANDING_CACHE=<cache>/rotation/combined/base_soft75 python train.py --run-name rot_soft75 --augment none
```

**Memory:** `train.py` keeps several copies of the training set in memory. Loading a combined set
peaked at 7.5 GB, so give Docker at least 12 GB (Docker Desktop → Settings → Resources).

## Files

| file | what |
|---|---|
| `build_base.py` | **run**: builds `base/` |
| `build_extension.py` | **run**: builds `ext_arbitrary/` (images once, labels for both rules) |
| `compose.py` | **run**: appends the extension to the base under one rule → `combined/base_<rule>/` |
| `frames.py` | library: crops ↔ 512×512 frames (stitching only) |
| `rotate.py` | library: Type A (`exact`), Type B (`from_frame`, `from_frame_rules`), labelling rules |
| `_common.py` | library: paths and helpers shared with `relight/` |

## Other limits

- **Frame borders are used less at large angles.** At 45° the outer ~50 px of a frame can't be
  reached by Type B. The base covers every pixel.
- **Val can't show the benefit.** Val has the same light directions as training. A model trained
  with rotation may even score slightly lower on val while doing better on test (see the dataset
  README, section 5).
