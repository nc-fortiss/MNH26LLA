# 4 · Augmentation: generalizing over camera heading and sun elevation, step by step

> **Answers:** which augmentations we use, in which order they build on each other, what each step fixes and what it leaves open, and how the crop-wise and frame-based implementations relate.
> **Read if:** you train models, or need the story of our approach for the pitch. Measured effects: [6a_validation.md](6a_validation.md) on val and [6b_test.md](6b_test.md) on the hidden test (same step numbers). The relighting method in depth: [5_relighting.md](5_relighting.md).
> **Status:** 2026-10-08. Steps 0–3 implemented and trained; step 4 (albedo) implemented, training queued on the GPU server.

**Goal.** The training data covers a narrow slice of conditions: sun 10–30° above the horizon,
always from east or west, one camera heading. A lander meets far more: sun from grazing to high,
from any direction relative to the image, at any heading. We augment **generally** over these
variables, without targeting any particular operating condition.

**Principle** (details in [5_relighting.md](5_relighting.md), "Design principle"): parameters come
from physics and operations, not from imitating the dataset's renderer; where physics leaves a
choice open, we *randomize* over the plausible range; and a step is kept only if it makes the
**model** more robust in the general robustness evaluation ([6a_validation.md](6a_validation.md), section 1).

![the steps on one crop](figures/17_augmentation_ladder.png)

*Figure 1. One training crop through the steps. Top: camera heading (step 1, both rotation
methods). Bottom: sun elevation 27° → 4° (step 2, both lighting engines) and the combination
(step 3). [`analysis/augmentation_ladder.py`](../pipeline/analysis/augmentation_ladder.py)*

---

## The steps at a glance

| step | adds | fixes | still open |
|---|---|---|---|
| 0 | nothing | – (baseline) | shadows only ever run east–west; sun only 10–30° |
| 1 | **rotation**: 90° steps → crop rotation (any angle, online) → frame rotation (any angle, cut from the frame) | any camera heading and sun direction | sun elevation; crop rotation leaves black corners |
| 2 | **sun elevation 2–40°**: sun shading, or physics relighting | contrast and self-shadow at any sun; relighting also long cast shadows | relit crops still rotated on their own (corners) |
| 3 | **both on whole frames**: physics relighting, then frame rotation | physical shadows in any direction, no corners, careful labels | brightness changes that are not relief (albedo) |
| 4 | **albedo randomization** (training queued) | dark or bright ground that is not a slope or shadow | – |

Model size is not an augmentation; its effect is reported separately in [6a_validation.md](6a_validation.md) (appendix).

---

## 1. What the data gives us (measured)

| fact | number | consequence |
|---|---|---|
| Sun direction | azimuth 89–97° (morning) or 263–271° (evening), camera roll always 0° | shadows **always run along image rows**, to the left or right |
| Sun elevation | 10–30° | no grazing light, no high sun |
| Shadow share vs sun | median share of near-black pixels 0.2 % at 25–30°, 1.4 % at 15–20°, 2.7 % at 10–15° | extrapolating to 4° gives > 100 %: a physical model is needed, not curve fitting |
| Same ground, different light | 4,154 frame pairs share > 25 % of their ground, ~1,000 of them with > 10° sun difference | a built-in test of how lighting alone changes an image (used to validate relighting, [5_relighting.md](5_relighting.md) section 7) |
| Train and val ground | 1 of 386 val frames shares more than 1 % of its ground with a train frame, none more than 25 % | val scores are not inflated by terrain seen in training |

## 2. Why lighting matters so much (short version)

Sun elevation *e*, a slope *s* tilted along the sun direction, relief *h*
(derivation: [5_relighting.md](5_relighting.md), section 2):

| | 30° | 20° | 10° | 7° | 4° |
|---|---|---|---|---|---|
| shadow length L = h / tan *e* | 1.7 h | 2.7 h | 5.7 h | 8.1 h | 14.3 h |
| shadow of a 100 m rim | 3 px | 5 px | 10 px | 14 px | **24 px (1.5 label cells)** |
| brightness change per 1° of slope (∝ cot *e*) | ±3 % | ±5 % | ±10 % | ±14 % | **±25 %** |

1. **More contrast:** the same gentle relief looks up to 8× more contrasty at 4° than at 30°.
2. **Self-shadow meets the hazard threshold:** a slope facing away from the sun goes black once it
   is steeper than *e*. Below ~10° sun that is around the **7° hazard slope**; at 4°, even *safe*
   4–7° slopes are black, so "dark" no longer means "hazard".
3. **Cast shadows hide ground:** a flat, safe crater floor can lie in the rim's shadow; the model
   must judge from context.
4. **Camera heading = sun direction:** for a camera looking straight down, turning the camera is
   the same as moving the sun around the horizon.

---

## Step 0 · No augmentation (`--augment none`)

The model sees the training crops exactly as released. It is the true baseline: everything below
is measured against it.

## Step 1 · Rotation: any camera heading, any sun direction

**Why it works:** the network has no compass. "Sun from the north-west, camera heading north" and
"sun from the west, camera rolled by 45°" give the same image. Rotating a crop lit from the east by
a random angle is therefore a physically exact image of the same terrain under another sun
direction, and the label grid rotates with it. One augmentation covers both camera heading and sun
azimuth (fact 4). It does *not* change shadow length or contrast: that is step 2.

Three implementations, each fixing a shortcoming of the previous one. Frame rotation was developed
by Ahmed (`preprocess/rotation/`, [README](../preprocess/rotation/README.md)):

| | **90° steps + mirror** (`flip_rot90`) | **crop rotation** (`rot`): any angle, crop rotated on its own | **frame rotation** (`rotframe`): any angle, cut from the rotated frame |
|---|---|---|---|
| code | `landing.data._flip_rot90` | `landing.data.rotate`, online | `preprocess/rotation/` (offline datasets), train with `--train-cache` |
| angles | 4 (×2 mirrored) | new random angle every time a crop is drawn | fixed: 4 exact + 2 random angles per crop (6 versions) |
| image | exact | the crop is rotated alone → **black corners** (figure 1, top middle) | the 4 crops are stitched into the 512×512 frame, the frame is rotated, and the crop is cut **from inside it**: every pixel is real, as in a real camera image (figure 1, top right) |
| labels at odd angles | exact | each new cell takes the label of the original cell under its centre; corner cells masked (~19 %) | a cell is kept only if ≥ 75 % of its area lies on original cells with one label (**soft75** rule; a strict 100 % rule exists too); the rest are masked (~18 %) |
| limitation | only 4 shadow directions | the model sees black corners that a real camera never produces | fewer distinct angles; 6× the data on disk |

**Fair comparison:** the frame-rotation datasets are 6× larger, so we train on them with
`--epoch-crops 5972`, i.e. the same number of training steps per epoch as the online methods, and
evaluate on rotated sets that are also cut from the frame (no corners), so neither method is
favoured by the test.

## Step 2 · Sun elevation: two lighting engines

Rotation can't change *how high* the sun is. We built two engines that re-light an image to a new
sun elevation *e₂*, drawn from **2–40°**, lower or higher than the image's own sun. They model the
same physics at two levels of detail:

| | **Sun shading** (`lowsun`, a historical key name) | **Physics relighting** (`relight`) |
|---|---|---|
| idea | first order: a slope's brightness relative to flat ground ≈ 1 + *s*·cot *e*, so moving the sun multiplies every brightness variation by *g* = tan *e₁* / tan *e₂* | reconstruct the relief from the image (*photoclinometry*), then render it again under the new sun |
| what it produces | more contrast and self-shadow for a lower sun, less for a higher one | the same, **plus long cast shadows** (figure 1, bottom middle), soft shadow edges, light inside shadows |
| what it can't do | no new cast shadows (it doesn't know the terrain's height) | assumes uniform albedo; overexposed spots stay bright; nothing is known inside the source's shadows |
| randomized physics | target sun only | target sun, brightness law (*n* = 1–2), relief scale (±30 %), light in shadows (0–5 %) |
| cost | a few operations per pixel, **online**: a fresh sun every time | ~0.5 s per frame, **offline**: 2 relit copies per frame (`precompute_relit.py`) |
| code | `landing.data.low_sun` | `landing/relight.py`, method in [5_relighting.md](5_relighting.md) |
| sun range limit | 40°: raising the sun can't remove shadows already in the image | same |

![sun shading](figures/06_rotation_lowsun.png)

*Figure 2. Sun shading over the whole range (bottom row: 40°, 20°, 7°, 4°) and combined with
rotation. [`analysis/check_augment.py`](../pipeline/analysis/check_augment.py)*

**Why we keep both:** they are two *independent* simulators of the same physics. A model trained
with one engine is flattered when tested on that engine's images, so the robustness evaluation
judges each lighting augmentation on the **other** engine's lighting sweep (*cross-evaluation*).
That way a model can't score well by learning one simulator's artefacts. Sun shading also serves
as the cheap baseline that physics relighting has to beat.

In step 2, each crop is first re-lit (with probability 0.5), then rotated on its own (step 1,
crop rotation), so relit crops still have black corners.

A third variant of the sun-shading idea is `preprocess/relight/` (developed by Ahmed): it stretches each
pixel's distance from the crop's *median* by *k* = cot *e₂* / cot *e₁* (capped at 4). Like sun
shading, it has no cast shadows.

## Step 3 · Both on whole frames: physics relighting, then frame rotation

Steps 1 and 2 each fix one variable, and both already work on whole 512×512 frames internally, so
they combine naturally: **relight the whole frame, then cut rotated crops from it with frame
rotation** ([`precompute_frames.py --train`](../pipeline/precompute_frames.py)). The result (figure 1, bottom
right) has physically placed cast shadows, in any direction, with no black corners and the
careful soft75 labels.

The dataset is built to isolate the relighting: it has **exactly** the rows, angles, positions,
mirrors and labels of the frame-rotation dataset `base_soft75`; each frame version is relit with probability 0.5
(new photometry and sun per version). Without relighting it reproduces those crops bit for bit
(checked: maximum difference 0), so "step 3 vs frame rotation alone" measures the relighting and
nothing else.

## Step 4 · Albedo randomization (`albedo`)

Every engine above assumes that brightness changes come from **relief**. The dataset was rendered
over an elevation model with no albedo map mentioned, so it most likely has uniform albedo. The
real Moon doesn't: maria are about half as bright as highlands, and fresh craters have bright rays
and sometimes dark halos. A model trained only on topographic shading may read a dark patch as a
shadow (false hazard) and a bright ray as a sun-facing slope.

- **Method** (`landing.data.albedo_field`, `--augment ...+albedo`): image = albedo × shading, so
  half of the crops are multiplied by a random albedo field and re-normalized. The field mixes
  fractal mottling (noise on 4- to 64-cell grids, amplitude falling with spatial frequency) with
  one sharp-edged boundary (a mare/highland contact); its strength is random, up to a
  bright/dark factor of ~2 (log-albedo spread ≤ 0.35). Labels don't change (albedo is not
  terrain). It comes *after* the lighting step, which assumes uniform albedo, and before the
  rotation.
- **Tests** (`precompute_albedo.py`, scored by `landing/stress.py`), both on the corner-free
  rotated val:
  - `albedo_blobs`: our own synthetic albedo, but from a **different** generator (3–12
    sharp-edged elliptical dark/bright patches), so the test doesn't simply reward the training
    generator;
  - `albedo_real`: real lunar albedo, patches of the **Clementine UVVIS 750 nm global mosaic**
    (USGS, 118 m/px, photometrically normalized; some residual shading remains), one ~15 km window
    per crop, the same footprint as our crops.
- **Runs:** step 2 + albedo (`big_relight_gen_albedo`) and step 3 + albedo
  (`big_rotframe_relight_albedo`), `setup/server_queue_albedo.sh`. Every other model is scored on
  the albedo sets too, as the baseline.
- **Expectation:** on the current val (no albedo) it can at best show that it costs nothing; its
  value shows on the albedo sets.

---

## How to train each step

| step | command (from `pipeline/`) | needs first |
|---|---|---|
| 0 | `python train.py --augment none` | `prepare_data.py` |
| 1, 90° | `python train.py --augment flip_rot90` | |
| 1, crop rotation | `python train.py --augment rot` | |
| 1, frame rotation | `python train.py --augment none --train-cache ~/.cache/landing/rotation/combined/base_soft75 --epoch-crops 5972` | `preprocess/rotation` builders ([README](../preprocess/README.md)) |
| 2, shading | `python train.py --augment rot+lowsun` | |
| 2, relighting | `python train.py --augment rot+relight` | `precompute_relit.py` |
| 3 | `python train.py --augment none --train-cache ~/.cache/landing/rotation/combined/base_soft75_relit --epoch-crops 5972` | `base_soft75` (frame rotation), then `precompute_frames.py --train` |
| 4 | add `+albedo` to any of the above (`--augment albedo` for step 3) | for the tests: `precompute_albedo.py --clementine <tif>` |

The big model adds `--stem-filters 32 --widths 64 128 256 --extra-blocks 256 256`. The exact
commands of every reported run are in `setup/queue_*.sh` (`server_queue_compare.sh` on the GPU
server).

## Interaction with the input normalization

Each crop is divided by its own 99th percentile before it reaches the model (and the chip). At low
sun the p99 is set by bright sun-facing slopes and large areas go to 0, so detail inside shadows is
lost. Other normalizations (log, median-based) might keep more, but **the organizers' harness
decides the input preprocessing**, so we keep p99.

## Not doing, and why

- **Re-rendering from the elevation model** (the organizers' pipeline, CORTO/Blender over
  SLDEM2015): too heavy for a hackathon, and the labels are computed from that elevation model, so
  using it would be **label leakage**.
- **Sequence or multi-frame models:** the frames are independent snapshots, the scorer feeds single
  crops, and Akida v1 has no memory between inputs. Using the known orbit and repeat passes
  (stereo, photometric stereo, map fusion) is a concept topic: [8_sequences_events_sensors.md](8_sequences_events_sensors.md).
