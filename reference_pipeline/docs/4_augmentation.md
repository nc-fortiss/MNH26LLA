# 4 · Augmentation: generalizing over lighting and camera heading

> **Answers:** which augmentations we use, the physics behind them, and how Ahmed's offline datasets relate to ours.
> **Read if:** you train models. Their measured effect is in [6_results.md](6_results.md); the relighting method in depth in [5_relighting.md](5_relighting.md).
> **Status:** 2026-10-07. Rotation is the default; both lighting augmentations randomize the sun over 2–40°, lower or higher than the training images.

**Goal:** the training data covers a narrow slice of conditions (sun 10–30°, always from east or
west, one camera heading). A lander meets far more: sun from grazing to high, from any direction,
at any heading. We augment **generally** over these variables, without targeting any particular
operating condition.

| Name | `--augment` key / code | Status |
|---|---|---|
| **Rotation** | `rot`, `landing.data.rotate` | implemented, **default**; clearly helps |
| **Sun shading** | `lowsun` (historical key), `landing.data.low_sun` | implemented; sun 2–40°, lower or higher than the source; first-order physics |
| **Physics relighting** | `relight` (after `precompute_relit.py`), `landing/relight.py` | implemented; sun 2–40°, randomized photometry, adds cast shadows; see [5_relighting.md](5_relighting.md) |
| **Same-ground pairs** | `analysis/relight_*.py` | sanity check for physics relighting |
| **Frame-based rotation datasets** (Ahmed) | `../preprocess/rotation/`, train with `--augment none` | offline datasets: exact 90° rotations + arbitrary-angle crops cut from the full frame (no black corners), area-agreement label rules; see section 3 |
| **Contrast relighting datasets** (Ahmed) | `../preprocess/relight/` | offline version of the sun-shading idea (median-referenced contrast stretch, k ≤ 4); see section 3 |

All measured effects: [6_results.md](6_results.md).

**Principle:** we generalize over lighting instead of imitating the simulator or any particular condition. Parameters come from physics and operations (sun 2–40°: grazing light, as in low-sun landings such as Apollo's ~5–14°, up to fairly high sun), uncertain physics is *randomized*, and models are chosen by their robustness across a broad lighting sweep. See [5_relighting.md](5_relighting.md), "Design principle".

---

## 1. Facts from the data (measured)

| Fact | Number | What it means |
|---|---|---|
| Sun direction in train | azimuth 89–96° or 263–271°, roll always 0° | The sun always comes from almost exactly east or west, so **shadows always run along image rows** |
| Frames are not a sequence | consecutive frame centres ~116 km apart; sun and altitude random per frame | Independent snapshots, not a descent trajectory |
| The same ground appears repeatedly | 806 pairs share > 56 % of their ground; 4,154 pairs share > 25 % | A built-in "same terrain, different light" dataset |
| …under different light | of the > 25 % pairs: 1,040 differ by > 10° sun elevation, ~half are lit from opposite sides | Lets us test how lighting alone changes the image |
| Shadow share rises steeply as the sun drops | median share of near-black pixels: 0.2 % at 25–30°, 1.4 % at 15–20°, 2.7 % at 10–15° | A naive extrapolation to 4° gives > 100 %, so a physical model is needed, not curve fitting |

## 2. Lighting physics (why the sun elevation changes the image so much)

Sun elevation *e*, terrain relief *h*, a slope *s* tilted along the sun direction:

| | 30° | 20° | 10° | 7° | 4° |
|---|---|---|---|---|---|
| Shadow length L = h / tan *e* | 1.7 h | 2.7 h | 5.7 h | 8.1 h | 14.3 h |
| Shadow of a 100 m rim | 3 px | 5 px | 10 px | 14 px | **24 px (1.5 cells)** |
| Brightness change per 1° of slope (∝ cot *e*) | ±3 % | ±5 % | ±10 % | ±14 % | **±25 %** |

Consequences for the model:

1. **Much more contrast.** The same gentle relief looks up to 8× more contrasty at 4° than at 30°.
2. **Self-shadow meets the hazard threshold.** A slope facing away from the sun is completely
   dark once it is steeper than *e*. At low sun (below ~10°) that threshold sits right around the
   **7° hazard slope**. At 4°, *safe* slopes of 4–7° facing away from the sun are also black, so
   "dark" no longer means "hazard".
3. **Cast shadows hide ground.** A crater floor can be flat and safe but sit inside the rim's
   shadow. The model has to judge from context (the lit rim) instead of seeing the floor.
4. **Camera heading = sun direction.** For a camera looking straight down, turning it is the same
   as turning the sun's azimuth. In operation shadows can point in **any** direction in the image,
   while in training they always point east or west.

---

## 3. Concepts

### Rotation (`rot`): covers camera heading and sun azimuth; must have, low effort
- Rotate the image by a random angle in 0–360°, and rotate the label grid with it (nearest
  neighbour). Cells whose corners rotate out of the image get `valid = 0`.
- This covers camera heading *and* shadow direction in one step (fact 4). It's exact for the
  terrain and the labels; only the corners are lost.
- The rotation code is shared with the robustness evaluation (`landing/stress.py`).

### Sun shading (key `lowsun`, a historical name): low effort, approximate
- First-order physics: relative to flat ground, brightness ≈ 1 + n·s·cot e, so moving the sun
  from e₁ to e₂ multiplies every brightness deviation by **g = tan e₁ / tan e₂** (independent of n):
  more contrast and new self-shadow for a lower sun, less contrast for a higher one. The
  flat-ground level is a 31 px local mean; values below zero become black (self-shadow).
- Applied online to half of the crops, with e₂ drawn from 2–40°. (The earliest runs used 4–10°
  and then 3–15°; see [6_results.md](6_results.md).)
- **Limitations:** it changes brightness but not geometry, so shadows don't change length; and when
  raising the sun, shadows already in the image stay dark. That's why the range stops at 40°.
  It's the cheap baseline to compare physics relighting against.

### Physics relighting by photoclinometry (`landing/relight.py`): medium effort, highest realism
Photoclinometry ("shape from shading") is the classic planetary-science method for estimating
slopes from image brightness. Here we don't need full 3D, because of fact 1: the sun shines along
the rows, and lowering the sun at the same azimuth only depends on slopes *along* the sun
direction. So every image row is an independent **1D profile**.

Per row, on the float radiance (before normalization):
1. **Brightness → slope.** Assume uniform albedo; brightness ∝ sin(*e₁* + *s*), so
   *s* = arcsin(I / I_flat · sin *e₁*) − *e₁*. *I_flat* is the row's typical brightness.
2. **Slope → height.** Integrate along the row: *h*(x) = Σ tan *s* · GSD. Remove the slow drift
   (high-pass or detrend), since only local relief matters for shadows.
3. **Re-render at the new elevation *e₂*** (drawn from 2–40°):
   - shading = sin(*e₂* + *s*)
   - **cast shadows:** walk along the row from the sun side, keeping track of the "horizon"
     (the highest shadow line so far). A pixel is dark if the horizon is above it. This is O(n)
     per row and fast in numpy.
4. Scale to keep the overall brightness level, then apply the usual p99 normalization.
   **Labels don't change**: they come from the elevation model, not the image.
5. Then apply the rotation augmentation to get arbitrary shadow directions.

Details to get right:
- **Which way the sun points in pixel space** (east = image left or right?). Verify first: lit
  slopes face the sun.
- Pixels that are already in shadow in the source image have unknown slope. Keep them dark (they
  only get darker at lower sun anyway).
- Albedo variation and noise make the height drift; high-pass filtering limits this. A mirror
  version is possible too: flip the row to swap the sun side.
- **Raising the sun** would need detail hidden in the source's shadows, so those pixels stay dark.
  Above ~40° the result would be physically inconsistent (many shadows left at a high sun), which
  is why the range stops there.
- Run it **offline**: precompute 1–2 relit copies per crop (like the organizers' pooled
  augmentation) instead of relighting inside the training loop.

### Same-ground pairs: training-time only
The frames aren't a sequence, and the scoring feeds single crops into a model that has no
memory (Akida v1 has no recurrence), so multi-frame inference is impossible. The overlapping pairs
are still valuable:
1. **Check physics relighting against reality.** Take a pair, relight the high-sun frame to the low-sun
   frame's elevation, align the two (offsets from the latitude/longitude and GSD in `index.csv`;
   roll is 0) and compare with the real low-sun image. Report the correlation improvement over
   not relighting. That turns "looks plausible" into a measured result.
2. **Illumination sensitivity as a diagnostic.** Run the model on both frames of a pair: how much
   do its predictions for *the same cells* change when only the light changes? Plotted against
   the sun difference, this shows robustness without terrain getting in the way.
3. *(Low priority)* A consistency loss between pair predictions. Both frames already have the
   same labels, so this adds little.

### Ahmed's offline datasets (`../preprocess/`, commit `5a0da0a`)
Developed in parallel by Ahmed in the team repo; full documentation in
[`preprocess/README.md`](../../preprocess/README.md),
[`preprocess/rotation/README.md`](../../preprocess/rotation/README.md) and
[`preprocess/relight/README.md`](../../preprocess/relight/README.md). The paths are relative to
`reference_pipeline/docs/` in the repo. The datasets are built once, written next to the
pipeline's cache, and trained on with `train.py --augment none` (`landing/data.py` maps their
rows back to each original crop's sun elevation, row r → crop r % 5972).

**Rotation** (`preprocess/rotation/`):
- **Type A:** exact 90° rotations + mirror of each crop (lossless; 4 directions).
- **Type B:** any angle. The 4 crops are stitched back into the 512×512 frame, the frame is
  rotated, and a 256×256 crop is cut **from inside the frame**, so every pixel is real and there
  are **no black corners**.
- **Labels at odd angles:** a rotated cell is kept only if enough of its area lies on original
  cells with the same label: **strict** (100 %, drops 45.5 % of Type B cells) or **soft75**
  (≥ 75 %, drops 18 %, majority label). Disputed cells get `valid = 0`, never a guess.
- **Datasets:** `base` (4 × 5,972 crops), `base_strict` and `base_soft75` (base + 2 arbitrary-angle
  versions = 35,832 crops; same images, only the label rule differs).

**Contrast relighting** (`preprocess/relight/`): the same first-order idea as our sun shading.
It stretches each pixel's distance from the crop's *median* by k = cot e₂ / cot e₁ (configurable
target sun range, k capped at 4), clips at 0 and renormalizes. Its README reports a good match of
shadow amount and contrast to real 10–11° crops, mid-tones too dark, and **no cast shadows** as the
main limitation.

**How the two rotation implementations compare:**

| | ours (`landing/data.py`, online) | Ahmed's (`preprocess/rotation/`, offline) |
|---|---|---|
| angles | new random angle every epoch | fixed: 4 exact + 2 arbitrary versions per crop |
| corners | crop rotated on its own → black corners, those cells masked (~19 %) | **cut from the full frame → no black corners**, like real camera images |
| labels at odd angles | nearest original cell | **area-agreement rule** (strict / soft75) |
| cost | none extra | 4–6× data on disk and in memory (up to ~7.5 GB when loading) |

**Combining the strengths** (proposed): relight whole frames with physics relighting (cast
shadows, randomized photometry), then cut rotated crops from them with Ahmed's Type B method and
area-agreement labels. Both work on 512×512 frames already. The result has physically placed
shadows at any sun elevation and direction, no black corners and principled labels. Still to
compare: Ahmed's `base_soft75` vs our online rotation in the robustness evaluation.

### Not doing, and why
- **Re-rendering from the elevation model** (the organizers' pipeline, CORTO/Blender over
  SLDEM2015): too heavy for a hackathon. And using the elevation data of any evaluation region
  would be **label leakage**, because the labels are computed from it. Don't touch it.
- **Sequence or video models:** the frames are independent, the scorer uses single crops, and v1
  hardware has no memory between inputs.

---

## 4. Interaction with the normalization
Each crop is divided by its own 99th percentile. At low sun the p99 is set by the bright
sun-facing slopes and large areas become 0 (shadow), so information in the shadows is lost. Other
normalizations (log, median-based) might keep more detail, but **the organizers' harness decides
the input preprocessing**. Keep p99 unless they confirm we control it.

## 5. Results

Measured with the general robustness evaluation: rotated val plus a lighting sweep from 2° to 40°
with both simulators (all numbers and the sweep figure: [6_results.md](6_results.md)).
- **Rotation** clearly helps on rotated val.
- **Without lighting augmentation, models collapse at grazing light**, whatever their size.
- **Both lighting augmentations** cost nothing on real data and remove most of that collapse, even
  when judged on the *other* simulator. **Physics relighting** transfers better than sun shading,
  so the submission candidate uses it (`runs/big_relight_gen`).
- How realistic the relit images are (synthetic terrain, real image pairs) is method-level evidence,
  kept in [5_relighting.md](5_relighting.md), sections 7–8.
