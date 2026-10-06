# Augmentation concepts: sun angle, shadows, and same-ground pairs

**Goal:** make a model trained on 10–30° sun with 0° camera roll work on test images with
**4–10° sun** and **random roll**.

| Name | `--augment` key / code | Status |
|---|---|---|
| **Rotation** | `rot`, `landing.data.rotate` | implemented, **default**; +0.008 AUC on the test-like val sets |
| **Low-sun shading** | `lowsun`, `landing.data.low_sun` | implemented (sun 3–15°); no cost on the real test-like val sets, +0.024 on the independently relit val set (cross-evaluation, section 7) |
| **Physics relighting** | `relight` (after `precompute_relit.py`), `landing/relight.py` | implemented with randomized photometry; no cost on the real test-like val sets, +0.019 on the independently simulated low-sun shading set (section 7); full write-up in [relighting.md](relighting.md) |
| **Same-ground pairs** | `explore/relight_*.py` | sanity check for physics relighting |
| **Frame-based rotation datasets** (Ahmed) | `../preprocess/rotation/`, train with `--augment none` | offline datasets: exact 90° rotations + arbitrary-angle crops cut from the full frame (no black corners), area-agreement label rules; see section 3 |
| **Contrast relighting datasets** (Ahmed) | `../preprocess/relight/` | offline version of the low-sun shading idea (median-referenced contrast stretch, k ≤ 4); see section 3 |

Results so far are in section 7.

**Principle (2026-10-06):** we generalize over lighting instead of imitating the organizers' renderer. Parameters come from physics and landing operations (sun 3–15°, after Apollo's ~5–14° landing window), uncertain physics is *randomized*, and only the model's AUC on held-out rotated data decides. See [relighting.md](relighting.md), "Design principle".

---

## 1. Facts from the data (measured)

| Fact | Number | What it means |
|---|---|---|
| Sun direction in train | azimuth 89–96° or 263–271°, roll always 0° | The sun always comes from almost exactly east or west, so **shadows always run along image rows** |
| Frames are not a sequence | consecutive frame centres ~116 km apart; sun and altitude random per frame | Independent snapshots, not a descent trajectory |
| The same ground appears repeatedly | 806 pairs share > 56 % of their ground; 4,154 pairs share > 25 % | A built-in "same terrain, different light" dataset |
| …under different light | of the > 25 % pairs: 1,040 differ by > 10° sun elevation, ~half are lit from opposite sides | Lets us test how lighting alone changes the image |
| Shadow share rises steeply as the sun drops | median share of near-black pixels: 0.2 % at 25–30°, 1.4 % at 15–20°, 2.7 % at 10–15° | A naive extrapolation to 4° gives > 100 %, so a physical model is needed, not curve fitting |

## 2. Low-sun physics (why test images look different)

Sun elevation *e*, terrain relief *h*, a slope *s* tilted along the sun direction:

| | 30° | 20° | 10° | 7° | 4° |
|---|---|---|---|---|---|
| Shadow length L = h / tan *e* | 1.7 h | 2.7 h | 5.7 h | 8.1 h | 14.3 h |
| Shadow of a 100 m rim | 3 px | 5 px | 10 px | 14 px | **24 px (1.5 cells)** |
| Brightness change per 1° of slope (∝ cot *e*) | ±3 % | ±5 % | ±10 % | ±14 % | **±25 %** |

Consequences for the model:

1. **Much more contrast.** The same gentle relief looks up to 8× more contrasty at 4° than at 30°.
2. **Self-shadow meets the hazard threshold.** A slope facing away from the sun is completely
   dark once it is steeper than *e*. At test sun (4–10°) that threshold sits right around the
   **7° hazard slope**. At 4°, *safe* slopes of 4–7° facing away from the sun are also black, so
   "dark" no longer means "hazard".
3. **Cast shadows hide ground.** A crater floor can be flat and safe but sit inside the rim's
   shadow. The model has to judge from context (the lit rim) instead of seeing the floor.
4. **Camera roll = sun direction.** For a camera looking straight down, rolling it is the same as
   turning the sun's azimuth. Test images therefore have shadows pointing in **any** direction,
   while train shadows always point east or west.

---

## 3. Concepts

### Rotation (`rot`): covers roll and sun azimuth; must have, low effort
- Rotate the image by a random angle in 0–360°, and rotate the label grid with it (nearest
  neighbour). Cells whose corners rotate out of the image get `valid = 0`.
- This covers camera roll *and* shadow direction in one step (fact 4).
- The organizers measured +0.027 test AUC and much smaller seed-to-seed spread. The rotation
  code is shared with the harder validation set.

### Low-sun shading (`lowsun`): low effort, approximate
- First-order physics: relative to flat ground, brightness ≈ 1 + n·s·cot e, so lowering the sun
  from e₁ to e₂ multiplies every brightness deviation by **g = tan e₁ / tan e₂** (independent of n).
  The flat-ground level is a 31 px local mean; values below zero become black (self-shadow).
- Applied online to half of the crops, with e₂ drawn from 3–15° (first runs: 4–10°).
- **Limitation:** it changes brightness but not geometry, so shadows don't get longer. It's the
  cheap baseline to compare physics relighting against.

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
3. **Re-render at the new elevation *e₂*** (drawn from 4–10°):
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
- **Lowering the sun only.** Raising it would need detail hidden in shadows. We only ever go from
  10–30° down to 4–10°, so that's fine.
- Run it **offline**: precompute 1–2 relit copies per crop (like the organizers' pooled
  augmentation) instead of relighting inside the training loop.

### Same-ground pairs: training-time only
The frames aren't a sequence, and the test scorer feeds single crops into a model that has no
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
`reference_pipeline/explore/` in the repo. The datasets are built once, written next to the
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

**Contrast relighting** (`preprocess/relight/`): the same first-order idea as our low-sun
shading. It stretches each pixel's distance from the crop's *median* by k = cot e₂ / cot e₁
(target 4–10°, k capped at 4), clips at 0 and renormalizes. Its README reports a good match of
shadow amount and contrast to real 10–11° crops, mid-tones too dark, and **no cast shadows** as the
main limitation.

**How the two rotation implementations compare:**

| | ours (`landing/data.py`, online) | Ahmed's (`preprocess/rotation/`, offline) |
|---|---|---|
| angles | new random angle every epoch | fixed: 4 exact + 2 arbitrary versions per crop |
| corners | crop rotated on its own → black corners, those cells masked (~19 %) | **cut from the full frame → no black corners**, like real test images |
| labels at odd angles | nearest original cell | **area-agreement rule** (strict / soft75) |
| cost | none extra | 4–6× data on disk and in memory (up to ~7.5 GB when loading) |

**Combining the strengths** (proposed): relight whole frames with physics relighting (cast
shadows, randomized photometry), then cut rotated crops from them with Ahmed's Type B method and
area-agreement labels. Both work on 512×512 frames already. The result has low-sun shadows, any
shadow direction, no black corners and principled labels. Still to compare: Ahmed's `base_soft75`
vs our online rotation on the rotated val sets.

### Not doing, and why
- **Re-rendering from the elevation model** (the organizers' pipeline, CORTO/Blender over
  SLDEM2015): too heavy for a hackathon. And elevation data of the *test* region would be
  **label leakage**, because the labels are computed from it. Don't touch it.
- **Sequence or video models:** the frames are independent, the scorer uses single crops, and v1
  hardware has no memory between inputs.

---

## 4. Interaction with the normalization
Each crop is divided by its own 99th percentile. At low sun the p99 is set by the bright
sun-facing slopes and large areas become 0 (shadow), so information in the shadows is lost. Other
normalizations (log, median-based) might keep more detail, but **the organizers' harness decides
the input preprocessing**. Keep p99 unless they confirm we control it.

## 5. How we will know it helps
- **Harder validation set:** low-sun val crops (10–13°) plus random rotation.
- **Bonus from physics relighting:** relight val crops to 4–10°. That gives a *synthetic test-like val set*,
  which is closer to test than anything else we have.
- Compare augmentations with the same seeds and settings, ranking by AUC on these sets, not on
  plain val (plain val ranks augmentations backwards; release README §5).

## 6. Suggested order
1. Verify the sun direction in pixel space; set up pair alignment (needed by relighting and the pair checks).
2. Build the **physics-relighting prototype** on a few crops and check it against real pairs. → *aerospace side*
3. In parallel: **rotation** (with mask) and **low-sun shading** in the training pipeline. → *ML side*
4. Relit val set and harder val set; then train runs: none / rot / rot+lowsun / rot+relight, compared on them.

---

## 7. Results so far (2026-10-06)

**Test-like validation sets** (`landing/stress.py`, scored with `evaluate.py`). Checked against the
organizers' measured test AUC of their 9 reference models:

| Val set | Rank correlation with test | Ranks none / rot / rot+noise correctly? |
|---|---|---|
| plain val | +0.02 | no (backwards) |
| **val rotated** | **+0.78** | **yes** |
| **val, sun ≤ 13°, rotated** (248 crops) | **+0.78** | **yes** |
| val + low-sun shading, rotated | +0.62 | no (and biased toward the low-sun shading model) |

→ Choose models by the **rotated** val sets, not plain val.

**Augmentation runs** (one seed each; differences below ~0.005 may be noise):

The last two columns are **simulated** low-sun sets, each built with one of our augmentations
(`val_synth_rot`: low-sun shading 4–10°; `val_relit_rot`: physics relighting, randomized, 3–15°).
A model trained with a method is flattered by that method's set (*italic*), so each method is
judged on the **other** method's set (cross-evaluation).

| Run (14k model) | plain val | val rotated | val low-sun rotated | low-sun shading set | relit set |
|---|---|---|---|---|---|
| baseline (90° rotations + mirror) | **0.934** | 0.900 | 0.896 | 0.883 | – |
| rotation | 0.927 | 0.908 | 0.904 | 0.886 | 0.876 |
| rotation (second seed) | 0.926 | 0.908 | 0.903 | 0.883 | 0.878 |
| rotation + low-sun shading 4–10° | 0.926 | 0.907 | 0.902 | *0.908* | 0.894 |
| rotation + low-sun shading 3–15° | 0.926 | 0.908 | **0.904** | *0.909* | **0.901** |
| rotation + physics relighting 3–15° | 0.927 | **0.909** | 0.903 | **0.904** | *0.904* |

- Seed noise is ≈ 0.001 (two seeds of rotation), so differences on the real test-like sets are
  within noise: **neither low-sun augmentation costs anything on real data.**
- **Both transfer to the other method's simulation:** relighting +0.019 on the low-sun shading set,
  low-sun shading (3–15°) +0.024 on the relit set, both relative to rotation alone. Training on a
  simulated low sun buys robustness that doesn't depend on which simulator produced the test
  images.
- **The wider, operationally chosen range wins:** low-sun shading 3–15° beats 4–10° on the relit
  set (0.901 vs 0.894).
- Bigger models without low-sun augmentation are the most fragile (see the model-size table:
  relit set 0.883 / 0.880). Next: the biggest model with low-sun augmentation.

**Model size** (all with rotation; NP cost doesn't count in the ranking):

| Run | params | NPs (min) | val rotated | val low-sun rotated | low-sun shading set | relit set |
|---|---|---|---|---|---|---|
| reference size | 14k | 9 | 0.908 | 0.904 | 0.886 | 0.876 |
| + 2 context blocks at 16×16 | 50k | 11 | 0.918 | 0.912 | **0.897** | **0.883** |
| ×2 width + 2 context blocks | 188k | 18 | **0.921** | **0.916** | 0.888 | 0.880 |
| ×2 width + 2 context blocks, + low-sun shading 3–15° | 188k | 18 | **0.921** | **0.916** | *0.921* | **0.910** |
| ×2 width + 2 context blocks, + physics relighting 3–15° | 188k | 18 | **0.921** | 0.916 | **0.916** | *0.917* |

More capacity helps on the real sets, but without low-sun augmentation the bigger models lose more
under simulated low sun (the 188k model drops 0.041 from val rotated to the relit set). **Adding a
low-sun augmentation removes most of that loss at no cost on real data**: +0.030 (low-sun shading,
judged on the relit set) and +0.028 (relighting, judged on the low-sun shading set), larger than
for the small model (+0.02). **Submission candidate: 188k + physics relighting** (`runs/big_relight`;
best plain val 0.940, best cross-evaluation), with 188k + low-sun shading as a near-equal backup.

**Physics relighting, synthetic terrain** (`explore/relight_synthetic_test.py`; true terrain known,
similarity to the true low-sun rendering):

| Target sun | raw | low-sun shading | physics relighting (final) |
|---|---|---|---|
| 10° | r 0.90 / shadow IoU 0.36 | 0.91 / 0.46 | **0.96 / 0.83** |
| 7° | 0.82 / 0.22 | 0.84 / 0.36 | **0.93 / 0.78** |
| 4° | 0.69 / 0.12 | 0.71 / 0.33 | **0.89 / 0.74** |

**Physics relighting, real frames** (`explore/relight_calibrate_shadows.py`, 20 same-ground,
same-sun-side train pairs, 23.8° → 11.9°): the real low-sun partners have **9.1 %** shadow. The
first settings (31 px flat-field window, 3 km high-pass) gave only 5.1 %, because a window smaller
than the craters cancels their relief. With **127 px / 8 km** (now the defaults) relit frames have
**9.6 %**. On aligned, held-out real pairs (24° → 11°) physics relighting is on par with low-sun
shading for a typical pair and far better where cast shadows dominate (details and the per-pair
table in [relighting.md](relighting.md), section 8). These comparisons with the renderer's frames
are sanity checks only, not tuning targets.
