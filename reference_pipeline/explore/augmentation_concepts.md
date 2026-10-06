# Augmentation concepts: sun angle, shadows, and same-ground pairs

**Goal:** make a model trained on 10–30° sun with 0° camera roll work on test images with
**4–10° sun** and **random roll**.

| Name | `--augment` key / code | Status |
|---|---|---|
| **Rotation** | `rot`, `landing.data.rotate` | implemented, **default**; +0.008 AUC on the test-like val sets |
| **Low-sun shading** | `lowsun`, `landing.data.low_sun` | implemented; no gain on the trustworthy val sets, undecided at 4–10° |
| **Physics relighting** | `landing/relight.py` | prototype; far better on synthetic terrain, on par with low-sun shading on real 24°→11° pairs except big-shadow scenes; full write-up in [relighting.md](relighting.md) |
| **Same-ground pairs** | `explore/relight_*.py` | used to check and calibrate physics relighting |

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
- Random contrast gain, gamma and "shadow crush" (push the darkest pixels to black) applied to the
  float image *before* the p99 normalization.
- Calibrate the strength from section 1: make a 25° crop's statistics look like the trend points
  toward 4–10°.
- **Limitation:** it changes brightness but not geometry, so shadows don't get longer. It's useful
  as a cheap baseline to compare physics relighting against.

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

| Run | plain val | val rotated | val low-sun rotated |
|---|---|---|---|
| baseline (90° rotations + mirror) | **0.934** | 0.900 | 0.896 |
| rotation | 0.927 | **0.908** | **0.904** |
| rotation + low-sun shading | 0.926 | 0.907 | 0.902 |

**Physics relighting, synthetic terrain** (`explore/relight_synthetic_test.py`; true terrain known,
similarity to the true low-sun rendering):

| Target sun | raw | low-sun shading | physics relighting |
|---|---|---|---|
| 10° | r 0.90 / shadow IoU 0.36 | 0.91 / 0.46 | **0.94 / 0.60** |
| 7° | 0.82 / 0.22 | 0.84 / 0.36 | **0.89 / 0.48** |
| 4° | 0.69 / 0.12 | 0.71 / 0.33 | **0.76 / 0.38** |

**Physics relighting, real frames** (`explore/relight_calibrate_shadows.py`, 20 same-ground,
same-sun-side train pairs, 23.8° → 11.9°): the real low-sun partners have **9.1 %** shadow. The
first settings (31 px flat-field window, 3 km high-pass) gave only 5.1 %, because a window smaller
than the craters cancels their relief. With **127 px / 8 km** (now the defaults) relit frames have
**9.7 %**. Shadow share alone can't separate n from the relief gain; the aligned pair comparison
(build step 3) is still needed.
