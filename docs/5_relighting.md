# 5 · Physics relighting: re-lighting images to a different sun elevation

> **Answers:** how the relighting augmentation works (theory), which practical problems came up and how they were fixed, and how realistic its images are.
> **Read if:** you work on relighting, or want the full research write-up for the pitch. Its effect on the *models* is in [6_results.md](6_results.md).
> **Status:** 2026-10-08; method final. Sun range 2–40°, lower or higher than the source (runs `*_gen`; earlier runs used 3–15°). Used per crop (step 2) and on whole frames before frame-based rotation (step 3, [4_augmentation.md](4_augmentation.md)).

**What it is.** An image-only augmentation that takes a training frame lit at 10–30° sun
elevation and re-renders it as if the sun stood elsewhere in a broad range (2–40°). It recovers
the terrain's relief from the image's shading (*photoclinometry*), then re-lights that relief
with physically placed shadows. No elevation data is used; labels don't change. Code:
[`landing/relight.py`](../pipeline/landing/relight.py).

**In short.** On synthetic terrain with known heights it reproduces the true low-sun image much
better than the simpler sun-shading augmentation, mainly because it casts shadows. On real
same-ground pairs (24° → 11°) it is on par with sun shading for a typical scene and much better
where cast shadows dominate, but occasionally overshoots (section 7). Its effect on the *models*
is in [6_results.md](6_results.md).

### Design principle: generalize over lighting, don't imitate the renderer

The dataset's images come from a simulator. Tuning our augmentation until it reproduces *that
simulator's* images, or aiming it at any particular operating condition, would only measure how
well we copy one renderer, and would teach the model its quirks. So:

1. **Physics and operations choose the parameters, not the renderer or a target condition.**
   The sun range covers grazing to fairly high light (2–40°) in both directions. Where physics leaves a
   choice open (brightness exponent, relief scale, shadow floor), we **randomize over the
   plausible range** for every relit copy (*domain randomization*, `RelightRanges`) instead of
   fitting one value.
2. **Method-internal settings are validated against our own physics model.** The inversion
   settings (windows, slope cap) were chosen with synthetic terrain of *known* height, rendered
   by our own forward model, which is independent of the organizers' renderer.
3. **Real frames from the dataset are only a sanity check.** The real-pair comparisons
   (sections 7.2 and 7.3) catch gross failures, such as overshooting shadows. They are not
   optimized against.
4. **Only the model decides.** An augmentation is kept if it makes the *model* more robust across
   the whole lighting sweep (`landing/stress.py`), not if its images look more like the dataset's.

All figures and numbers here are produced by
[`relight_doc_figures.py`](../pipeline/analysis/relight_doc_figures.py) and [`relight_pair_eval.py`](../pipeline/analysis/relight_pair_eval.py).

---

## 1. Why we need it

The training data covers only sun elevations of 10–30°, always from east or west, and one camera
heading. In operation, the sun's elevation depends on the landing site's latitude and the local
time, and its direction relative to the image on the lander's heading. The camera heading and
sun direction are handled by the rotation augmentation. The sun elevation is harder: it doesn't
just change the brightness, it changes **where the shadows are**, and shadows are what a hazard
detector sees.
In our training data the share of near-black (shadow) pixels rises steeply as the sun drops:
0.2 % at 25–30°, 1.4 % at 15–20°, 2.7 % at 10–15° (median per crop). Extrapolating that curve to
4° is meaningless (it passes 100 %), so we need a physical model instead.

**Which sun elevations.** We don't target a band; we randomize over a broad range, 2–40°, beyond
both ends of the training data. Low sun matters most operationally (Apollo landings were planned
for roughly 5–14° so that shadows reveal the relief; Apollo 11 landed at about 11°; polar sites
never see high sun), and higher sun is covered for generality. Above ~40° our methods would
produce physically inconsistent images (section 4), so the range stops there.

## 2. Geometry and photometry

### 2.1 Coordinates

![geometry](figures/09_relight_geometry.png)

*Figure 1. The same terrain profile at 25° and 7° sun. Orange: self-shadow; blue: cast shadow;
dashed: the grazing ray over the crater rim. At 7° the big crater's whole floor is dark.*

We work in a **canonical orientation**: the sun sits beyond column 0 of the image, and light
travels toward +x. In the dataset (roll 0°) the sun azimuth is always ≈ 90° (morning, sun
from image-right) or ≈ 270° (evening, sun from image-left), verified on single frames and on
a same-ground pair lit from opposite sides. Morning frames are therefore mirrored left-right
before processing and mirrored back afterwards (`canonicalize`).

Along a row, the terrain height is $h(x)$ (metres), its slope along the sun direction is
$p = \partial h / \partial x$, and the slope angle is $s = \arctan p$. A slope with $s > 0$ rises
toward +x, so it faces the sun.

![slope angle](figures/14_relight_slope_angle.png)

*Figure 2. Slope angle $s$ along the sun direction, with the ground's unit tangent $\hat t$ and normal $\hat n$:*

$$\tan s = \frac{\Delta h}{\Delta x} = \frac{\partial h}{\partial x} = p, \qquad \hat t = (\cos s,\ \sin s), \qquad \hat n = (-\sin s,\ \cos s)$$

### 2.2 Brightness of a lit surface

With the sun at elevation $e$, the angle $i$ between the sun direction and the surface normal
satisfies

$$\cos i = \sin(e + s).$$

Flat ground ($s = 0$) receives $\sin e$; a slope tilted toward the sun by $s$ receives as much
as flat ground would at elevation $e + s$.

![incidence](figures/15_relight_incidence.png)

*Figure 3. Unit vector toward the sun $\hat u$ and ground normal $\hat n$. The sunlight meets the ground at
$e + s$, so $i = 90° - (e + s)$, and:*

$$\cos i = \hat u \cdot \hat n = \cos e \sin s + \sin e \cos s = \sin(e + s)$$

The brightness model we use is

$$I = A \cdot \max\big(\sin(e + s),\, 0\big)^{\,n} \cdot \text{lit} + I_\text{floor}$$

- **$A$**: albedo times the overall exposure. It cancels out, because each crop is normalized by
  its own 99th percentile anyway.
- **$n$**: the brightness exponent. Real lunar photometry (lunar-Lambert / Lommel-Seeliger, nadir
  camera) is close to *linear* in $\cos i$ at low sun, so $n \approx 1$. Our research on the
  renderer (CORTO, Blender Cycles) suggests its lunar material feeds a McEwen term into a diffuse
  surface that applies $\cos i$ a second time, giving $n \approx 2$, most likely a renderer
  artifact. Following the design principle we **don't pick either**: every relit copy draws $n$
  uniformly from [1, 2].
- **lit**: 0 in a cast shadow, 1 otherwise, with soft edges (section 2.3).
- **$I_\text{floor}$**: light scattered into shadows by the path tracer. Real shadows are not
  perfectly black.

### 2.3 Two kinds of shadow

1. **Self-shadow:** the surface faces away from the sun by more than $e$, so $\sin(e + s) \le 0$.
   At low sun (below ~10°) this threshold sits right around the **7° hazard slope**. At 4°, even
   *safe* 4–7° slopes facing away from the sun are black, so "dark" no longer means "hazard".
2. **Cast shadow:** terrain closer to the sun blocks the line of sight to the sun. A step of
   height $\Delta h$ casts a shadow of length

$$L = \frac{\Delta h}{\tan e}.$$

| sun elevation | 30° | 20° | 10° | 7° | 4° |
|---|---|---|---|---|---|
| shadow length | 1.7 Δh | 2.7 Δh | 5.7 Δh | 8.1 Δh | **14.3 Δh** |
| shadow of a 100 m rim | 3 px | 5 px | 10 px | 14 px | **24 px (1.5 label cells)** |
| brightness change per 1° of slope (n = 1; double for n = 2) | ±3 % | ±5 % | ±10 % | ±14 % | **±25 %** |

**Soft edges.** The sun's disk is about 0.53° wide (±0.26°). We average the shadow over five
elevations $e \pm 0.26°$, which gives penumbras of a few pixels at 4°, as in the renderer.

**Computing cast shadows** is an O(width) "horizon walk" along each row, starting from the sun
side. We keep the height of the shadow line cast by everything seen so far,
$H(x) = \max_{x' < x}\, h(x') - (x - x')\,\Delta x \tan e$ (with $\Delta x$ the pixel size in
metres), updated as $H \leftarrow \max(H, h(x)) - \Delta x \tan e$. A pixel is in shadow if
$H(x) > h(x)$. This is vectorized over all 512 rows (`cast_shadow`).

### 2.4 Why a 1D model is enough

Only slopes **along the sun direction** affect brightness (to first order), so they are the only
slopes photoclinometry can recover from a single image. But relighting to a *different elevation
at the same azimuth* also depends only on those slopes. Shading needs $s$ along the sun, and
cast shadows run along the sun direction. So every image row is an independent 1D problem, and
the 1D formulation is exactly sufficient. Changing the shadow *direction* is then done by the
rotation augmentation afterwards.

## 3. Inversion: from brightness to relief (photoclinometry)

![pipeline](figures/10_relight_pipeline_stages.png)

*Figure 4. The pipeline on one real frame (23.3° → 11.7°). Panel 8 is a real 11.7° frame of the
same ground, aligned to the input.*

**Step 1: flat-ground level.** Estimate how bright flat ground would be at each pixel:
$I_\text{flat}$ = mean of the *lit* pixels in a 127 px window (normalized convolution, so
shadows don't drag it down). This also absorbs slow albedo and exposure changes. *(panel 2)*

**Step 2: brightness → slope.** With $R = (I - I_\text{floor}) / (I_\text{flat} - I_\text{floor})$,
inverting the brightness model for flat-referenced ground gives

$$s = \arcsin\!\big(\mathrm{clip}(R^{1/n} \sin e_1,\,-1,\,1)\big) - e_1.$$

Pixels with $R^{1/n}\sin e_1 > 1$ are brighter than any slope can explain (overexposure) and are
clipped. *(panels 3 and 4)*

**Step 3: slope → height.** Integrate along the row: $h(x) = \sum \tan s \cdot \Delta x$.
Integration accumulates every small bias into a drift, so we keep only *local* relief: subtract
an 8 km moving average along the row (high-pass), then smooth over 5 rows against row-to-row
streaks. *(panel 5)*

**Unknown slopes inside source shadows.** Where the input is already in shadow, its brightness
carries no slope information. We assume the terrain there follows the grazing line
($\tan s = -\tan e_1$): the highest surface still consistent with being in shadow. Those pixels
stay dark at any lower sun anyway, so the assumption mainly affects what is downstream of them.

## 4. Re-rendering at the new sun

With the recovered $s$ and $h$:

$$I_2 = (I_\text{flat} - I_\text{floor}) \left(\frac{\max(\sin(e_2 + s), 0)}{\sin e_1}\right)^{n} (1 - \text{cast}_{e_2}) \;+\; I_\text{floor}\left(\frac{\sin e_2}{\sin e_1}\right)^{n}$$

- the shading term gives the stronger contrast and the self-shadows *(panel 7)*
- $\text{cast}_{e_2}$ comes from the horizon walk on the recovered relief *(panel 6)*
- source-shadow pixels are forced dark
- the floor dims with the sun (section 6.1)

The result goes through the usual per-crop p99 normalization to uint8. **Labels are untouched**:
they are computed from the elevation model, not the image.

**Lowering** the sun is well-posed: new shadows and stronger shading follow from the recovered
relief. **Raising** it works for the shading, but pixels already in shadow in the input stay dark,
because what lies inside them is unknown. The higher the target above the source, the more
inconsistent the image becomes; that's why the sun range stops at 40° (training sources: 10–30°).

## 5. Relation to the simpler sun-shading augmentation

`landing.data.low_sun` is the first-order limit of the same model. For small slopes,
$\sin(e + s) \approx \sin e\,(1 + s \cot e)$, so relative to flat ground $I/I_\text{flat} \approx
1 + n\,s\cot e$. Moving the sun from $e_1$ to $e_2$ multiplies every brightness deviation by

$$g = \frac{\cot e_2}{\cot e_1} = \frac{\tan e_1}{\tan e_2},$$

independently of $n$: $g > 1$ for a lower sun, $g < 1$ for a higher one. That is what `low_sun`
does, with a 31 px local mean as the flat level and clipping at zero for self-shadow.

What it *cannot* do is cast shadows: those depend on the terrain upstream, not on the pixel
itself. Figure 5 and section 7 show exactly that gap. The practical consequences (cost, online vs
offline, why we keep both as independent simulators) are compared in
[4_augmentation.md](4_augmentation.md), step 2.

## 6. Practical problems and their fixes

The method went through four versions. Each fix below was found by a test, and each is kept as
a switch in `RelightParams` so it can be reproduced:

| Version | settings |
|---|---|
| first version | floor fixed, 31 px flat window, 3 km high-pass, 3-row smoothing, no slope cap |
| + floor dims with sun | `floor_dims=True` |
| + larger windows | `flat_win=127`, `hp_km=8` |
| + slope cap (final) | `max_slope_deg=40`, `smooth_rows=5` |

![fixes](figures/11_relight_fixes_real.png)

*Figure 5. Each fix applied in turn, on two real frames relit to the sun of a real low-sun frame
of the same ground (right). Top: a 4 km crater. Bottom: an overexposed bright patch.*

### 6.1 Shadows too bright: the floor did not dim with the sun
- **Symptom:** on synthetic terrain with the correct $n = 2$, shadow overlap collapsed to 0.07 at
  7° and 0.00 at 4°. Visually, shadows were grey instead of black.
- **Cause:** the indirect-light floor was kept at the high-sun level. At 4° the lit ground is about
  20× darker ($(\sin 4°/\sin 20°)^2$), so the old floor ended up *brighter* relative to the lit
  ground than real shadows are.
- **Fix:** scale the floor like the direct light, by $(\sin e_2/\sin e_1)^n$. Shadow overlap
  went from 0.07 to 0.45 (7°) and from 0.00 to 0.38 (4°).

### 6.2 Too little relief: the flat-field window cancelled the craters
- **Symptom:** real relit frames had only 5.1 % shadow vs 9.1 % in the real low-sun frames.
  Craters stayed half lit (figure 5, top, "+ floor dims").
- **Cause:** a 31 px (1.8 km) window is *smaller than the craters* (~4 km). Inside a crater the
  "flat" level follows the crater's own shading and divides it out, so the recovered slopes and
  relief come out far too small.
- **Fix:** a 127 px (7.4 km) window. Chosen and validated on synthetic terrain with known
  heights (section 7.1), where it is the single biggest improvement. A large window assumes
  albedo varies slowly; that holds for the lunar maria and highlands at these scales, and also
  for this dataset (the real-pair shadow share in figure 7 is a sanity check that confirms it). The photoclinometry literature (team review) also notes
  that albedo correction matters much less at high incidence angles (train sun 10–30° = 60–80°
  incidence). Figure 7 (left) shows the shadow share as a function of the window size.

### 6.3 Crater depth removed by the high-pass
- **Cause:** a 3 km high-pass removes most of a 4 km crater's depth, so its rim casts too short a
  shadow.
- **Fix:** 8 km. Fixes 6.2 and 6.3 together raised the shadow share from 5.1 % to 9.7 %, and the
  synthetic shadow overlap from 0.38–0.54 to 0.74–0.84.

### 6.4 Thin streak shadows from overexposed pixels
- **Symptom:** with larger windows, long single-row black streaks appeared, e.g. right of the
  crater and on both sides of the bright patch (figure 5, "+ larger windows").
- **Cause:** overexposed pixels are clipped to the maximum slope, which can be close to 90° − e.
  Their $\tan s$ is huge, so the integrated height jumps within a single row, and that one row
  then casts a long, thin shadow.
- **Fix:** cap recovered slopes at ±40° (lunar crater walls rarely exceed ~35°, the angle of
  repose) and smooth the height over 5 rows instead of 3. The streaks disappear; real-pair shadow
  share 9.6 % (vs 9.7 %), and the synthetic scores change by at most 0.01.

### 6.5 Overexposed regions stay overexposed
**Not fixed, a limitation.** Where the input is saturated, its true brightness is unknown. The
relit image keeps a bright blob where the real low-sun frame shows normal, dimmer terrain
(figure 5, bottom right). In the frames we checked it affects < 0.3 % of pixels (the `clipped` share in `diag`).

### 6.6 Sun-side margin
Pixels near the sun-side edge have no terrain upstream in the image, so shadows cast from outside
the frame are missing. We relight **whole 512×512 frames** (4 crops stitched), which halves the
affected area compared with relighting single crops. The remaining margin is excluded from all
metrics (48–64 px). For training it only means slightly too few shadows near one edge; the labels
remain correct.

### 6.7 Morning vs evening orientation
Handled by `canonicalize`. Verified two ways: on real frames (lit slopes face the sun), and
exactly in the synthetic test, where a morning frame gives precisely the mirrored result of the
evening frame (max difference 0).

### 6.8 The relief scale is not pinned down yet
Photoclinometry is known to get the overall relief scale wrong, typically by 10–20 % even in good
cases, and the brightness exponent $n$ and a relief gain trade off against each other: several
combinations give the right shadow share (figure 7). Instead of pinning one value against the
dataset, the relief gain is **randomized over 0.7–1.3** per relit copy, so the model sees both
under- and overestimated relief.

### 6.9 Uniform albedo is assumed
**A limitation of the method.** Photoclinometry reads every brightness change as a slope. The
127 px flat level absorbs *slow* albedo changes, but a sharp dark patch would be inverted into a
spurious slope and re-lit as such. This dataset most likely has uniform albedo (it was rendered
over an elevation model), so it doesn't show up here; for real imagery it is the reason for the
proposed albedo randomization ([4_augmentation.md](4_augmentation.md), step 4).

## 7. Validation: three levels of evidence

From strongest to weakest control over the truth: synthetic terrain with *known* heights (7.1),
real same-ground pairs compared by shadow share (7.2), and real pairs aligned pixel by pixel
(7.3). The real pairs are the organizers' renderer output, so per the design principle they are a
sanity check, never a target.

### 7.1 Synthetic terrain with known heights

![synthetic](figures/12_relight_synthetic_grid.png)

*Figure 6. Fake terrain (craters with depth 0.2 D and rims 0.04 D on rolling ground) rendered at
20° with $n = 2$, then relit to 10°, 7°, 4° and compared with the true rendering at that sun.*

Scores outside a 64 px sun-side margin: Pearson r / shadow IoU.

| target sun | do nothing | sun shading | relighting, first version | **relighting, final** |
|---|---|---|---|---|
| 10° | 0.90 / 0.36 | 0.91 / 0.46 | 0.93 / 0.43 | **0.96 / 0.83** |
| 7° | 0.82 / 0.22 | 0.84 / 0.36 | 0.87 / 0.07 | **0.93 / 0.78** |
| 4° | 0.69 / 0.12 | 0.71 / 0.33 | 0.77 / 0.00 | **0.89 / 0.74** |

The true shadow share is 13 % at 10°, 22 % at 7° and 39 % at 4°. Synthetic terrain has no noise
and no albedo variation, so these are upper bounds; the real-pair tests are the real check.

### 7.2 Real pairs: shadow share (no alignment needed)

![calibration](figures/13_relight_calibration.png)

*Figure 7. 20 train pairs of the same ground and the same sun side, mean sun 23.8° → 11.9°. Left:
shadow share of the relit frames vs the flat-field window. Right: each version against the real
low-sun frames.*

| | shadow share |
|---|---|
| high-sun input | 1.6 % |
| sun shading | 6.1 % |
| relighting: first version → final | 4.3 % → 5.1 % → 9.7 % → **9.6 %** |
| **real low-sun frames** | **9.1 %** |

![preview](figures/08_relight_real_preview.png)

*Figure 8. Three real high-sun frames relit to the sun of a real low-sun frame of the same ground
(rightmost column; not aligned in this figure).*

### 7.3 Real pairs, aligned (no neural network)

Shadow share (7.2) only counts shadow pixels; it doesn't check whether the shadows are in the
right places. So for each pair we:

1. **Align** the relit frame onto the real low-sun frame: rescale by the ratio of the pixel sizes
   (the frames were taken from different altitudes; up to ~8 % in our pairs), then find the remaining offset
   by phase correlation. This takes the correlation between the two *real* frames from 0.08–0.59
   (unaligned) to 0.89–0.98 (aligned).
2. **Measure** on the overlap, after the same p99 normalization the model sees
   ([`landing/relight_eval.py`](../pipeline/landing/relight_eval.py)):
   - Pearson r and SSIM (structural similarity)
   - shadow IoU
   - shadow-share difference
   - median shadow length along the sun direction, relit / real (shadow length ∝ relief, so this
     measures the relief scale)
   - Wasserstein distance between the brightness histograms
3. **Fit** $n$ and the relief gain on **train** pairs; **report** on **val** pairs (different
   ground).

**Results.**

28 train pairs and 10 val pairs passed the alignment check (aligned correlation of the raw frames
≥ 0.7). Mean sun: train 24.1° → 11.8°, val 23.8° → 11.2°.

**Sensitivity on train pairs** (a grid run to see how much the photometric parameters matter;
the values are *not* adopted). The optimum is a broad plateau: $n$ = 1.5–2.5 with a relief gain of
0.75–1.0 all reach a shadow IoU of 0.64–0.67. The current defaults ($n = 2$, gain 1.0: 0.657) are
practically tied with the best ($n = 1.5$, gain 0.75: 0.666). $n = 1$ with gain ≥ 1 is clearly
worse (0.39–0.57). The flatness of this plateau supports randomizing $n$ and the gain: no single
value is clearly right, so the model should not depend on one.

**Held-out val pairs** (mean of 10; shadow share and length are relit vs real):

| method | r | SSIM | shadow IoU | shadow share diff | shadow length ratio | histogram W1 |
|---|---|---|---|---|---|---|
| do nothing | **0.932** | 0.762 | 0.211 | −13.5 pts | 1.30 | 0.110 |
| sun shading | 0.892 | 0.822 | 0.514 | −7.1 pts | **0.98** | **0.034** |
| relighting (defaults) | 0.920 | 0.848 | **0.575** | +3.9 pts | 1.18 | 0.046 |
| relighting ($n = 1.5$, gain 0.75) | 0.927 | **0.862** | 0.563 | **+2.6 pts** | 1.10 | 0.040 |

**Per pair**, relighting (defaults) vs sun shading:

| pair | sun | shadow IoU: sun shading | relighting | shadow share diff: sun shading | relighting |
|---|---|---|---|---|---|
| 0 | 25° → 10° | 0.47 | 0.41 | +4.9 | +11.1 |
| 1 | 23° → 12° | 0.65 | 0.68 | +0.5 | +1.3 |
| 2 | 25° → 10° | 0.13 | **0.63** | −61.5 | **−20.6** |
| 3 | 24° → 11° | 0.57 | 0.54 | +0.6 | +3.4 |
| 4 | 29° → 14° | 0.48 | **0.66** | −5.6 | +4.8 |
| 5 | 20° → 12° | 0.56 | **0.75** | +0.6 | +0.2 |
| 6 | 20° → 12° | 0.66 | 0.65 | −0.7 | +5.6 |
| 7 | 28° → 10° | 0.53 | 0.52 | +1.3 | +5.9 |
| 8 | 22° → 11° | 0.45 | 0.40 | −1.6 | −2.1 |
| 9 | 22° → 10° | 0.62 | 0.52 | −9.4 | **+29.2** |

Median difference (relighting − sun shading): shadow IoU −0.009, SSIM +0.005. Relighting
wins 4/10 pairs on IoU and 5/10 on SSIM.

**Interpretation.**

1. **Both augmentations make high-sun images far more like real low-sun images than doing
   nothing** (shadow IoU ≈ 0.5–0.6 vs 0.21; shadow amount off by a few points instead of 13.5).
2. **For a typical pair at 10–12° they are on par.** At that sun, most new shadow is still
   *self-shadow*, which sun shading also produces.
3. **Relighting wins where cast shadows dominate.** In pair 2, about 70 % of the real frame is
   in shadow. Relighting gets IoU 0.63, sun shading 0.13, because a shading model cannot
   create large cast shadows.
4. **Relighting sometimes overshoots** (pair 9: +29 points, pair 0: +11). The relief scale varies
   per frame, and a single global gain can't capture that. A per-frame check could catch it
   (e.g. limit the relit shadow share to a physically plausible range), or such frames could be
   skipped.
5. **The low-sun regime can't be tested on real data.** Real frames only go down to 10° sun.
   Below that, where cast shadows dominate (figure 1, table 2.3), only synthetic terrain can be
   used, and there relighting is far ahead (shadow IoU 0.74–0.78 vs 0.33–0.36), but synthetic
   terrain is idealized.

**Verdict:** the sanity check passes. Relit images are plausible, as close to real low-sun frames
as the simpler sun shading, and the only ones with realistic large cast shadows. Whether
relighting is *kept* is decided by the model alone, in the robustness evaluation
([6_results.md](6_results.md)).

## 8. Design decisions

- **No external elevation data, anywhere.** The public lunar elevation model (SLDEM2015) would
  make relighting trivial, but the labels are computed from it. Using it would be label
  leakage, also as a validation "oracle".
  Everything comes from the image.
- **Sun range 2–40°, both directions** (sections 1 and 4).
- **Whole frames, not crops** (section 6.6); normalize and split into crops only at the end.
- **Offline**: relighting is CPU-heavy (a Python loop over 512 columns, ×5 for soft shadow edges),
  so it is done once rather than inside the training loop. Two uses:
  - *step 2* (`precompute_relit.py`): 2 relit copies per training frame at random
    $e_2 \in [2°, 40°]$, split into crops, mixed into training with probability 0.5, then each
    crop is rotated on its own;
  - *step 3* (`precompute_frames.py --train`): each of the 6 frame versions of the frame-rotation dataset is relit with
    probability 0.5 *before* the rotated crop is cut from the frame, so the shadows turn with the
    terrain and there are no black corners.
- **Randomize, don't fit** the photometric parameters (design principle; `RelightRanges`).
- **Decide by model robustness:** relighting is kept only if it improves the model's robustness
  across the lighting sweep. Image similarity to the dataset is never the criterion.

## 9. Open issues and next steps

1. **Albedo** (6.9): randomize albedo after relighting, tested against a real lunar albedo map
   ([4_augmentation.md](4_augmentation.md), step 4).
2. Add a per-frame guard against overshooting relief (section 7.3, point 4), e.g. redraw the
   parameters if the relit shadow share is physically implausible for the target sun.
3. Opposite-side pairs (relight a west-lit frame to an east-lit one): a stronger test, because
   photoclinometry recovers the *signed* slope.
4. Above 40°: would need a method that removes shadows, which the image alone can't support.
5. Overexposed regions (6.5): could be inpainted from their surroundings before relighting.

The relighting is also one of the two simulators of the **lighting sweep** that scores the models
(`landing/stress.py`, like a GNC Monte Carlo dispersion analysis; [6a_validation.md](6a_validation.md),
section 1).

## Parameter reference (`RelightParams`, final defaults)

| parameter | default | meaning |
|---|---|---|
| `n` | 2.0 | brightness exponent, $I \propto \sin^n(e + s)$ |
| `floor_frac` | 0.02 | shadow floor as a fraction of the flat-ground level |
| `shadow_frac` | 0.12 | input pixels below this × flat level count as shadow |
| `flat_win` | 127 px | window of the flat-ground level (section 6.2) |
| `hp_km` | 8 km | high-pass window on the recovered relief (6.3) |
| `smooth_rows` | 5 | vertical smoothing of the relief (6.4) |
| `max_slope_deg` | 40° | slope cap (6.4) |
| `soft_deg` | 0.26° | sun-disk radius for soft shadow edges |
| `relief_gain` | 1.0 | scale on the recovered relief (6.8) |
| `floor_dims` | True | floor dims with the sun (6.1); False only for ablation |

**Randomized per relit copy** (`RelightRanges`, domain randomization):

| parameter | range | why |
|---|---|---|
| `n` | 1.0–2.0 | lunar-Lambert-like (≈ 1) to a renderer applying cos i twice (≈ 2) |
| `relief_gain` | 0.7–1.3 | photoclinometry's known relief-scale error |
| `floor_frac` | 0–0.05 | no to some indirect light in shadows |
| target sun `e2` | 2–40°, lower or higher than the source | grazing light (low-sun landings, Apollo ~5–14°) to fairly high sun; stops where raising the sun becomes inconsistent |

## Code map

| file | role |
|---|---|
| [`landing/relight.py`](../pipeline/landing/relight.py) | frames, canonicalization, forward model, inversion, relighting |
| [`landing/relight_eval.py`](../pipeline/landing/relight_eval.py) | pair finding, alignment, pair metrics |
| [`precompute_relit.py`](../pipeline/precompute_relit.py) | randomized relit copies of every frame (step 2) and the val lighting sweep |
| [`precompute_frames.py`](../pipeline/precompute_frames.py) | relit whole frames → frame rotation (step 3), and the corner-free evaluation sets |
| [`analysis/relight_synthetic_test.py`](../pipeline/analysis/relight_synthetic_test.py) | synthetic unit test |
| [`analysis/relight_real_preview.py`](../pipeline/analysis/relight_real_preview.py) | figure 8 |
| [`analysis/relight_calibrate_shadows.py`](../pipeline/analysis/relight_calibrate_shadows.py) | full parameter grid on shadow share |
| [`analysis/relight_pair_eval.py`](../pipeline/analysis/relight_pair_eval.py) | aligned pair test (section 7.3) |
| [`analysis/relight_doc_figures.py`](../pipeline/analysis/relight_doc_figures.py) | figures 1–7 and the ablation numbers |
| [`analysis/augmentation_ladder.py`](../pipeline/analysis/augmentation_ladder.py) | the step-by-step figure in [4_augmentation.md](4_augmentation.md) |

## References

- A. S. McEwen (1991), *Photometric functions for photoclinometry and other applications*, Icarus 92.
- B. Hapke (2012), *Theory of Reflectance and Emittance Spectroscopy*, 2nd ed., Cambridge University Press.
- Selene v4 release README (dataset construction, label definition, SLDEM2015 and CORTO/Blender rendering).
- Team research notes on the renderer's shader stack and on the photoclinometry literature (this repository).
