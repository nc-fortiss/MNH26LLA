# 6b · Hidden test: every model on unseen data

> **Answers:** how every model (v1 steps and seeds, v2, the organizers' reference models) scores on the hidden test, under which conditions it fails, whether our validation predicted the result, and how the chip did.
> **Read if:** you need test numbers. Overview: [6_results.md](6_results.md); the val evidence: [6a_validation.md](6a_validation.md).
> **Status:** 2026-10-08, the day the test labels were released. Tables and figures: `analysis/collect_test.py`, `analysis/test_report.py`, `analysis/mission_metrics.py --split test`.

## 1. The test set and how it was scored

- **3,360 crops** (840 frames), sun **4–10°**, camera roll anywhere in **0–360°**, every cell
  labelled. That is low sun *and* any heading at once, both outside the training data (10–30°,
  roll 0°).
- **v1 models (26) ran on the real AKD1000** (`run_on_akida.py --split test`, 87–216 fps). For the
  recommended model the chip's outputs were compared with the simulator on the Jetson: identical.
  The laptop's simulator gives the same AUCs to 4 decimals; its outputs differ slightly from the
  Jetson's because numpy 2.1 (x86) and 2.4 (ARM) round a few input pixels of ~23 % of the crops
  differently by one grey level when normalizing.
- **v2 models (12) and reference models (9)** ran in the Akida simulator (v2 doesn't run on the v1
  chip; the reference models were scored the same way for a common footing).
- **Recommended model** (named from val before the test data, [6a](6a_validation.md)):
  `big_relight_gen`. Everything else is reported for comparison; with 47 models, the best test
  score is optimistically biased and is labelled as selected on test.

## 2. The steps on test

![steps on test](figures/18_test_steps.png)

*Figure 1. The augmentation steps of the big v1 model on the hidden test: mean over three seeds
where they exist (whiskers: seed range). Lines: the best v2 and the best reference model.*

| step | run | test AUC (3 seeds) | test recall @ 1 % FP |
|---|---|---|---|
| 0 | `big_noaug` | 0.854 | 0.189 |
| 1 | `rot_big` (rotation, ours) | 0.896 (0.894–0.897) | 0.240 |
| 1 | `big_rotframe` (rotation cut from the frame, Ahmed's) | 0.907 (0.903–0.909) | 0.259 |
| 2 | **`big_relight_gen`** (+ physics relighting) | 0.901 (0.900–0.903) | 0.244 |
| 3 | `big_rotframe_relight` (relit frames + frame rotation) | **0.911 (0.909–0.913)** | **0.277** |
| 4 | `big_relight_gen_albedo` / `big_rotframe_relight_albedo` | 0.898 / 0.909 | 0.246 / 0.270 |
| – | best v2 (`v2_context`, `v2_stem7`) | 0.911 | 0.284 |
| – | best reference (`ref_rot_seed0`) | 0.889 | 0.210 |

## 3. By condition

![conditions](figures/20_test_conditions.png)

*Figure 2. Test AUC by sun elevation (left; ~1,100 crops per band) and by camera roll, as the
distance to the nearest axis-aligned heading (right; 0° = the image grid lines up with the sun
direction of the training data, 45° = diagonal).*

| model | sun 4–6° | sun 6–8° | sun 8–10° | near 0/90/180/270° | 15–30° off | 30–45° off (diagonal) |
|---|---|---|---|---|---|---|
| `big_noaug` | 0.825 | 0.863 | 0.879 | 0.847 | 0.857 | 0.860 |
| `rot_big` | 0.879 | 0.904 | 0.908 | 0.893 | 0.896 | 0.893 |
| `big_rotframe` | 0.899 | 0.917 | 0.920 | 0.910 | 0.910 | 0.906 |
| `big_relight_gen` | 0.896 | 0.906 | 0.907 | 0.902 | 0.903 | 0.904 |
| `big_rotframe_relight` | 0.903 | 0.913 | 0.915 | 0.910 | 0.911 | 0.911 |
| `big_relight_gen_albedo` | 0.890 | 0.902 | 0.903 | 0.898 | 0.898 | 0.900 |
| `big_rotframe_relight_albedo` | 0.902 | 0.912 | 0.913 | 0.909 | 0.910 | 0.909 |
| `v2_res_gelu` | 0.903 | 0.913 | 0.915 | 0.910 | 0.909 | 0.912 |
| `ref_none_seed0` | 0.879 | 0.897 | 0.898 | 0.884 | 0.888 | 0.888 |
| `ref_rot_seed0` | 0.877 | 0.897 | 0.900 | 0.888 | 0.889 | 0.890 |

## 4. Did our validation predict the test?

![val vs test](figures/19_val_vs_test.png)

*Figure 3. Every model is one point: a val measure (x) against its hidden-test AUC (y).*

Spearman rank correlation with test AUC over all 47 models: **plain val ρ = 0.83**, val rotated
ρ = 0.78, worst lighting case on the unseen simulator ρ = 0.73. All three predict the test well;
plain val, which uses the organizers' own renderer, predicts it best.

## 5. Mission metrics on test

The threshold for 1 % false positives was fixed per model on plain val and applied unchanged.
Columns as in [6a](6a_validation.md), section 5; per model in the table below.

- **The false-positive rate does not hold at low sun.** Every lighting-augmented big model calls
  more hazards safe than on val: **1.9–2.8 %** instead of 1 %. Models without lighting
  augmentation stay at 0.3–1.2 % but become so cautious that they divert in **37–60 %** of the
  images (lighting-augmented: 25–31 %).
- When a site is offered it is hazardous in 0.7–2.7 % of the images; the top-scored cell is safe in
  80–90 %.
- For a mission this means: a threshold calibrated in one lighting regime doesn't transfer. The
  lander knows the sun elevation, so the threshold should be calibrated per sun-elevation band.

## 6. What the test says

1. **The test is harder than every val set:** every model loses 0.03–0.09 against plain val; the
   best reaches 0.913.
2. **The augmentation ladder holds:** no augmentation 0.854 → rotation 0.896–0.907 → rotation +
   lighting up to 0.911. Every big v1 model with augmentation beats every reference model
   (0.846–0.889).
3. **Frame-based rotation is the biggest single gain:** +0.011 over our crop rotation (three seeds
   each), larger than on val. Combined with physics relighting on whole frames (step 3) it gives
   the best v1 model, **0.911**, equal to the best v2 model.
4. **Lighting augmentation adds less on test than on our simulators** (+0.004 to +0.005 on top of
   rotation), but it is where it counts: at 4–6° sun it lifts `rot_big` 0.879 → 0.896, and it
   flattens the drop toward low sun. Camera roll doesn't matter for any rotated model (flat
   lines in figure 2): rotation solves the heading completely; low sun is what remains.
5. **Albedo randomization doesn't help here** (−0.002 to −0.005): the test is rendered with uniform
   albedo, so there is nothing to be robust to; its value is for real imagery ([6a](6a_validation.md)).
6. **Our recommended model scores 0.903** (rank 22 of 47; 0.901 over three seeds): above every
   reference model and every small model, 0.010 below step 3. Our selection rule ranked robustness
   on our own lighting simulators above plain val; on this test, plain val was the better guide
   (it picked step 3 over step 2 by +0.006, the test by +0.010). The simulators overstate how much
   physics relighting adds compared with the frame-based pipeline's cleaner crops and labels.
7. **Our general sun range cost a little on this particular test:** the earlier `big_relight`
   (relit to 3–15°) scores 0.909, the general `big_relight_gen` (2–40°) 0.903. We chose the
   general range deliberately, without targeting any operating condition ([4](4_augmentation.md)).
8. **v2:** 0.900–0.911. `v2_port` (our v1 network on v2 layers) scores 0.900, like
   `big_relight_gen`; the v2 features (8 bit, GELU, depth, context) add 0.006–0.011.

## 7. Every model

Sorted by test AUC; seeds `_s1`, `_s2` are separate rows. "Worst lighting (unseen sim.)" is the
val-side robustness measure of [6a](6a_validation.md); "scored on" says whether the test ran on the
real chip or in the simulator. Mission columns: threshold fixed on plain val (section 5).

| rank | model | family | scored on | plain val | val rotated | worst lighting (unseen sim.) | **test AUC** | test recall @ 1 % FP | test FP rate at val threshold | best site safe | wrong site | divert |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `big_rotframe_relight_s1` | v1 | chip | 0.946 | 0.966 | 0.953 | **0.913** | 0.283 | 2.7% | 89.2% | 1.6% | 24.9% |
| 2 | `v2_context` | v2 | simulator | 0.949 | 0.973 | 0.955 | **0.911** | 0.284 | 2.2% | 90.0% | 1.2% | 26.6% |
| 3 | `v2_stem7` | v2 | simulator | 0.946 | 0.972 | 0.956 | **0.911** | 0.281 | 2.8% | 90.1% | 1.4% | 24.3% |
| 4 | `big_rotframe_relight` | v1 | chip | 0.945 | 0.966 | 0.950 | **0.911** | 0.272 | 2.6% | 88.2% | 2.0% | 25.8% |
| 5 | `v2_res_gelu` | v2 | simulator | 0.946 | 0.972 | 0.955 | **0.910** | 0.274 | 2.6% | 89.3% | 1.5% | 24.4% |
| 6 | `big_relight` | v1 | chip | 0.940 | 0.968 | 0.955 | **0.909** | 0.264 | 2.5% | 89.6% | 1.5% | 25.6% |
| 7 | `v2_res_gelu_s1` | v2 | simulator | 0.945 | 0.972 | 0.955 | **0.909** | 0.271 | 2.6% | 89.8% | 1.4% | 24.5% |
| 8 | `big_rotframe_relight_albedo` | v1 | chip | 0.944 | 0.964 | 0.953 | **0.909** | 0.270 | 2.5% | 87.9% | 1.7% | 27.7% |
| 9 | `big_rotframe_relight_s2` | v1 | chip | 0.944 | 0.965 | 0.952 | **0.909** | 0.277 | 2.5% | 87.5% | 1.6% | 27.2% |
| 10 | `v2_invres` | v2 | simulator | 0.946 | 0.972 | 0.955 | **0.909** | 0.267 | 2.5% | 89.5% | 1.4% | 24.7% |
| 11 | `big_rotframe` | v1 | chip | 0.945 | 0.966 | 0.800 | **0.909** | 0.260 | 0.9% | 87.5% | 0.9% | 39.5% |
| 12 | `big_rotframe_s1` | v1 | chip | 0.946 | 0.966 | 0.834 | **0.909** | 0.261 | 1.1% | 87.5% | 1.0% | 37.2% |
| 13 | `v2_silu` | v2 | simulator | 0.944 | 0.970 | 0.953 | **0.908** | 0.267 | 2.4% | 90.0% | 1.4% | 23.8% |
| 14 | `v2_res_skip` | v2 | simulator | 0.946 | 0.972 | 0.956 | **0.908** | 0.265 | 2.7% | 89.8% | 1.5% | 25.0% |
| 15 | `v2_res` | v2 | simulator | 0.945 | 0.972 | 0.956 | **0.908** | 0.266 | 2.7% | 90.0% | 1.6% | 25.5% |
| 16 | `v2_gelu` | v2 | simulator | 0.944 | 0.970 | 0.954 | **0.907** | 0.260 | 2.6% | 90.0% | 1.8% | 23.3% |
| 17 | `v2_plain6` | v2 | simulator | 0.944 | 0.971 | 0.956 | **0.906** | 0.265 | 2.5% | 89.0% | 1.5% | 26.6% |
| 18 | `v2_8bit` | v2 | simulator | 0.943 | 0.969 | 0.955 | **0.906** | 0.254 | 2.7% | 89.6% | 1.6% | 23.6% |
| 19 | `big_lowsun` | v1 | chip | 0.939 | 0.968 | 0.908 | **0.905** | 0.263 | 1.9% | 88.6% | 1.4% | 30.0% |
| 20 | `big_lowsun_gen` | v1 | chip | 0.939 | 0.968 | 0.922 | **0.904** | 0.253 | 2.1% | 88.5% | 1.8% | 30.6% |
| 21 | `big_rotframe_s2` | v1 | chip | 0.946 | 0.966 | 0.802 | **0.903** | 0.256 | 1.1% | 86.5% | 1.0% | 37.2% |
| 22 | **`big_relight_gen`** | v1 | chip | 0.940 | 0.968 | 0.955 | **0.903** | 0.250 | 2.7% | 88.6% | 1.8% | 25.5% |
| 23 | `big_relight_gen_s1` | v1 | chip | 0.939 | 0.968 | 0.954 | **0.901** | 0.240 | 2.5% | 89.1% | 1.6% | 27.0% |
| 24 | `v2_port` | v2 | simulator | 0.939 | 0.968 | 0.954 | **0.900** | 0.240 | 2.7% | 88.6% | 1.7% | 27.6% |
| 25 | `big_relight_gen_s2` | v1 | chip | 0.939 | 0.967 | 0.954 | **0.900** | 0.243 | 2.8% | 87.3% | 2.0% | 28.6% |
| 26 | `rot90` | v1 | chip | 0.934 | 0.952 | 0.809 | **0.899** | 0.228 | 0.8% | 85.7% | 1.5% | 36.8% |
| 27 | `big_relight_gen_albedo` | v1 | chip | 0.939 | 0.967 | 0.951 | **0.898** | 0.246 | 2.7% | 87.2% | 2.2% | 29.5% |
| 28 | `rot_big_s2` | v1 | chip | 0.937 | 0.967 | 0.912 | **0.897** | 0.241 | 0.9% | 86.5% | 1.1% | 38.5% |
| 29 | `rot_big_s1` | v1 | chip | 0.938 | 0.968 | 0.901 | **0.896** | 0.237 | 0.9% | 86.1% | 1.4% | 40.2% |
| 30 | `rot_lowsun` | v1 | chip | 0.925 | 0.958 | 0.882 | **0.895** | 0.221 | 2.3% | 88.0% | 1.9% | 27.0% |
| 31 | `rot_relight` | v1 | chip | 0.927 | 0.958 | 0.945 | **0.895** | 0.215 | 2.3% | 85.7% | 2.7% | 25.2% |
| 32 | `rot_big` | v1 | chip | 0.938 | 0.967 | 0.785 | **0.894** | 0.242 | 1.0% | 85.8% | 1.5% | 38.6% |
| 33 | `rot_lowsun315` | v1 | chip | 0.926 | 0.958 | 0.913 | **0.893** | 0.206 | 2.4% | 87.5% | 2.4% | 28.7% |
| 34 | `rot_ctx2` | v1 | chip | 0.935 | 0.965 | 0.832 | **0.891** | 0.226 | 1.2% | 85.4% | 1.4% | 40.0% |
| 35 | `rot_s1` | v1 | chip | 0.926 | 0.958 | 0.850 | **0.889** | 0.206 | 0.3% | 84.6% | 1.4% | 49.6% |
| 36 | `ref_rot_seed0` | reference | simulator | 0.930 | 0.960 | 0.899 | **0.889** | 0.210 | 0.5% | 85.6% | 1.4% | 45.4% |
| 37 | `ref_rot_seed1` | reference | simulator | 0.923 | 0.958 | 0.889 | **0.889** | 0.215 | 0.3% | 84.2% | 1.3% | 55.7% |
| 38 | `ref_none_seed0` | reference | simulator | 0.938 | 0.927 | 0.673 | **0.887** | 0.210 | 0.3% | 85.2% | 1.5% | 49.5% |
| 39 | `ref_rot_seed2` | reference | simulator | 0.928 | 0.960 | 0.792 | **0.886** | 0.200 | 0.4% | 85.1% | 1.3% | 56.8% |
| 40 | `ref_rot_noise_seed2` | reference | simulator | 0.916 | 0.951 | 0.906 | **0.885** | 0.219 | 0.8% | 85.7% | 1.3% | 48.3% |
| 41 | `rot` | v1 | chip | 0.927 | 0.958 | 0.800 | **0.884** | 0.214 | 0.4% | 83.5% | 1.5% | 45.0% |
| 42 | `ref_rot_noise_seed1` | reference | simulator | 0.919 | 0.954 | 0.896 | **0.880** | 0.208 | 0.7% | 83.8% | 1.2% | 50.1% |
| 43 | `ref_rot_noise_seed0` | reference | simulator | 0.914 | 0.950 | 0.890 | **0.874** | 0.196 | 1.0% | 84.6% | 1.4% | 51.3% |
| 44 | `noaug` | v1 | chip | 0.936 | 0.933 | 0.669 | **0.871** | 0.191 | 0.3% | 83.8% | 1.4% | 55.3% |
| 45 | `big_noaug` | v1 | chip | 0.941 | 0.931 | 0.599 | **0.854** | 0.189 | 0.4% | 82.6% | 1.6% | 54.2% |
| 46 | `ref_none_seed2` | reference | simulator | 0.936 | 0.921 | 0.576 | **0.850** | 0.202 | 0.3% | 79.7% | 1.1% | 52.5% |
| 47 | `ref_none_seed1` | reference | simulator | 0.938 | 0.903 | 0.649 | **0.846** | 0.177 | 0.4% | 84.8% | 0.7% | 60.1% |
