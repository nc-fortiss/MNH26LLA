# 6 · Results at a glance

> **Answers:** what our models achieve on validation, on the hidden test and on the real chip, and what we learned, on one page.
> **Read if:** you need the short version. Every number here comes from the three detailed results documents: [6a · validation and robustness](6a_validation.md), [6b · hidden test](6b_test.md), [6c · hardware and power](6c_hardware_power.md).
> **Status:** 2026-10-08, after the hidden test.

## Key models

Seed 0 of each run. "Worst lighting" is the worst case of our lighting sweep (2–40° sun) on the
simulator the model was *not* trained with; "real albedo" is rotated val times real lunar albedo.
v1 models ran on the real AKD1000, v2 and reference models in the Akida simulator (identical to
the chip for v1).

| model | step | plain val | val rotated | worst lighting | real albedo | **hidden test AUC** | test recall @ 1 % FP |
|---|---|---|---|---|---|---|---|
| `big_noaug` | 0 · no augmentation | 0.941 | 0.931 | 0.599 | 0.920 | 0.854 | 0.189 |
| `rot_big` | 1 · rotation (ours) | 0.938 | 0.967 | 0.785 | 0.961 | 0.894 | 0.242 |
| `big_rotframe` | 1 · rotation cut from the frame (Ahmed's) | 0.945 | 0.966 | 0.800 | 0.959 | 0.909 | 0.260 |
| **`big_relight_gen`** | 2 · + physics relighting (**recommended before the test**) | 0.940 | **0.968** | **0.955** | 0.961 | 0.903 | 0.250 |
| `big_rotframe_relight` | 3 · relit frames + frame rotation | 0.945 | 0.966 | 0.950 | 0.958 | **0.911** | 0.272 |
| `big_relight_gen_albedo` | 4 · step 2 + albedo | 0.939 | 0.967 | 0.951 | **0.964** | 0.898 | 0.246 |
| `v2_context` | best Akida v2 model (simulation only) | 0.949 | 0.973 | 0.955 | 0.966 | 0.911 | 0.284 |
| `ref_rot_seed0` | best organizers' reference model | 0.930 | 0.960 | 0.899 | 0.954 | 0.889 | 0.210 |
| `rot` | small model (14k parameters), rotation | 0.927 | 0.958 | 0.800 | 0.951 | 0.884 | 0.214 |

All 47 models on the test: [6b](6b_test.md), section 7. Seeds: the step 1–3 differences above hold
over three seeds each ([6a](6a_validation.md), [6b](6b_test.md)).

## What we learned

1. **The augmentation ladder works on unseen data.** The hidden test (sun 4–10°, any camera roll)
   goes from 0.854 without augmentation to **0.911** with frame-based rotation and physics
   relighting (three-seed mean). Every augmented big v1 model beats every reference model
   (0.846–0.889).
2. **Camera roll is solved; low sun is what remains.** Every rotated model scores the same at any
   roll angle; all models are weakest at 4–6° sun, and lighting augmentation narrows that gap.
3. **Our validation predicted the test well, our weighting slightly less.** Plain val, rotated val
   and the lighting sweep all rank the 47 models like the test does (Spearman ρ 0.73–0.83). Our
   selection rule put robustness on our own lighting simulators before plain val and recommended
   step 2 (test 0.903); step 3, which plain val favoured, scored 0.010 higher. Our simulators
   overstate what relighting adds compared with the frame-based pipeline.
4. **Albedo is a blind spot of every model trained without it**, v1, v2 and reference alike; albedo
   randomization halves the loss. The test is rendered with uniform albedo, so it can't show this.
5. **Safety thresholds don't transfer between lighting regimes.** A threshold fixed on val for 1 %
   hazards-called-safe lets 2–3 % through on the low-sun test: calibrate per sun-elevation band.
6. **Hardware:** every v1 model runs on the AKD1000 with exactly the simulator's outputs, at
   87–216 fps. The recommended model needs **3.7 mJ per frame** (0.42 W above the board's 0.92 W
   idle). The Jetson's GPU runs the same network with less energy per frame at full load, but its
   module idles at 7.1 W ([6c](6c_hardware_power.md)).

## Where the method-level evidence lives
- The augmentation steps and how they build on each other: [4_augmentation.md](4_augmentation.md)
- How realistic the relit images are (synthetic terrain, real image pairs): [5_relighting.md](5_relighting.md), section 7
- Hardware limits and NP measurements: [3_akida_v1_reference.md](3_akida_v1_reference.md)
