# Presentation notes (selene_iyed)

Material for the final presentation: key messages, the comparison matrix, the
state-of-the-art comparison, other approaches and future work. Numbers are measured unless a
line says "planned".

## Key messages (one per slide)

1. **Small beats big on cost, ties on accuracy.** 22k parameters reach the same hard-case AUC as
   the 188k model (0.931 vs 0.929–0.931), at 7 mJ instead of 12.5 mJ per image and 1.4× the speed.
2. **It runs on the real chip, bit for bit.** AKD1000 outputs are identical to the simulator, so
   every simulator score is a hardware score (hint #3: "not on a laptop").
3. **Test-like evaluation matters.** Plain val ranks models backwards; our low-sun, rotated val
   ranks them like the hidden test, and we choose models on it.
4. **Lighting is the next frontier.** At a 2° sun v1 drops to 0.857; physics relighting (v2) lifts
   that to 0.886 after only 4 epochs (hint #2).

## Slide: the model matrix (accuracy · speed · energy · size)

![matrix](../figures/slide_model_matrix.png)

| model | params | val hard AUC | plain val AUC (chip) | throughput | latency / frame | board power | energy / frame | NPs |
|---|---|---|---|---|---|---|---|---|
| **ours v1** | **22k** | **0.931** | 0.938 | **145 fps** | **6.9 ms** | **1.09 W** | **7.05 mJ** | 71 + HRC |
| big_relight_gen (team) | 188k | 0.929 | **0.940** | 103 fps | 9.7 ms | 1.30 W | 12.47 mJ | 65 + HRC |
| big_lowsun_gen (team) | 188k | 0.931 | 0.939 | 96 fps | 10.4 ms | 1.27 W | 13.4 mJ | 65 + HRC |
| rot_big (team) | 188k | 0.931 | 0.938 | 111 fps | 9.0 ms | 1.29 W | 12.4 mJ | 65 + HRC |
| rot (team baseline) | 14k | 0.919 | 0.927 | 167–186 fps | 5.4–6.0 ms | not reported | not reported | 69 + HRC |
| v2m / v2x / v2l (ours) | 68k / 104k / 188k | planned | planned | planned | | | | 74 / 76 / 66 |

How to read it: accuracy saturates around 0.93 on val hard, while cost grows with model size.
Our model sits at the cheap end of that frontier without losing accuracy.

Sources: our board runs (`runs/hardware/`), team runs (`reference_pipeline/docs/6_results.md`
section 6 and the Jetson logs); val hard scores re-computed on the same sets for all models.
Board power includes the idle floor; the chip's own share is lower.

## Slide: neuromorphic vs conventional hardware (state of the art)

**Planned measurement:** the same trained network (float32) on the GPU server's NVIDIA RTX A5000,
`bench_gpu.py`: batch-1 latency (one frame at a time, like a lander), batch-64 throughput,
board power from `nvidia-smi` (idle and under load), energy per frame. It's to be run when the
GPU is free (a shared GPU distorts the numbers). Optional: the same on the Jetson AGX Orin's
GPU/CPU for an embedded comparison.

What the comparison should show:

| | AKD1000 (measured) | RTX A5000 (planned) |
|---|---|---|
| precision | 4-bit weights / activations | float32 |
| latency per frame | 6.9 ms | to measure (`latency_ms_b1_median`) |
| power | 1.09 W board | to measure (`power_b1_w`, `power_b64_w`) |
| energy per frame | 7.05 mJ | to measure (`energy_mj_b1`) |
| accuracy | 0.931 val hard (4-bit) | 0.933 val hard (float, same model) |

Fairness notes for the slide: a data-centre GPU is built for throughput, not watts; its idle
power alone is far above the AKD1000's whole budget, so report both total and above-idle
energy. Batch 1 is the relevant mode for a lander, which processes frames as they arrive.

## Slide: other approaches we could try

| approach | idea | expected benefit | Akida v1 fit |
|---|---|---|---|
| v2 training (ready) | Ahmed's net + frame rotation + physics relighting | robustness at low sun (+0.03 at 2° already) | yes, 66–76 NPs |
| test-time augmentation | run 4 rotations of each frame, average the grids on the host | steadier maps, better best-cell choice | yes; 145 fps leaves room for 4 runs per frame |
| best-cell decision | choose the cell whose neighbourhood is safest (smooth the grid) instead of the single top cell | better success@1: a lander needs margin, not one pixel | host-side, free |
| knowledge distillation | train the small chip model to mimic a large float model | small-model accuracy closer to big-model accuracy | yes, training-only |
| auxiliary targets | also predict slope / clearance (in the release, not used yet) during training | richer signal, better rims and borders | training-only head, dropped at conversion |
| sun-aware input | if the lander knows the sun direction, rotate images to a canonical sun side first | removes most of the lighting-direction variance | host-side |
| multi-frame fusion | combine successive descent frames | more evidence per cell, less noise | needs sequences in the dataset |
| Akida v2 (optional track) | richer activations (GeLU, LeakyReLU), more layers | accuracy headroom | simulator only |

## Slide: future work on the dataset

| dataset improvement | why it would raise accuracy / usefulness |
|---|---|
| real renders at low sun (2–10°) and many sun azimuths | train on the test conditions instead of simulating them by relighting; our biggest drop is at grazing light |
| finer terrain (meter-scale DEM), lower altitudes | the 59 m DEM and 921 m cells hide boulders and small craters; the label is regional trafficability, not touchdown safety |
| explicit rocks, boulders, crater-aware hazards, roughness | today only slope > 7° defines a hazard; real landers fail on rocks and roughness |
| sensor and optics model (noise, blur, exposure, stray light) | closes the gap to a real camera; the current images are clean renders |
| uncertainty-aware or soft labels | the median-clearance rule makes border cells ambiguous; soft labels would stop penalising the model for them |
| more terrain types (highlands, maria, polar regions) | the test is new terrain; more variety means better generalisation |
| descent sequences | enables multi-frame fusion and coarse-to-fine landing assessment |
| real imagery for validation (e.g. orbiter images) | checks whether synthetic training transfers to real cameras |

## Slide: the application

- Role: a coarse screening step at ~19 km altitude that tells later, finer-resolution stages
  where to look. It doesn't make the final touchdown decision.
- Budget: about 1 W board power and 7 mJ per frame. A descent camera delivers a few frames per
  second; the chip handles 145, so there's room for test-time augmentation or a larger model.
- Deployability: uint8 input, one-pass mapping on the AKD1000, identical chip and simulator
  outputs, a 34 KB model file.

## Numbers to have at hand

- Milestone ≥ 0.88 val AUC: reached (0.938 on the chip).
- v1 stages on val hard: float 0.933 → PTQ 0.927 → QAT 0.931 → Akida 0.931 (QAT recovers the rounding loss).
- 3 seeds: val hard 0.9309 / 0.9304 / 0.9310 (spread 0.0006; reference rot 0.0030).
- Website hints: #1 "The Moon has no preferred 'up'" (rotation) · #2 "The Moon does not wait
  for favourable lighting" (relighting) · #3 "A model running on your laptop has not yet earned
  its seat on the spacecraft" (real-chip proof).
