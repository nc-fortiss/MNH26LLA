# Documentation

Numbered in reading order. Each document starts with a short box: what it answers, who should
read it, and how current it is.

| # | document | answers | read if |
|---|---|---|---|
| 1 | [Task and data](1_task_and_data.md) | What must the model do? What's in the data? Which variables must it generalize over? | you're new: start here |
| 2 | [Akida v1 basics](2_akida_v1_basics.md) | What is this chip, and why does it limit our model (4-bit, ReLU caps, no skip connections …)? | you're new to neural networks or neuromorphic hardware |
| 3 | [Akida v1 reference](3_akida_v1_reference.md) | Exact layer limits, quantization rules, NP budget, measured mapping costs, gotchas | you design or debug a model |
| 4 | [Augmentation](4_augmentation.md) | How do we generalize over camera heading and sun elevation? The steps in order: rotation (crop rotation and frame rotation), two lighting engines, both combined, albedo next | you train models, or prepare the story for the pitch |
| 5 | [Physics relighting](5_relighting.md) | The relighting method in depth: theory, practical fixes, validation | you work on relighting, or want the research write-up |
| 6 | [**Results at a glance**](6_results.md) | The recommended model, the key numbers on val, the hidden test and the chip, in one page | you need the short version |
| 6a | [Validation and robustness](6a_validation.md) | How we evaluate; the augmentation steps, seeds, albedo, v1 vs v2 vs reference models, mission metrics on val | you want the evidence |
| 6b | [Hidden test](6b_test.md) | Every model on the hidden test, by condition; did our validation predict it; the chip on test | you need test numbers |
| 6c | [Hardware and power](6c_hardware_power.md) | Chip accuracy and speed, power and idle floor, map modes, GPU baseline | you need a hardware or power number |
| 7 | [Hardware: Jetson + AKD1000](7_hardware_jetson.md) | How to run our models on the board, and what it measured | you're at the Jetson |
| 8 | [Known orbit, events, other sensors](8_sequences_events_sensors.md) | What can a spacecraft in a steady orbit gain from its known trajectory and repeat passes (stereo, photometric stereo, map fusion), from event cameras and from other sensors; which advantages only appear in the descent (literature review) | you work on the concept or the pitch |

**Reading paths**
- *Quick overview (10 min):* the [repo README](../README.md) → 1 → 6
- *Newcomer to the field:* 1 → 2 → 4 → 6
- *Model work:* 3 → 4 → 6
- *Pitch preparation:* 1 → 6 → 5 (design principle, figures)

`figures/` holds all figures; each figure caption names the script in `../analysis/` that produced it.
