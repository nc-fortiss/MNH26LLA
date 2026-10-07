# Documentation

Numbered in reading order. Each document starts with a short box: what it answers, who should
read it, and how current it is.

| # | document | answers | read if |
|---|---|---|---|
| 1 | [Task and data](1_task_and_data.md) | What must the model do? What's in the data? How does the test differ? | you're new: start here |
| 2 | [Akida v1 basics](2_akida_v1_basics.md) | What is this chip, and why does it limit our model (4-bit, ReLU caps, no skip connections …)? | you're new to neural networks or neuromorphic hardware |
| 3 | [Akida v1 reference](3_akida_v1_reference.md) | Exact layer limits, quantization rules, NP budget, measured mapping costs, gotchas | you design or debug a model |
| 4 | [Augmentation](4_augmentation.md) | How do we prepare for low sun and camera roll? Rotation, low-sun shading, Ahmed's datasets | you train models |
| 5 | [Physics relighting](5_relighting.md) | The relighting method in depth: theory, practical fixes, validation | you work on relighting, or want the research write-up |
| 6 | [**Results**](6_results.md) | Every model's scores, the submission candidate, hardware measurements | you need a number |
| 7 | [Hardware: Jetson + AKD1000](7_hardware_jetson.md) | How to run our models on the board, and what it measured | you're at the Jetson |

**Reading paths**
- *Quick overview (10 min):* the [repo README](../../README.md) → 1 → 6
- *Newcomer to the field:* 1 → 2 → 4 → 6
- *Model work:* 3 → 4 → 6
- *Pitch preparation:* 1 → 6 → 5 (design principle, figures)

`figures/` holds all figures; each figure caption names the script in `../analysis/` that produced it.
