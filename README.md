# MNH26LLA: Characterisation of lunar landing site safety

**Team MNH26LLA · Munich Neuromorphic Hackathon 2026 · OHB Hellas track**

A spacecraft in a low lunar orbit (~19 km) looks straight down at the Moon. From one
256×256-pixel image, our model outputs a 16×16 map of where it is safe to land. It runs on
**BrainChip's Akida AKD1000** neuromorphic chip, in 4-bit integer arithmetic.

## Where we stand (2026-10-08, after the hidden test)

| | |
|---|---|
| **Recommended model** (all models are benchmarked) | `pipeline/runs/big_relight_gen`: 188k parameters, rotation + physics relighting over a general sun range (2–40°) |
| **Score (AUC)** | hidden test (sun 4–10°, any camera roll): **0.903** for the recommended model, **0.911** for the best v1 model (step 3, selected on test), 0.889 for the best reference model; validation: 0.940 plain val, worst case 0.955 across a 2–40° lighting sweep ([results at a glance](docs/6_results.md)) |
| **On the chip** | every v1 model runs on the real AKD1000 with exactly the simulator's outputs (hidden test included), ~110 fps for the recommended model; 3.7 mJ per frame, ≈ 1 W for the whole board at 10 frames per second |
| **Key idea** | generalize over the variables that dominate optical hazard detection, lighting and camera heading, with physics-based augmentation that is randomized instead of imitating the simulator |

## Map

```
MNH26LLA/
├── README.md         ← you are here
├── docs/             WHAT AND WHY: all project documentation, numbered reading order (index: docs/README.md)
├── pipeline/         our code (Akida v1): HOW TO RUN in pipeline/README.md
│   ├── landing/ + *.py   data, augmentation, model, evaluation, chip tools
│   ├── analysis/         scripts behind every figure and number in docs/
│   ├── setup/            environments (WSL, GPU server) and the scripts that started each run
│   └── runs/             every experiment's results and model files (weights stay local)
├── akida_v2/         the Akida v2 variant, simulation only (own README and docs)
├── preprocess/       offline datasets: frame rotation and contrast relighting, by Ahmed (own README)
└── Presentations/    the pitch (SELENE_final_pitch.pptx) and an earlier team draft
```

## I want to …

| … | go to |
|---|---|
| understand the task and data | [docs/1_task_and_data.md](docs/1_task_and_data.md) |
| understand the chip (from scratch) | [docs/2_akida_v1_basics.md](docs/2_akida_v1_basics.md) |
| look up a hardware rule | [docs/3_akida_v1_reference.md](docs/3_akida_v1_reference.md) |
| understand the augmentations | [docs/4_augmentation.md](docs/4_augmentation.md), [docs/5_relighting.md](docs/5_relighting.md) |
| see the results in one page | [docs/6_results.md](docs/6_results.md) |
| … the evidence on val, the hidden test, or hardware and power | [6a](docs/6a_validation.md), [6b](docs/6b_test.md), [6c](docs/6c_hardware_power.md) |
| run on the Akida board (Jetson, over SSH) | [docs/7_hardware_jetson.md](docs/7_hardware_jetson.md) |
| think beyond single images (known orbit, event cameras, other sensors) | [docs/8_sequences_events_sensors.md](docs/8_sequences_events_sensors.md) |
| see every document with a short description | [docs/README.md](docs/README.md) |
| see the final pitch | [Presentations/SELENE_final_pitch.pptx](Presentations/SELENE_final_pitch.pptx) |
| train or evaluate a model | [pipeline/README.md](pipeline/README.md) |
| build the frame-rotation datasets | [preprocess/README.md](preprocess/README.md) |

The data (`release_v4`) is not in git; see [pipeline/README.md](pipeline/README.md), "Setup".
