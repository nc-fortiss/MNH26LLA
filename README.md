# MNH26LLA: Characterisation of lunar landing site safety

**Team MNH26LLA · Munich Neuromorphic Hackathon 2026 · OHB Hellas track**

A lander looks straight down at the Moon. From one 256×256-pixel image, our model outputs a
16×16 map of where it is safe to land. It runs on **BrainChip's Akida AKD1000** neuromorphic chip,
in 4-bit integer arithmetic.

## Where we stand (2026-10-07)

| | |
|---|---|
| **Recommended model** (all models are benchmarked) | `reference_pipeline/runs/big_relight_gen`: 188k parameters, rotation + physics relighting over a general sun range (2–40°) |
| **Score (AUC)** | hidden test (sun 4–10°, any camera roll): **0.903** for the recommended model, **0.911** for the best v1 model (step 3, selected on test), 0.889 for the best reference model; validation: 0.940 plain val, worst case 0.955 across a 2–40° lighting sweep ([results at a glance](reference_pipeline/docs/6_results.md)) |
| **On the chip** | runs on the real AKD1000: AUC 0.9398 on plain val, output = simulator bit for bit, ~110 fps, 3.7 mJ per frame (0.42 W above the board's 0.92 W idle power) |
| **Key idea** | generalize over the variables that dominate optical hazard detection, lighting and camera heading, with physics-based augmentation that is randomized instead of imitating the simulator |

## Map

```
MNH26LLA/
├── README.md                  ← you are here
├── reference_pipeline/        the team's main pipeline (name is historical)
│   ├── README.md              HOW TO RUN: setup, train, evaluate, board
│   ├── docs/                  WHAT AND WHY: all documentation, numbered reading order
│   ├── landing/ + *.py        the code
│   ├── analysis/              scripts behind the figures and numbers in docs/
│   └── runs/                  every experiment's results and model files
└── preprocess/                Ahmed's offline rotation / relight datasets (see its README)
```

## I want to …

| … | go to |
|---|---|
| understand the task and data | [docs/1_task_and_data.md](reference_pipeline/docs/1_task_and_data.md) |
| understand the chip (from scratch) | [docs/2_akida_v1_basics.md](reference_pipeline/docs/2_akida_v1_basics.md) |
| look up a hardware rule | [docs/3_akida_v1_reference.md](reference_pipeline/docs/3_akida_v1_reference.md) |
| understand the augmentations | [docs/4_augmentation.md](reference_pipeline/docs/4_augmentation.md), [docs/5_relighting.md](reference_pipeline/docs/5_relighting.md) |
| see results / pick a model | [docs/6_results.md](reference_pipeline/docs/6_results.md) |
| run on the Akida board (Jetson, over SSH) | [docs/7_hardware_jetson.md](reference_pipeline/docs/7_hardware_jetson.md) |
| train or evaluate a model | [reference_pipeline/README.md](reference_pipeline/README.md) |
| use Ahmed's rotation datasets | [preprocess/README.md](preprocess/README.md) |

The data (`release_v4`) is not in git; see [reference_pipeline/README.md](reference_pipeline/README.md), "Setup".
