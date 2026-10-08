# selene_iyed: technical documentation

Status 2026-10-08. v1 trained (3 seeds) and measured on the AKD1000; v2 implemented and verified
end to end, not yet trained at full length. All numbers below are measured; where a number comes
from a teammate's run, the source is named.

Contents: [1 Task](#1-task-and-constraints) · [2 Data findings](#2-what-we-found-in-the-data) ·
[3 Input](#3-input-preprocessing) · [4 Augmentation](#4-augmentation) ·
[5 Evaluation](#5-evaluation-sets-and-model-selection) · [6 Models](#6-models) ·
[7 Training chain](#7-training-chain-float--ptq--qat--akida) · [8 Results](#8-results) ·
[9 On the chip](#9-on-the-real-chip) · [10 Lessons](#10-problems-we-hit-and-their-fixes) ·
[11 Running it](#11-running-it) · [12 Files](#12-files)

## 1. Task and constraints

- Input: one 256×256 crop of a synthetic lunar descent image (float16 radiance), ~57.6 m/px,
  19.4 km altitude. Output: 16×16 grid, one "landable" score per ~921 m cell.
- Label: landable if the median clearance (largest hazard-free circle, hazard = slope > 7°) over
  the cell is ≥ 500 m. Derived from the DEM, so it doesn't depend on lighting, and it's
  non-local: flat ground next to a crater rim can be unsafe.
- Scoring (website): per-cell AUC (milestone ≥ 0.88 on val), quality of the single best cell
  (we use success@1), generalisation to unseen conditions, Akida V1 feasibility; efficiency
  secondary.
- Hidden test: new terrain, sun 4–10° (train/val 10–30°), random camera roll (train/val 0°).
- Hardware: BrainChip AKD1000 (Akida v1): uint8 input with 1 or 3 channels and height ≤ 256,
  bounded ReLU only, 4-bit weights/activations (8-bit first layer), separable/standard convs
  with fixed kernel and stride rules, 78 NPs.

## 2. What we found in the data

| finding | number | consequence |
|---|---|---|
| Per-crop brightness spread | 99th percentile varies 130× | normalise every crop by its own p99 |
| Crops of one frame | quadrants 0 1 / 2 3, row-major (verified on raw seams) | frames can be stitched back (v2) |
| Sun direction in train/val | azimuth only ≈ 90° or ≈ 270°, roll 0°: shadows only left/right | rotation is essential |
| Shadow vs sun | pure-black pixels 0.5 % at 25–30°, 5.2 % at 10–15° | the 4–10° test is darker than anything seen |
| Shadow detail in uint8 | 14 grey levels inside shadows (linear) | gamma 0.5 → 58 levels |
| Plain val vs test (README §5) | ranks augmentation arms backwards (Spearman −0.5) | don't select robustness on plain val |
| Our val hard (sun < 15°, rotated) | ranks the 3 reference arms like the test: rot .921 > rot_noise .912 > none .874 | val hard is our selection set |
| Non-learned "smoothness" score | AUC 0.57 (gradient) / 0.74 (per-cell std) | floor any model must clear |

## 3. Input preprocessing

`preprocess.py`, numpy only, used identically for training, PTQ calibration, QAT and the chip:
float crop → divide by its own 99th percentile → clip to [0, 1] → `x ** 0.5` (gamma) → ×255 →
round → uint8. The network starts with `Input(uint8)` + `Rescaling(1/255)`, folded into the first
layer at conversion. The QAT-vs-Akida output correlation (0.993) confirms that the chip sees
the same input as training. The v3 reference model lost 0.10 AUC by getting this wrong.

## 4. Augmentation

All geometric augmentations move the 16×16 labels with the image; cells without trustworthy
labels get `valid = 0` and are ignored by the loss.

| | v1 (`train.py`) | v2 (`train_v2.py`) |
|---|---|---|
| rotation | any angle, crop rotated alone; corners mirrored and ignored (~20 % of cells) | any angle, cut from the stitched 512×512 frame (Ahmed): every pixel is real ground; soft75 rule ignores only unclear border cells (17.5 %) |
| flips | left-right, 50 % | same |
| lighting | random gamma 0.7–2.0 + black point 0–0.10 on 50 % (calibrated: 3–6.5 % black on 10–12° crops) | physics relighting of the whole frame to a random 2–40° sun on 50 % (k-hesselmann's `relight.py`, photometry randomised), plus milder contrast on 30 % |
| generation | 10 augmented copies of the train set, made once on 12 CPU workers, cycled per epoch | same; relighting is fast enough on the fly (0.07 s/frame) |

Test results for the augmentations (`python augment.py`): 0°/360° rotation is the identity;
90° steps equal `np.rot90` for image and labels (crop and frame versions); labels stay glued to
the image at 50 random angles; flips are exact and self-inverse.

## 5. Evaluation sets and model selection

`make_val_sets.py` builds uint8 sets once, with seeded angles (seed 2026), so every model is
scored on identical images:

| set | content | role |
|---|---|---|
| `val_clean` | 1,544 val crops as released | official milestone (≥ 0.88) |
| `val_rot` | each crop at a fixed random angle | rotation robustness |
| `val_hard` | sun < 15° only (416 crops), rotated | closest real data to the test; v1 selection |
| `relit_e2 … relit_e40` (`--sweep`) | val frames physically relit to 2, 5, 10, 20, 30, 40°, then rotated like `val_rot` | lighting stress test (method as k-hesselmann's `stress.py`) |

v2 selects the epoch on `(val_hard + mean sweep AUC) / 2`. Scoring is in `evaluate.py`: AUC by
the rank formula with ties averaged (checked against brute force), success@1 = share of crops
whose highest-scoring valid cell is really landable.

## 6. Models

| | v1 | v2m | v2x | v2l |
|---|---|---|---|---|
| downsampling | conv s2, conv + max-pool, 2× separable + max-pool | conv s2, 3× separable s2 | same | same, wider |
| widths | 16, 32, 64, 64 | 32, 64, 128, 128 | 32, 64, 128, 128 | 32, 64, 128, 256 |
| context blocks at 16×16 | 2 × 64 | 2 × 128 | 4 × 128 | 2 × 256 |
| head | 1×1 conv | 3×3 separable | 3×3 separable | 3×3 separable |
| parameters | 22,385 | 67,713 | 103,809 | 187,521 |
| receptive field | ~109 px | 127 px | 191 px | 127 px |
| NPs on AKD1000 (default map) | 72 | 74 | 76 | 66 |
| origin | ours | Ahmed's "medium" | medium + context | k-hesselmann's "big" |

Every block is Conv/SeparableConv → BatchNorm → ReLU(6); no bias before BN; no activation
after the head (sigmoid on the host if needed). v1's 64×64 conv takes 20 of its NPs; v2's
stride-2 separable blocks avoid that.

Activations tried on the Akida v1 path (`akida_check.py --activations`): only ReLU / ReLU6
convert. LeakyReLU fails ("act_5 followed by head is not valid"); sigmoid and tanh stop
quantisation (dequantizer inserted) and conversion fails.

## 7. Training chain: float → PTQ → QAT → Akida

1. Float: Adam, cosine decay (v2: 2-epoch linear warm-up), lr 2e-3, batch 32, 60 epochs, masked
   BCE on logits; best epoch kept by the selection metric.
2. PTQ (QuantizeML, `akida_utils.v1_qparams`): first-layer weights 8 bit, weights 4 bit,
   activations 4 bit, per-tensor activations (mandatory for v1), uint8 input; calibration on
   1,024 clean (un-augmented) train crops, preprocessed exactly like the chip input.
3. QAT: 20 epochs at lr 1e-4 on the same augmented data; best epoch kept.
4. Convert with `cnn2snn.convert` inside `set_akida_version(AkidaVersion.v1)`; score the Akida
   model in software (unmapped); compare its outputs with QAT (correlation).
5. Map a fresh copy onto a virtual AKD1000 with `hw_only=True` and count NPs. Software
   inference only works before mapping, so mapping always uses a reloaded copy.

Toolchain on the server: akida / cnn2snn 2.19.1, quantizeml 1.2.5, TensorFlow 2.19.1 (Python
3.11 Apptainer image, `cluster/setup.sh`). The team's Jetson uses akida 2.19.3, which loads our
2.19.1 files.

## 8. Results

v1, Akida simulator (= chip), 3 seeds:

| | seed 0 | seed 1 | seed 2 | reference rot (3-seed mean) |
|---|---|---|---|---|
| val_clean | 0.9377 | 0.9372 | 0.9364 | 0.9271 |
| val_rot | 0.9319 | 0.9318 | 0.9318 | 0.9214 |
| val_hard | 0.9309 | 0.9304 | 0.9310 | 0.9205 |
| success@1 val_hard | 0.885 | 0.875 | 0.873 | |

Stage losses (seed 0, val_hard): float 0.9329 → PTQ 0.9265 → QAT 0.9310 → Akida 0.9309.

Lighting sweep (Akida, v1 seed 0): 2° 0.857 · 5° 0.911 · 10° 0.930 · 20° 0.933 · 30° 0.930 ·
40° 0.916 (mean 0.913). v2m after only 4 epochs: 2° 0.886 · 5° 0.913 · 10° 0.922 · 20° 0.922 ·
30° 0.914 · 40° 0.897, so it's already more robust at grazing light.

Team models re-scored on our sets (Akida 2.19.3 simulator, linear input): rot 0.919, rot_big
0.931, big_lowsun_gen 0.931, big_relight_gen 0.929 on val_hard; on val_clean big_relight_gen is
the best at 0.940. Ahmed's medium net (his branch) reports 0.948 on plain val (Akida simulator)
but has no committed `.fbz` and no rotated or low-sun score.

## 9. On the real chip

Jetson AGX Orin + AKD1000, `run_on_chip.py`, full val (1,544 crops), 2026-10-08:

| | ours v1 seed 0 | big_relight_gen (same session) |
|---|---|---|
| AUC (chip) | 0.9376 | 0.9398 |
| chip vs simulator | identical (max abs diff 0.0) | identical |
| throughput (chip statistics) | 145 fps (6.9 ms/frame) | 103 fps (9.7 ms/frame) |
| board power during inference | 1.09 W | 1.30 W |
| energy per frame | 7.05 mJ | 12.47 mJ |
| NPs / program | 71 + HRC / 111 KB | 65 + HRC / 283 KB |

Power and energy come from 64-crop runs; the board reports power only on some runs. Board power
includes the idle floor. Latency is 1 / throughput for streamed frames.

## 10. Problems we hit, and their fixes

| problem | cause | fix |
|---|---|---|
| conversion failed for every activation | `MaxPool2D` padding "valid" after a "same" conv | v1 needs pool padding = conv padding |
| `BlockingIOError` on the server | server reports 64 cores, account has 12 CPUs / 4,096 threads; 64 workers × 64 BLAS threads | 1 math thread per worker, 12 workers, fork before TensorFlow starts |
| a run vanished mid-way | Ctrl+C in tmux while trying to scroll | scroll with Ctrl-b [ , never Ctrl+C |
| team `.fbz` wouldn't load | saved with akida 2.19.3, server has 2.19.1 | 2.19.3 in a separate folder on `PYTHONPATH` for scoring only |
| local multiprocessing tests hung | Windows "spawn" can't import a script typed on stdin | run tests from a file |
| PTQ score exactly 0.5000 in smoke tests | untrained model, near-constant outputs collapse when rounded | expected; disappears after a few epochs |

## 11. Running it

Place (or link) the release folders `train/`, `val/`, `models/` next to the scripts.

```bash
# GPU server, once
bash cluster/setup.sh
bash cluster/run.sh make_val_sets.py --sweep
bash cluster/run.sh akida_check.py --v2                  # do all architectures fit the chip?

# v1 / v2 training (inside tmux)
bash cluster/run.sh train.py --seed 0
bash cluster/queue_v2.sh                                 # v2m, v2l, v2x, v2m without relighting
bash cluster/queue_v2.sh seeds v2m
bash cluster/run.sh compare_runs.py
bash cluster/run.sh score_fbz.py runs/<run>/model_v1.fbz # any model on all sets + sweep

# same network on the GPU (only when the GPU is free)
bash cluster/run.sh bench_gpu.py runs/aug_relu6_seed0/float.h5

# Jetson + AKD1000
python run_on_chip.py --fbz model_v1.fbz --n 64 --require-hw    # smoke test
python run_on_chip.py --fbz model_v1.fbz --require-hw           # full val
```

## 12. Files

| file | what |
|---|---|
| `preprocess.py` | p99 → gamma → uint8 |
| `augment.py` | crop and in-frame rotation, flips, contrast, `make_sample` / `make_sample_v2`, self-tests |
| `relight.py` | physics relighting (k-hesselmann's, adapted) |
| `make_val_sets.py` | val clean / rot / hard + relit sweep |
| `evaluate.py` | AUC, success@1 |
| `model.py` | v1 and v2 architectures, masked loss |
| `akida_utils.py` | v1 quantisation settings, PTQ, convert, simulator inference, NP count |
| `train.py` / `train_v2.py` | full chain for v1 / v2 |
| `akida_check.py` | untrained models through the chip path |
| `inspect_reference.py`, `score_fbz.py`, `compare_runs.py` | scoring and tables |
| `run_on_chip.py` | real-board run (numpy + akida only) |
| `bench_gpu.py` | same network on GPU/CPU: latency, throughput, power |
| `make_slide_figures.py`, `explore_data.py`, `show_shift.py` | figures |
| `cluster/` | setup, upload, run, queue scripts for the GPU server |
| `runs/` | v1 results (3 seeds, `.fbz`), board logs |
