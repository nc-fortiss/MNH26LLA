# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Hackathon project (OHB Hellas track, Munich Neuromorphic Hackathon): a 256×256 synthetic lunar
descent image goes in, a 16×16 "safe to land" grid comes out, and the model must run on a
**BrainChip Akida v1 (AKD1000)**. There is no physical board: Akida results come from the
bit-accurate software simulator. Never report latency or power.

- `reference_pipeline/`: the organisers' baseline. Data → v1-compliant Keras model → 4-bit
  quantization → Akida conversion → mapping check → simulator scoring. Treat it as reference and
  keep changes out of it; `preprocess/` was built to work with it unchanged.
- `preprocess/`: our augmentation code. It produces train-ready datasets for `train.py`.
- `mnh26lla_dataset/`: the raw release and reference models. Git-ignored, never commit it.
  `dataset/release_v4/README.md` and `RESULTS.md` define the labels and the split; read them
  before changing anything about data or evaluation.

## Environment

`akida` / `cnn2snn` only ship Linux and Windows wheels, so none of this runs natively on macOS.
Pinned versions are in `reference_pipeline/setup/requirements.txt` (TF 2.19 + `tf_keras`, Keras 2
only; akida/cnn2snn 2.19.3; quantizeml 1.2.5). On this Mac everything runs in a Docker image
`selene-akida` built from `../Dockerfile` (outside the repo, at the `hackathonN/` level). It mounts
`hackathonN/` at `/work` and sets `LANDING_DATA` and `LANDING_CACHE`:

```bash
# from hackathonN/
docker run --rm -v "$PWD":/work -w /work/MNH26LLA selene-akida <command>
```

Docker has no GPU access on a Mac; training is CPU (~6 s per float epoch on 5,972 crops).
`train.py` keeps the whole training set in memory about 3× over (7.5 GB measured for 35,832 crops).

All paths come from `reference_pipeline/landing/config.py`: `LANDING_DATA` (raw `release_v4/`
with `train/`, `val/`) and `LANDING_CACHE` (a train-ready dataset dir with
`train/{x,y,valid}.npy` and `val/`). `preprocess/` writes its datasets **next to**
`LANDING_CACHE`, in `<parent>/rotation/` and `<parent>/relight/`.

## Commands

```bash
# reference pipeline (from reference_pipeline/)
python prepare_data.py                      # raw float16 -> uint8 cache at LANDING_CACHE (once)
python train.py --quick                     # smoke test of every stage (AUC ~0.5 is normal here)
python train.py --run-name NAME             # full run -> runs/NAME/ (don't overwrite runs/baseline)
LANDING_CACHE=<dataset dir> python train.py --run-name NAME --augment none   # train on a preprocess/ dataset

# augmented datasets (from the repo root, as modules), in order; see preprocess/README.md
python -m preprocess.rotation.build_base
python -m preprocess.rotation.build_extension --versions 2
python -m preprocess.rotation.compose --rule strict      # or soft75
python -m preprocess.relight.build --source <train-ready dataset dir>   # optional

# local checks (git-ignored via preprocess/.gitignore, so they may be missing in a fresh clone)
python -m preprocess.rotation.test_rotation
python -m preprocess.relight.test_relight
python -m preprocess.relight.validate
```

There is no pytest or linter. The test files are plain functions that `main()` runs in order. To
run one: `python -c "from preprocess.rotation import test_rotation as t; X,c,v,y,_=t.load(); t.test_rules(X,c,v)"`.

## Data facts that the code relies on

- Each 512×512 rendered frame is stored as 4 consecutive 256×256 crops (quadrants 0–3) that tile
  as `[[0,1],[2,3]]`. `preprocess/rotation/frames.py` depends on this and checks it.
- `y == (clear >= 500)` exactly (clearance in metres). Labels are per 16×16-px cell
  (16×16 grid per crop); `valid == 0` cells are excluded from loss and scoring
  (`landing/metrics.py::masked_bce`).
- Normalisation is per crop: divide by its own 99th percentile, clip to [0, 1], ×255 → uint8
  (`landing/data.py::to_uint8`). Always stitch frames from the raw float16 `X.npy`, never from the
  uint8 cache (per-crop scaling would leave seams).
- Rows of every `preprocess/` dataset are blocks of 5,972 in the original crop order, so row
  `r` comes from original crop `r % 5972`. `relight/build.py` uses this to look up each crop's
  sun elevation in `index.csv`.

## Architecture notes

- **Akida v1 rules shape the model** (`landing/model.py` docstring and
  `explore/akida_v1_constraints*.md`): uint8 1-channel input with `Rescaling` inside the model,
  `ReLU(6)` only, a straight chain (no skips or upsampling), 3×3 stride-2 downsampling, fused
  `SeparableConv2D`, and a last layer without activation (logits). Model changes must survive
  `akida_tools.hardware_report`, which maps onto a virtual AKD1000 with `hw_only=True`.
- **Conversion pitfall:** `cnn2snn.convert` needs `input_scaling=(255.0, 0.0)`; without it the
  `.fbz` silently loses ~0.10 AUC (release README §5). `Model.forward()` works in software only
  before `map()`, so reload the `.fbz` from disk after mapping.
- **Rotation** (`preprocess/rotation/`): Type A = exact 90° rotations of a crop (the `base`
  dataset). Type B = any angle, cut from the reassembled frame inside a safe zone
  (`rotate.safe_halfwidth`) so no pixel is invented. Type B labels are never interpolated: a
  rotated cell keeps the majority label only if ≥ `min_agreement` of its area agrees
  (`strict` = 1.0, `soft75` = 0.75), otherwise `valid = 0`. The extension stores the images once
  and one label set per rule; `compose.py` concatenates base + extension.
- **Relight** (`preprocess/relight/`): simulates a lower sun by stretching deviations from the
  crop median by k = cot(e_new)/cot(e), k capped at 4. It adds no cast shadows and its mid-tones
  come out too dark; see its README before relying on it.

## Evaluation caveat

Val has the same sun (10–30°) and camera roll (0°) as train; test has a 4–10° sun and random
roll, on unseen terrain. Val ranked the reference augmentation arms backwards relative to test
(release README §5). Use val for early stopping and learning rate, not for judging rotation or
relighting.
