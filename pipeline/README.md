# pipeline: how to run it

> **Answers:** how to set up, train, evaluate and run models on the chip, and where each piece of code lives.
> **Read if:** you want to run something. To *understand* the project, read [docs/](../docs/README.md) instead.
> **Status:** 2026-10-08, final. The team's main pipeline (Akida v1); the documentation is in [../docs/](../docs/README.md) at the repo root.

One 256×256 lunar crop goes in, a 16×16 "safe to land" grid comes out, and every model follows the
Akida v1 (AKD1000) rules from the start.

## Layout

```
pipeline/
├── landing/              the code library (a Python package)
│   ├── config.py           all paths and settings in one dataclass
│   ├── data.py             loading, uint8 cache, tf.data, augmentations (rotate, low_sun, relit copies)
│   ├── model.py            the v1-compliant network (each hardware rule commented)
│   ├── metrics.py          masked loss, AUC, recall at 1 % false-positive rate
│   ├── akida_tools.py      quantize → convert → map onto a virtual AKD1000 → simulate
│   ├── stress.py           the robustness evaluation (rotation + lighting sweep)
│   ├── preprocess.py       per-crop p99 → uint8 normalization (numpy only; also used on the board)
│   ├── relight.py          physics relighting to a lower sun
│   └── relight_eval.py     relit vs real low-sun image comparison (sanity check)
├── prepare_data.py       step 1: build the uint8 data cache (once)
├── precompute_relit.py   step 1b (only for --augment ...+relight): randomized relit copies
├── precompute_frames.py  step 1c: corner-free rotated val sets for evaluate.py (--val), and relit
│                         frames cut with Ahmed's frame-based rotation for training (--train)
├── precompute_albedo.py  step 1d: albedo test sets (synthetic and real Clementine patches)
├── train.py              step 2: float → 4-bit quantization → QAT → Akida model, scored after every stage
├── evaluate.py           score models on plain val + the robustness evaluation
├── check_deploy.py       checklist: is a trained model ready for the AKD1000?
├── run_on_akida.py       step 3: run models on the physical board (simulator if no board)
├── analysis/             scripts that produced the figures and numbers in ../docs/
├── notebooks/            01_pipeline_walkthrough.ipynb: every step with pictures (outputs saved)
├── setup/                environment (WSL, GPU server) + the queue scripts that started each run
└── runs/<run>/           one folder per experiment: config, history, results, model.fbz
                          (weights are local only); runs/hardware/: board logs
```

**First time reading the code?** Start with [train.py](train.py): it tells the story of one
experiment, and each step calls one function from `landing/`. Then [landing/model.py](landing/model.py)
shows the hardware rules turned into code.

## Setup (Linux or WSL2 with an NVIDIA GPU)

**Data (not in git):** the release must be at `pipeline/mnh26lla/release_v4-20261005T104215Z-1-001/release_v4/`
(a link to the data folder works), or set `export LANDING_DATA=/path/to/release_v4`. The prepared
uint8 cache goes to `~/.cache/landing/selene_v4` (override with `LANDING_CACHE`).

```bash
cd pipeline
bash setup/setup_wsl.sh                   # once: creates ~/.venvs/akida-gpu (≈ 4 GB, Python 3.10–3.12)
source ~/.venvs/akida-gpu/bin/activate
python prepare_data.py                    # once: uint8 cache
python precompute_relit.py                # once, only for relighting runs (~6 min on 16 cores)
python precompute_frames.py --val         # once: the rotated evaluation sets (~2 min on 8 cores)
```

**VS Code:** *WSL: Open Folder in WSL…*, interpreter `~/.venvs/akida-gpu/bin/python`; notebooks use
the kernel **Python (akida-gpu)**.
**GPU server:** the same code runs in the Apptainer image; set `LANDING_DATA` to the data there.

## Train and evaluate

```bash
python train.py --quick                                          # 2-minute smoke test of every stage
python train.py --run-name my_run                                # default: 14k model, rotation
python train.py --run-name big_relight --stem-filters 32 --widths 64 128 256 \
                --extra-blocks 256 256 --augment rot+relight      # the recommended model's recipe
python evaluate.py runs/my_run runs/big_relight                  # compare robustness
python check_deploy.py runs/my_run                               # ready for the chip?
python train.py -h                                               # all options
```

Augmentation keys (combine with `+`): `none`, `flip_rot90`, `rot`, `lowsun`, `relight`.
Ahmed's offline rotation datasets ([`../preprocess/`](../preprocess/README.md)) train with `--augment none`.

**What `train.py` does:** trains the normal 32-bit model (**float**), rounds it to the chip's 4-bit
integers (**ptq**), trains a few more epochs with rounding on (**qat**), converts it to an Akida
model and checks it fits the AKD1000 (**akida**), then runs the robustness evaluation. The
table it prints shows where accuracy is lost: float → ptq → qat → akida (= qat).

## On the Akida board

Everything about the board (SSH from your laptop, git sync, long runs, logs back, chip-hang fix,
one-time setup): [docs/7_hardware_jetson.md](../docs/7_hardware_jetson.md). In short, on the Jetson:

```bash
source ~/akida-venv/bin/activate
cd ~/obhHackathon/MNH26LLA && git pull && cd pipeline
export LANDING_DATA=~/release_v4
python run_on_akida.py --fbz runs/rot --n 64 --require-hw    # smoke test
python run_on_akida.py --require-hw                          # all current candidates
```

## Things to know

- **Judge models on plain val and on the robustness sets together.** On the hidden test, plain val
  ranked the models best (Spearman ρ = 0.83, [docs/6b_test.md](../docs/6b_test.md), section 4); the
  robustness sets (rotated val, lighting sweep, albedo) show what plain val can't: grazing light,
  any heading, albedo ([docs/6a_validation.md](../docs/6a_validation.md), section 1).
- **Results:** overview [docs/6_results.md](../docs/6_results.md); details in [6a](../docs/6a_validation.md) (validation), [6b](../docs/6b_test.md) (hidden test), [6c](../docs/6c_hardware_power.md) (hardware and power).
- **"NPs"** are reported in two map modes; "minimal" shows the real size ([docs/3_akida_v1_reference.md](../docs/3_akida_v1_reference.md), section 5).
