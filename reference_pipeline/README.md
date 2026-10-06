# Lunar landability on Akida v1: first pipeline

> **Reference only.** A first end-to-end baseline (data → v1-compliant model → 4-bit QAT →
> Akida conversion → mapping check), kept in its own folder so the repo root stays free for the
> team's real code. Baseline result on val: float AUC 0.940, Akida simulator AUC 0.934,
> 9 NPs (minimal) / 70 (default mode). See `runs/baseline/results.json`.

A 256×256 lunar crop goes in and a 16×16 "safe to land" grid comes out. The model follows the
Akida v1 (AKD1000) rules from the start. Background reading lives in [explore/](explore/):
[the data](explore/figures/), [the v1 rules](explore/akida_v1_constraints.md), and
[the v1 rules explained from scratch](explore/akida_v1_constraints_explained.md).

## Layout

```
reference_pipeline/
├── setup/
│   ├── requirements.txt     pinned toolchain (TF 2.19 + tf_keras, akida/cnn2snn 2.19.3, quantizeml 1.2.5)
│   └── setup_wsl.sh         creates ~/.venvs/akida-gpu inside WSL2 and checks GPU + Akida
├── landing/                 the reusable code (a Python package)
│   ├── config.py            ALL paths and settings in one dataclass
│   ├── data.py              float16 → uint8 caching, train/val loading, tf.data + augmentation
│   ├── model.py             the v1-compliant network (each design rule commented)
│   ├── metrics.py           masked loss, AUC, recall at 1 % false-positive rate
│   └── akida_tools.py       quantize → convert → map onto a virtual AKD1000 → simulate
├── notebooks/               01_pipeline_walkthrough.ipynb: every step with pictures (outputs saved)
├── explore/                 data figures + Akida v1 hardware notes (start with *_explained.md)
├── prepare_data.py          step 1: build the uint8 cache (once)
├── train.py                 step 2: float → PTQ → QAT → Akida, scored after every stage
└── runs/<run-name>/         one folder per experiment (config, weights, model.fbz, results, history);
                             only runs/baseline is committed
```

**How to read it:** start with [train.py](train.py). It is the story of one experiment, and each
step calls one function from `landing/`. Then read [model.py](landing/model.py) to see the
hardware rules turned into code.

## The pipeline (what `train.py` does)

| Stage | What happens | Why |
|---|---|---|
| **float** | Train the normal 32-bit Keras model (masked binary cross-entropy, cosine learning rate, best val AUC kept) | Learn the task with full precision first |
| **ptq** | Post-training quantization: round weights and activations to the v1 bit-widths, using 1,024 real crops to choose the ranges | The chip only does 4-bit integer math |
| **qat** | Train a few more epochs with the rounding switched on | Wins back the accuracy lost to rounding |
| **akida** | Convert to an Akida model (`model.fbz`), map onto a virtual AKD1000 with `hw_only=True`, run the bit-accurate simulator on val | Proves it fits on the chip and gives the score the chip will produce |

The printed table at the end shows where accuracy is lost:
float → ptq (rounding) → qat (recovered) → akida (should equal qat).

## Running it (Linux or WSL2 with an NVIDIA GPU)

**Data (not in git):** put the release so that `reference_pipeline/mnh26lla/release_v4-20261005T104215Z-1-001/release_v4/`
contains `train/` and `val/`, or point to it with `export LANDING_DATA=/path/to/release_v4`.
The uint8 cache goes to `~/.cache/landing/selene_v4` (override with `LANDING_CACHE`).

```bash
# once: environment (≈ 4 GB download, Python 3.10–3.12) and data cache
cd reference_pipeline
bash setup/setup_wsl.sh                   # creates ~/.venvs/akida-gpu (VENV=... to change)
source ~/.venvs/akida-gpu/bin/activate
python prepare_data.py

# experiments
python train.py --quick                    # 2-minute smoke test of every stage
python train.py                            # reference-size baseline (14k params)
python train.py --run-name ctx2 --extra-blocks 128 128     # + 2 context blocks at 16×16
python train.py -h                         # all options
```

**In VS Code:** install the *WSL* extension, run `WSL: Open Folder in WSL…` on this folder, and
pick the interpreter `~/.venvs/akida-gpu/bin/python`. Notebooks can use the kernel
**Python (akida-gpu)**.

**On the GPU server:** the same code runs inside the Apptainer image. Set
`LANDING_DATA=~/data/release_v4` so it finds the data there.

## Things to know

- **Val is not test.** Test images have a lower sun (4–10°) and random camera roll; val has
  neither. Use val for early stopping and the learning rate, *not* for choosing augmentations
  (see the release README §5). A harder validation set is on the plan for tomorrow.
- **Augmentation.** The default `flip_rot90` uses exact 90° rotations and mirrors, so the labels
  stay perfect. Arbitrary-angle rotation, which matches the test roll better, comes tomorrow.
- **"NPs".** The script reports both the minimal NP count and the default-mode count. The
  reference's "69 of 78" is the default mode (see the constraints note §5).
- **No board yet.** Akida scores come from the simulator, which is bit-exact with the chip.
  Don't report latency or power.
