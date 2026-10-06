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
│   ├── akida_tools.py       quantize → convert → map onto a virtual AKD1000 → simulate
│   ├── stress.py            test-like validation sets: rotated val, low-sun val (see below)
│   ├── preprocess.py        the per-crop p99 → uint8 normalisation (numpy only)
│   ├── relight.py           physics relighting to a lower sun (photoclinometry, cast shadows)
│   └── relight_eval.py      aligned comparison of relit vs real low-sun frames (sanity check)
├── notebooks/               01_pipeline_walkthrough.ipynb: every step with pictures (outputs saved)
├── explore/                 notes + figures: data, Akida v1 rules, augmentation concepts,
│                            relighting.md (full relighting write-up)
├── prepare_data.py          step 1: build the uint8 cache (once)
├── precompute_relit.py      step 1b (optional): randomized relit copies for --augment ...+relight
├── train.py                 step 2: float → PTQ → QAT → Akida, scored after every stage
├── evaluate.py              score any .fbz on plain + test-like val sets (incl. reference models)
├── run_on_akida.py          step 3: run a .fbz on the physical AKD1000 (simulator if no board)
└── runs/<run-name>/         one folder per experiment; committed: results/config/history only
                             (weights only for runs/baseline)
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
python train.py --augment rot+lowsun       # augmentations: none | flip_rot90 | rot | lowsun | relight (+)
python precompute_relit.py && python train.py --augment rot+relight
python evaluate.py runs/ctx2 --reference   # compare on the test-like val sets
python train.py -h                         # all options
```

**In VS Code:** install the *WSL* extension, run `WSL: Open Folder in WSL…` on this folder, and
pick the interpreter `~/.venvs/akida-gpu/bin/python`. Notebooks can use the kernel
**Python (akida-gpu)**.

**On the GPU server:** the same code runs inside the Apptainer image. Set
`LANDING_DATA=~/data/release_v4` so it finds the data there.

## Results so far (val AUC from the Akida simulator; one seed each, seed noise ≈ 0.001)

Choose models by **val rotated** / **val low-sun rotated** (`landing/stress.py`): on the
organizers' 9 reference models these rank like their test results (rank correlation +0.78),
while plain val doesn't (+0.02, ranks augmentations backwards).

| run | augment | params | NPs (min) | plain val | val rotated | val low-sun rotated |
|---|---|---|---|---|---|---|
| baseline | flip_rot90 | 14k | 9 | 0.934 | 0.900 | 0.896 |
| rot | rot | 14k | 9 | 0.927 | 0.908 | 0.904 |
| rot_lowsun | rot+lowsun (4–10°) | 14k | 9 | 0.926 | 0.907 | 0.902 |
| rot_ctx2 | rot, +2 blocks at 16×16 | 50k | 11 | 0.935 | 0.918 | 0.912 |
| rot_big | rot, ×2 width + 2 blocks | 188k | 18 | 0.938 | 0.921 | 0.916 |
| big_lowsun | rot+lowsun (3–15°), ×2 width + 2 blocks | 188k | 18 | 0.939 | 0.921 | 0.916 |
| **big_relight** | **rot+relight (3–15°), ×2 width + 2 blocks** | 188k | 18 | **0.940** | **0.921** | 0.916 |

**Current submission candidate: `runs/big_relight`.** Equal on the real test-like sets, and the most robust
under simulated low sun (cross-evaluation in explore/augmentation_concepts.md, section 7).

Augmentation write-ups: [explore/augmentation_concepts.md](explore/augmentation_concepts.md),
[explore/relighting.md](explore/relighting.md). The offline rotation datasets in
[`../preprocess/`](../preprocess/README.md) train with `--augment none`; `landing/data.py` maps their
rows back to the original crops' sun elevation (row r → crop r % 5972).

## On the Akida board

Every `runs/<name>/model.fbz` listed in the results table is committed and ready for the AKD1000
(Akida v1, 256×256×1 uint8 in, 16×16×1 scores out, one hardware sequence; `check_deploy.py`).
On the machine with the board (needs `akida==2.19.3` + BrainChip's driver; no TensorFlow needed):

```bash
export LANDING_DATA=/path/to/release_v4          # raw val data; preprocessing is done by the script
python check_deploy.py runs/rot_big              # optional: offline checklist (needs the TF env)
python run_on_akida.py --fbz runs/rot --n 64 --require-hw    # 1. smoke test: smallest model, 64 crops
python run_on_akida.py --require-hw                          # 2. all candidates, full val, chip vs simulator
```

`run_on_akida.py` normalises the crops exactly like training (per-crop p99 → uint8), maps each model
with `hw_only=True`, runs it on the chip, compares every output with the bit-accurate simulator,
and prints the board's fps/power statistics. Results: `runs/<name>/akida_run_<time>.json`.

## Things to know

- **Val is not test.** Test images have a lower sun (4–10°) and random camera roll; val has
  neither. Use val for early stopping and the learning rate, *not* for choosing augmentations
  (see the release README §5). Use the rotated val sets in `landing/stress.py` instead.
- **Augmentation.** The default is now `rot` (any angle + mirror, rotated online; corner cells
  that leave the image are masked). Physics relighting and low-sun shading are randomized over a
  3–15° sun range; see the design principle in [explore/relighting.md](explore/relighting.md).
- **"NPs".** The script reports both the minimal NP count and the default-mode count. The
  reference's "69 of 78" is the default mode (see the constraints note §5).
- **No board yet.** Akida scores come from the simulator, which is bit-exact with the chip.
  Don't report latency or power.
