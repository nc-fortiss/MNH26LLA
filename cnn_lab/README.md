# cnn_lab: three Akida-v1-ready CNNs

A learning lab. You write the layers (`blocks.py`, `models.py`); the plumbing is already done.
Today: float training only. Quantization and Akida conversion happen later, with the conversion script.

| file | what | who |
|---|---|---|
| `00_cnn_playground.ipynb` | concepts: conv, params, activations, BN, receptive field, loss | you run it, fill the TODOs |
| `blocks.py` | `conv_block`, `sep_block` | **you** |
| `models.py` | `build_simple`, `build_medium`, `build_ambitious` | **you** |
| `check_v1.py` | Akida v1 rule checker (no akida needed) | done |
| `train_lab.py` | float training on the GPU, reuses `reference_pipeline/landing` | done |

## Order of work
1. Notebook §1–8 (local Docker, CPU).
2. `conv_block` + `build_simple` → `python -m cnn_lab.check_v1 --arch simple` → `--quick` run → GPU run.
3. `sep_block` + `build_medium` → same steps, trained on the rotation dataset.
4. `build_ambitious` → same steps, then try one switch at a time (`--kw n_ctx=6`, `--kw l2=1e-5`, ...).
5. Fill the results table.

## Commands (from `MNH26LLA/`)
```bash
python -m cnn_lab.check_v1                         # all three archs
python -m cnn_lab.check_v1 --demo-illegal          # what a failure looks like
python -m cnn_lab.train_lab --arch simple --quick  # smoke test, any machine

# GPU cluster
python -m cnn_lab.train_lab --arch simple --run-name A_simple
LANDING_CACHE=<...>/rotation/combined/base_strict python -m cnn_lab.train_lab --arch medium --run-name B_medium --augment none
LANDING_CACHE=<...>/rotation/combined/base_strict python -m cnn_lab.train_lab --arch ambitious --run-name C_amb \
    --augment none --epochs 60 --warmup-epochs 2
```
Outputs go to `runs_lab/<run-name>/` (`model.keras`, `best.weights.h5`, `history.csv`, `results.json`).

Use `--augment none` on a `preprocess/` rotation dataset (it's already augmented) and `flip_rot90` on the plain cache.

## Results (float, val split)
Reference: 14,145 params, receptive field 63 px, **val AUC 0.9400**, rec@1%FPR 0.387.

| run | arch / switches | data | params | RF (px) | s/epoch | best epoch | val AUC | rec@1%FPR |
|---|---|---|---|---|---|---|---|---|
| A_simple | simple | plain cache, flip_rot90 | 60,817 | 31 | 1.7 | 28/30 | 0.9332 | 0.3547 |
| B_medium | medium | plain cache, flip_rot90 | 67,713 | 127 | 2.1 | 25/30 | **0.9493** | **0.4500** |
| B_strict | medium | rotation base+ext, strict, augment none | 67,713 | 127 | 10.1 | 22/30 | 0.9515 | 0.4707 |
| B_soft75 | medium | rotation base+ext, soft75, augment none | 67,713 | 127 | 10.6 | 22/30 | 0.9512 | 0.4749 |

## Results on Akida v1 (`python -m cnn_lab.convert_lab --run <name>`, val split)
float -> PTQ (4-bit, no retraining) -> QAT (10 epochs, lr 1e-4) -> Akida simulator. NPs = minimal map mode, incl. HRC.

| run | float | PTQ | QAT | **Akida** | rec@1%FPR (Akida) | NPs | program | 1 sequence |
|---|---|---|---|---|---|---|---|---|
| reference | 0.9400 | 0.9246 | 0.9341 | **0.9341** | 0.355 | 9 | 19 KB | yes |
| B_soft75 | 0.9512 | 0.9328 | 0.9480 | **0.9481** | 0.446 | 18 | 105 KB | yes |

**Caveat:** val has the same sun and camera roll as train; test doesn't. Use val to compare
architectures and learning rates, **not** to judge rotation/relight augmentation
(`mnh26lla_dataset/reference_model/reference_model_v4/RESULTS.md` §4).
