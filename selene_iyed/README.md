# selene_iyed: compact Akida v1 landing-site model (v1 on the chip, v2 ready to train)

Eyed's pipeline, kept separate from `reference_pipeline/` for comparison. Same task and data:
one 256×256 crop in, a 16×16 "safe to land" grid out, Akida v1 (AKD1000) compatible.

## v1: on the real AKD1000 (2026-10-08)

22k-parameter CNN, trained with rotation + flips + gamma 0.5 input + contrast / "lower sun"
augmentation, float → PTQ (8/4/4, per-tensor) → QAT → Akida v1. Three seeds, Akida simulator:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| val (plain) AUC | 0.9377 | 0.9372 | 0.9364 |
| val rotated AUC | 0.9319 | 0.9318 | 0.9318 |
| val hard (sun < 15°, rotated) AUC | 0.9309 | 0.9304 | 0.9310 |
| success@1 on val hard | 0.885 | 0.875 | 0.873 |

On the board (Jetson AGX Orin + AKD1000, `run_on_chip.py`, full val, seed 0), next to
`big_relight_gen` measured the same way:

| | v1 (seed 0) | big_relight_gen |
|---|---|---|
| AUC plain val (chip) | 0.9376 | 0.9398 |
| chip = simulator | identical | identical |
| throughput | 145 fps (6.9 ms/frame) | 103 fps (9.7 ms/frame) |
| board power during inference ¹ | 1.09 W | 1.30 W |
| energy per frame ¹ | 7.05 mJ | 12.47 mJ |
| NPs | 71 + HRC | 65 + HRC |
| program size | 111 KB | 283 KB |
| parameters | 22k | 188k |

¹ 64-crop runs, board power incl. idle floor. Lighting sweep (val relit to 2–40° and rotated,
k-hesselmann's relighting): v1 mean 0.913, worst 0.857 (at 2°).

## v2: prepared, not trained yet

`train_v2.py` keeps the v1 chain and adds what the team measured to help:

| from | what |
|---|---|
| Ahmed (`ahmed` branch) | stride-2 separable downsampling + context blocks (`model.ARCHS`: v2m = his "medium"); rotation cut from the full 512×512 frame (no empty corners, soft75 labels) |
| k-hesselmann (`main`) | physics relighting to a random 2–40° sun (`relight.py`, adapted copy); lighting-sweep evaluation |
| v1 | gamma 0.5 input, flips, milder contrast augmentation, val hard, PTQ/QAT, chip script |

Model selection: mean of val-hard AUC and the relit-sweep mean AUC. All three v2 presets
(v2m 68k, v2x 104k, v2l 188k params) pass compatibility, PTQ, conversion and map onto the
AKD1000 (74 / 76 / 66 NPs). A 4-epoch v2m check reached val hard 0.926, sweep mean 0.915.

## Run it

Scripts expect the release folders `train/`, `val/`, `models/` next to them (copy or link the
`release_v4` data here). GPU server (Apptainer, see `cluster/setup.sh`):

```bash
bash cluster/run.sh make_val_sets.py --sweep     # val sets + lighting sweep
bash cluster/queue_v2.sh                         # v2m, v2l, v2x, v2m without relighting
bash cluster/queue_v2.sh seeds v2m               # seeds 1 + 2 of the winner
bash cluster/run.sh compare_runs.py              # one table of all runs
```

On the board: copy `run_on_chip.py preprocess.py evaluate.py <model>.fbz` to the Jetson, then
`python run_on_chip.py --fbz model_v1.fbz --require-hw` (add `--gamma` if the model used another).

| file | what |
|---|---|
| `preprocess.py` | float radiance → per-crop p99 → gamma → uint8 (training, calibration and chip) |
| `augment.py` | rotation (crop and in-frame), flips, contrast; labels always move with the image |
| `relight.py` | physics relighting (k-hesselmann, adapted) |
| `make_val_sets.py` | val clean / rotated / hard + relit sweep |
| `model.py` | v1 and v2 architectures |
| `train.py`, `train_v2.py` | float → PTQ → QAT → Akida → map |
| `akida_check.py` | untrained models through the chip path (`--v2`, `--activations`) |
| `run_on_chip.py`, `score_fbz.py`, `compare_runs.py` | board run, simulator scoring, run table |
| `runs/` | v1 results (3 seeds, `.fbz` included) and the board logs |
