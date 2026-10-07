# 6 · Results

> **Answers:** how good is each model, which one do we submit, and does it run on the chip?
> **Read if:** you need a number. This is the **only** place model results are kept; the other documents link here.
> **Status:** 2026-10-07. All AUCs come from the Akida simulator, which matches the chip bit for bit (section 5).

## 1. Current submission candidate

**`runs/big_relight`**: the 188k-parameter model trained with rotation + physics relighting.
- Equal best on the real, test-like validation sets (val rotated 0.921, val low-sun rotated 0.915).
- Most robust under simulated low sun (0.916 / 0.917; only the "big" models with low-sun augmentation get there).
- Fits the AKD1000 in one hardware pass: 18 NPs minimal, 66 in the default map mode.
- **Verified on the real chip** (2026-10-07): AUC 0.9400 on plain val, outputs identical to the simulator, ~96 fps.
- Backup: `runs/big_lowsun` (same model, low-sun shading instead of relighting), practically equal.

## 2. How to read the columns

Plain val has the same sun (10–30°) and camera roll (0°) as training, so it can't show how a model
copes with the test conditions (lower sun, random roll). We use harder **test-like validation sets**
built from val (`landing/stress.py`, scored with `evaluate.py`):

| column | what it is | trust |
|---|---|---|
| plain val | val as released | only for training sanity checks |
| **val rotated** | every crop rotated to a random angle | **main criterion** (see check below) |
| **val low-sun rotated** | the 248 val crops with sun ≤ 13°, rotated | **main criterion** |
| low-sun shading set | val made to look like 4–10° sun with low-sun shading, rotated | simulated; flatters models trained with low-sun shading |
| relit set | val physically relit to 3–15° sun, rotated | simulated; flatters models trained with relighting |

**Check that the test-like sets can be trusted:** we scored the organizers' 9 reference models, whose
real test AUCs are published, on every set.

| validation set | rank correlation with the real test (9 models) | ranks none / rot / rot+noise correctly? |
|---|---|---|
| plain val | +0.02 | no (backwards) |
| **val rotated** | **+0.78** | **yes** |
| **val low-sun rotated** | **+0.78** | **yes** |
| low-sun shading set | +0.62 | no |

## 3. All runs

AUC (higher is better). *Italic* = the model is scored on a set made with its own augmentation (biased).
Seed noise: ≈ 0.001 (compare `rot` and `rot_s1`).

| run | augmentation / model | params | NPs min / default | plain val | val rotated | val low-sun rotated | low-sun shading set | relit set |
|---|---|---|---|---|---|---|---|---|
| `baseline` | 90° rotations + mirror | 14k | 9 / 70 | 0.934 | 0.900 | 0.896 | 0.883 | – |
| `rot` | rotation | 14k | 9 / 70 | 0.927 | 0.908 | 0.904 | 0.886 | 0.876 |
| `rot_s1` | rotation (2nd seed) | 14k | 9 / 70 | 0.926 | 0.908 | 0.903 | 0.883 | 0.878 |
| `rot_lowsun` | rotation + low-sun shading 4–10° | 14k | 9 / 70 | 0.925 | 0.907 | 0.902 | *0.908* | 0.894 |
| `rot_lowsun315` | rotation + low-sun shading 3–15° | 14k | 9 / 70 | 0.926 | 0.908 | 0.904 | *0.909* | 0.901 |
| `rot_relight` | rotation + physics relighting | 14k | 9 / 70 | 0.927 | 0.909 | 0.902 | 0.904 | *0.904* |
| `rot_ctx2` | rotation, +2 context blocks | 50k | 11 / 79 | 0.935 | 0.918 | 0.912 | 0.897 | 0.883 |
| `rot_big` | rotation, ×2 width +2 context blocks | 188k | 18 / 66 | 0.938 | 0.921 | 0.916 | 0.888 | 0.880 |
| `big_lowsun` | big + low-sun shading 3–15° | 188k | 18 / 66 | 0.939 | 0.921 | 0.916 | *0.921* | 0.910 |
| **`big_relight`** | **big + physics relighting** | 188k | 18 / 66 | **0.940** | **0.921** | 0.915 | **0.916** | *0.917* |

Each run's full record (config, per-epoch history, float → quantized → Akida scores) is in
`runs/<run>/`. How each run was started: `setup/queue_*.sh`.

## 4. What the numbers say

1. **Rotation is essential** (+0.008 on the test-like sets vs. 90° steps only). It matches the
   organizers' finding on the real test set.
2. **More model capacity helps** on the real sets: 14k → 50k → 188k parameters gives
   0.908 → 0.918 → 0.921 (val rotated), at 9 → 11 → 18 NPs (minimal map mode).
3. **Low-sun augmentation costs nothing on real data and buys robustness to simulated low sun.**
   Judged on the *other* method's simulation (cross-evaluation):

   | | small model (14k) | big model (188k) |
   |---|---|---|
   | low-sun shading, scored on the relit set | +0.024 | +0.030 |
   | physics relighting, scored on the low-sun shading set | +0.019 | +0.028 |

   Both methods help about equally. The wider, physics-chosen sun range (3–15°) beats aiming at
   the test band (4–10°): 0.901 vs 0.894 on the relit set.
4. **Bigger models are more fragile under low sun unless augmented:** `rot_big` drops from 0.921
   (val rotated) to 0.880 (relit set). With low-sun augmentation the drop shrinks to ~0.005–0.01.
5. **Limit:** real data only goes down to 10° sun; everything below (the test's 4–10°) is
   simulation-based evidence.

## 5. On the real chip (AKD1000 on a Jetson AGX Orin)

Two sessions with `run_on_akida.py` on the full val set (1,544 crops): 2026-10-06 and 2026-10-07.
Raw logs in `runs/hardware/`, session list and how to run: [7_hardware_jetson.md](7_hardware_jetson.md).

| run | NPs used on the chip | AUC on chip | chip = simulator | throughput (both sessions) |
|---|---|---|---|---|
| `rot` | 69 + HRC | 0.9266 | identical (max diff 0.0) | 167–186 fps |
| `rot_relight` | 69 + HRC | 0.9272 | identical | 163–182 fps |
| `rot_lowsun315` | 69 + HRC | 0.9263 | identical | 170–186 fps |
| `rot_ctx2` | 78 + HRC | 0.9354 | identical | 154–167 fps |
| `rot_big` | 65 + HRC | 0.9380 | identical | 111 fps |
| **`big_relight`** (candidate) | 65 + HRC | **0.9400** | identical | 96 fps |
| `big_lowsun` (backup) | 65 + HRC | 0.9388 | identical | 93 fps |

**Power** (the board reports it only for some runs; never for the small models so far):

| run | board power during inference | energy per frame |
|---|---|---|
| `rot_big`, full val | 1.31 W | 11.8 mJ |
| `rot_big`, 64 crops | 1.29 W | 12.4 mJ |
| `big_relight`, 64 crops | 1.30 W | 12.4 mJ |

Per BrainChip's documentation the reported power **includes the board's idle ("floor") power**, so
the chip's own share is lower. Quote it as "board power during inference", about 1.3 W for the
188k model.

- The chip's outputs equal the simulator's **exactly** for every model run, in both sessions, so all
  simulator AUCs above are valid hardware results. Repeating the 2026-10-06 models on 2026-10-07
  gave identical AUCs.
- Throughput is end-to-end as seen by the Jetson (including the data transfer to the board) and
  varies by ~10 % between sessions.
- Bigger model, lower throughput: 14k → 50k → 188k parameters gives roughly 175 → 160 → 95–111 fps.

## Where the method-level evidence lives
- Augmentation concepts and Ahmed's datasets: [4_augmentation.md](4_augmentation.md)
- How realistic the relit images are (synthetic terrain, real image pairs): [5_relighting.md](5_relighting.md), sections 7–8
- Hardware limits and NP measurements: [3_akida_v1_reference.md](3_akida_v1_reference.md)
