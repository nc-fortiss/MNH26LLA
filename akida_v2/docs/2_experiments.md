# 2 · The v2 experiments

> **Answers:** which v2 models we train, what each one tests, and how we judge them.
> **Read if:** you want to know why the runs in [3_results.md](3_results.md) exist, or want to add one.
> **Status:** 2026-10-07. Started with [setup/queue_v2.sh](../setup/queue_v2.sh).

## Rules of the comparison

- **One change at a time**, starting from the recommended v1 network (`big_relight_gen` in
  `pipeline/runs/`): stem 32, then 64-128-256 with stride 2, then 2 blocks at 16×16,
  188k parameters.
- **Same training for all**: 40 float epochs, 10 QAT epochs, rotation + physics relighting with sun
  2–40° in both directions, seed 0.
- **Same scoring as v1**: the Akida simulator on plain val, rotated val and both lighting sweeps
  (`pipeline/landing/stress.py`). Since 2026-10-08 that is the team's unified evaluation
  (rotated crops cut from the rotated frame), and all v2 runs were re-scored there ([3_results.md §6](3_results.md)). Models trained with relighting are flattered by the
  relit sweep, so the **shading sweep is the fair lighting test** (cross-evaluation, as on v1).
- **Main criteria:** `val_rot` and `shade_mean` / `shade_worst`. Plain val is a sanity check only.
- **Noise:** two seeds of the same v1 model differ by ≈ 0.001 AUC, so differences below ~0.002
  are not evidence.

## The runs

| # | run | change vs. the previous step | question |
|---|---|---|---|
| 1 | `v2_port` | v1 network with v2 layers (split separable convs, per-channel scales), still 4-bit + ReLU6 | does the move to v2 by itself cost or gain anything? |
| 2 | `v2_8bit` | 8-bit weights and activations | how much of the 4-bit loss comes back? |
| 3 | `v2_gelu` | GELU instead of ReLU6 (8-bit) | does a smooth activation help? |
| 4 | `v2_silu` | SiLU instead of ReLU6 (8-bit) | same, second smooth activation |
| 5 | `v2_res` | the 2 plain 16×16 blocks replaced by **6 residual blocks** (8-bit, ReLU6) | does deep context (receptive field 127 → 255 px, the whole crop) help, now that skips make it trainable? |
| 6 | `v2_res_skip` | run 5 + a 32×32 → 16×16 shortcut with 64 channels (`Concatenate`) | does fine detail from 32×32 help on top? |

Runs 5–6 keep ReLU6, so the skip-connection effect is not mixed up with the activation effect.

**Follow-up runs** ([setup/queue_v2b.sh](../setup/queue_v2b.sh)), added after run 5 came out best:

| # | run | change | question |
|---|---|---|---|
| 7 | `v2_plain6` | 6 plain blocks at 16×16, **no** skips (8-bit, ReLU6). Same depth and almost the same size as run 5 | is run 5's gain from the skip connections, or just from depth and parameters? (This structure would also be legal on v1.) |
| 8 | `v2_res_gelu` | run 5 with GELU | do the best activation and the best structure add up? |

**Round 2: v2-native redesigns** ([setup/queue_v2c.sh](../setup/queue_v2c.sh)). Added after going
through the full MetaTF docs ([1_what_v2_changes.md §6](1_what_v2_changes.md)). Each run makes one
change to the round-1 best, `v2_res_gelu`:

| # | run | change vs. `v2_res_gelu` | question |
|---|---|---|---|
| 9 | `v2_res_gelu_s1` | none, seed 1 | how big is seed noise for v2 models? (decides which round-1 steps are real) |
| 10 | `v2_invres` | 3 ConvNeXt-like blocks (depthwise **7×7**, widen ×2 + GELU, linear 1×1, `Add`) instead of 6 residual blocks | does a large-kernel design, the modern use of `Add` + GELU, beat stacking 3×3 blocks? |
| 11 | `v2_context` | + coarse context: 16 → 8 → 4 and back up with **`DepthwiseConv2DTranspose`**, added at each scale | does a whole-crop view help, e.g. for long low-sun shadows? |
| 12 | `v2_stem7` | input layer **7×7 with 64 filters** instead of 3×3 with 32 | does a richer first look at the raw pixels help? |

`v2_invres` has 1.9× the parameters of `v2_res_gelu` (887k vs 470k), so a gain there is
architecture *and* size. With 3 blocks it already sees the whole crop (receptive field 351 px).

## How to read a result

`train.py` prints and saves a score after every stage: `float → ptq → qat → akida`.
- `float − akida` is the quantization loss. That is where 8-bit (run 2) should show up.
- `float` alone compares architectures and activations before quantization (runs 3–6).
- `akida` is the v2 simulator, i.e. what a v2 chip would output. It agrees with `qat` to 4
  decimals of AUC in every run. Raw scores are identical at 4 bit and differ by ≤ 0.12 at 8 bit
  (`max_abs_diff_vs_qat`; on v1 up to 1.1), which doesn't change the ranking.
