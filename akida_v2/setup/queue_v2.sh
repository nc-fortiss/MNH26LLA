#!/usr/bin/env bash
# The v2 experiments, one change at a time against the v1 submission network (big_relight_gen:
# 32-64-128-256 + 2 blocks at 16x16, rotation + relighting, sun 2-40 deg). Run from WSL:
#   bash setup/queue_v2.sh            (≈ 4-5 h on an RTX 4050)
cd "$(dirname "$0")/.."
R=setup/wsl_run.sh
run() { mkdir -p runs/$1; bash $R python -u train.py --run-name "$@" > runs/$1/train.log 2>&1; echo "EXIT=$?" >> runs/$1/train.log; }

run v2_port                                         # 1. same network, v2 layers, 4 bit, ReLU6
run v2_8bit      --bits 8                           # 2. + 8-bit weights and activations
run v2_gelu      --bits 8 --activation gelu         # 3. + GELU (look-up table)
run v2_silu      --bits 8 --activation silu         # 4. + SiLU (look-up table)
run v2_res       --bits 8 --extra-blocks --res-blocks 6               # 5. residual context stack (Add)
run v2_res_skip  --bits 8 --extra-blocks --res-blocks 6 --skip32 64   # 6. + 32x32 shortcut (Concatenate)
echo QUEUE_DONE > runs/queue_v2.done
