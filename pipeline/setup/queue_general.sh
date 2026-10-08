#!/usr/bin/env bash
# General lighting randomization (sun 2-40 deg, both directions), then the general robustness
# evaluation (rotation + lighting sweep) of all models. Waits for precompute_relit.py (train + sweep).
cd "$(dirname "$0")/.."
R=setup/wsl_run.sh
BIG="--stem-filters 32 --widths 64 128 256 --extra-blocks 256 256"
until grep -q "^EXIT=" runs/precompute_general.log 2>/dev/null; do sleep 20; done
bash $R python -u train.py --run-name big_relight_gen $BIG --augment rot+relight > runs/big_relight_gen/train.log 2>&1; echo "EXIT=$?" >> runs/big_relight_gen/train.log
bash $R python -u train.py --run-name big_lowsun_gen $BIG --augment rot+lowsun > runs/big_lowsun_gen/train.log 2>&1; echo "EXIT=$?" >> runs/big_lowsun_gen/train.log
bash $R python -u evaluate.py --out runs/robustness_eval.json runs/baseline runs/rot runs/rot_s1 runs/rot_lowsun runs/rot_lowsun315 runs/rot_relight runs/rot_ctx2 runs/rot_big runs/big_lowsun runs/big_relight runs/big_lowsun_gen runs/big_relight_gen > runs/robustness_eval.log 2>&1; echo "EXIT=$?" >> runs/robustness_eval.log
echo QUEUE_DONE > runs/queue_general.done
