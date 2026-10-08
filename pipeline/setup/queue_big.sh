#!/usr/bin/env bash
# Best architecture so far (rot_big) + low-sun augmentation.
cd "$(dirname "$0")/.."
R=setup/wsl_run.sh
BIG="--stem-filters 32 --widths 64 128 256 --extra-blocks 256 256"
bash $R python -u train.py --run-name big_relight $BIG --augment rot+relight > runs/big_relight/train.log 2>&1; echo "EXIT=$?" >> runs/big_relight/train.log
bash $R python -u train.py --run-name big_lowsun $BIG --augment rot+lowsun > runs/big_lowsun/train.log 2>&1; echo "EXIT=$?" >> runs/big_lowsun/train.log
echo QUEUE_DONE > runs/queue_big.done
