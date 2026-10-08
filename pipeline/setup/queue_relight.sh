#!/usr/bin/env bash
# Augmentation decision runs (same 14k model as runs/rot and runs/rot_lowsun, so directly comparable).
cd "$(dirname "$0")/.."
R=setup/wsl_run.sh
# (waits removed: GPU is free)
bash $R python -u train.py --run-name rot_relight --augment rot+relight > runs/rot_relight/train.log 2>&1; echo "EXIT=$?" >> runs/rot_relight/train.log
bash $R python -u train.py --run-name rot_lowsun315 --augment rot+lowsun > runs/rot_lowsun315/train.log 2>&1; echo "EXIT=$?" >> runs/rot_lowsun315/train.log
echo QUEUE_DONE > runs/queue_relight.done
