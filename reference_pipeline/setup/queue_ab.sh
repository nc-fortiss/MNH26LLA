#!/usr/bin/env bash
# Experiment queue: stress-set check with reference models, then augmentation A and A+B.
cd "$(dirname "$0")/.."
R=setup/wsl_run.sh
bash $R python -u evaluate.py runs/baseline --reference > runs/stress_eval.log 2>&1; echo "EXIT=$?" >> runs/stress_eval.log
bash $R python -u train.py --run-name rot --augment rot > runs/rot/train.log 2>&1; echo "EXIT=$?" >> runs/rot/train.log
bash $R python -u train.py --run-name rot_lowsun --augment rot+lowsun > runs/rot_lowsun/train.log 2>&1; echo "EXIT=$?" >> runs/rot_lowsun/train.log
echo QUEUE_DONE > runs/queue_ab.done
