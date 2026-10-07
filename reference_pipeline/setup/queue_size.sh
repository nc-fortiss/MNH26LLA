#!/usr/bin/env bash
# Experiment queue 2: seed noise for "rot", then bigger models (NP budget is free).
cd "$(dirname "$0")/.."
R=setup/wsl_run.sh
bash $R python -u train.py --run-name rot_s1 --seed 1 > runs/rot_s1/train.log 2>&1; echo "EXIT=$?" >> runs/rot_s1/train.log
bash $R python -u train.py --run-name rot_ctx2 --extra-blocks 128 128 > runs/rot_ctx2/train.log 2>&1; echo "EXIT=$?" >> runs/rot_ctx2/train.log
bash $R python -u train.py --run-name rot_big --stem-filters 32 --widths 64 128 256 --extra-blocks 256 256 > runs/rot_big/train.log 2>&1; echo "EXIT=$?" >> runs/rot_big/train.log
echo QUEUE_DONE > runs/queue_size.done
