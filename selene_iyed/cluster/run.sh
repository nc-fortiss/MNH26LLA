#!/usr/bin/env bash
# Run a script of this repo on the SERVER, inside the container + venv, logged.
#   bash ~/selene/cluster/run.sh inspect_reference.py
#   bash ~/selene/cluster/run.sh akida_check.py --activations
# For long jobs start it inside tmux first:  tmux new -s train   (detach: Ctrl-b d)
set -euo pipefail
IMG=~/images/py311.sif
VENV=~/venv-akida
mkdir -p ~/selene/logs
LOG=~/selene/logs/$(basename "$1" .py)_$(date +%m%d_%H%M).log
apptainer exec --nv "$IMG" bash -c \
    "source $VENV/bin/activate && cd ~/selene && python -u $*" 2>&1 | tee "$LOG"
echo "log: $LOG"
