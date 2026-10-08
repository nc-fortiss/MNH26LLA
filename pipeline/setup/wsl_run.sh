#!/usr/bin/env bash
# Run a command inside the akida-gpu env from the project root, e.g.
#   wsl bash setup/wsl_run.sh python train.py --quick
source "$HOME/.venvs/akida-gpu/bin/activate"
cd "$(dirname "$0")/.."
export TF_CPP_MIN_LOG_LEVEL=3
exec "$@"
