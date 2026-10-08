#!/usr/bin/env bash
# Run a command inside the akida-gpu env (same env as pipeline) from akida_v2/, e.g.
#   wsl bash setup/wsl_run.sh python train.py --quick
source "$HOME/.venvs/akida-gpu/bin/activate"
cd "$(dirname "$0")/.."
export TF_CPP_MIN_LOG_LEVEL=3
exec "$@"
