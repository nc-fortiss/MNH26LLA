#!/usr/bin/env bash
# Run a command inside the server's container + venv from reference_pipeline/ (the server's version
# of wsl_run.sh), e.g.   bash setup/server_run.sh python train.py --quick
# Data: the release copy in ~/selene/{train,val} (read only). Caches: ~/.cache/landing.
cd "$(dirname "$0")/.."
[ -f ~/.hackathon_env ] && . ~/.hackathon_env                     # the team's GPU, TMPDIR
export LANDING_DATA=${LANDING_DATA:-$HOME/selene} LANDING_CACHE=${LANDING_CACHE:-$HOME/.cache/landing/selene_v4}
export TF_CPP_MIN_LOG_LEVEL=3
exec apptainer exec --nv ~/images/py311.sif bash -c "source ~/venv-refpipe/bin/activate && $*"
