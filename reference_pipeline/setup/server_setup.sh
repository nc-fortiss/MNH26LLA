#!/usr/bin/env bash
# One-time setup on the hackathon GPU server (gpusrv03: Apptainer, no Docker, no root).
# Run on the server from the repo copy:   bash reference_pipeline/setup/server_setup.sh
# Uses the team's Python 3.11 image (~/images/py311.sif, docker://python:3.11-slim) and builds its
# OWN venv (~/venv-refpipe) with this pipeline's pins (akida 2.19.3, as on the laptop and the
# Jetson), so the team's ~/venv-akida (akida 2.19.1) is left untouched.
set -e
cd "$(dirname "$0")/../.."
[ -f ~/.hackathon_env ] && . ~/.hackathon_env                     # the team's GPU, TMPDIR
IMG=~/images/py311.sif VENV=~/venv-refpipe
[ -f $IMG ] || apptainer pull $IMG docker://python:3.11-slim
[ -d $VENV ] || apptainer exec --nv $IMG python -m venv $VENV
apptainer exec --nv $IMG bash -c "source $VENV/bin/activate && python -m pip install -q -U pip && \
    python -m pip install -q -r reference_pipeline/setup/requirements.txt"
apptainer exec --nv $IMG bash -c "source $VENV/bin/activate && python -c \
  'import tensorflow as tf, akida, cnn2snn, quantizeml; print(tf.__version__, akida.__version__, tf.config.list_physical_devices(\"GPU\"))'"
