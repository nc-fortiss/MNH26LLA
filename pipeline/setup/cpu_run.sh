#!/usr/bin/env bash
# Like wsl_run.sh, but with the GPU hidden: for CPU-only jobs (dataset building, Akida simulator
# evaluation) that must not take GPU memory from a training run in parallel. train.py / evaluate.py
# hide it inside TensorFlow (LANDING_CPU_ONLY): CUDA_VISIBLE_DEVICES="" crashes TF 2.19 on WSL
# ("double free") as soon as it lists devices.
source "$HOME/.venvs/akida-gpu/bin/activate"
cd "$(dirname "$0")/.."
export TF_CPP_MIN_LOG_LEVEL=3 LANDING_CPU_ONLY=1
exec "$@"
