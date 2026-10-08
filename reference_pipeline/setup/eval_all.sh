#!/usr/bin/env bash
# Re-score every model on the general robustness sets (CPU only, safe next to a GPU training run).
cd "$(dirname "$0")/.."
RUNS="big_relight_gen rot_big big_lowsun_gen rot baseline rot_s1 rot_lowsun rot_lowsun315 rot_relight rot_ctx2 big_lowsun big_relight"
bash setup/cpu_run.sh python -u evaluate.py $(for r in $RUNS; do echo runs/$r; done) > runs/robustness_eval.log 2>&1
echo "EXIT=$?" >> runs/robustness_eval.log
