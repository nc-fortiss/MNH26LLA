#!/usr/bin/env bash
# Test day on the laptop (WSL, CPU only): every v1 run, every v2 run and the reference arms on the
# hidden test split, three jobs in parallel. LANDING_DATA must contain test/ (see docs/6, section 8).
cd "$(dirname "$0")/.."
export LANDING_DATA=${LANDING_DATA:-$HOME/data_v4}
E="bash setup/cpu_run.sh python -u evaluate.py --split test"
V1=$(for f in runs/*/model.fbz; do echo -n "$(dirname $f) "; done)
V2=$(ls -d ../akida_v2/runs/v2_*/ | while read d; do [ -f $d/model.fbz ] && echo -n "$d "; done)
V2A=$(echo $V2 | tr " " "\n" | head -6 | tr "\n" " "); V2B=$(echo $V2 | tr " " "\n" | tail -n +7 | tr "\n" " ")
$E --out runs/test_eval_v1.json $V1 > runs/test_eval_v1.log 2>&1 &
$E --out runs/test_eval_v2a.json $V2A > runs/test_eval_v2a.log 2>&1 &
$E --reference --out runs/test_eval_v2b_ref.json $V2B > runs/test_eval_v2b_ref.log 2>&1 &
wait
echo DONE > runs/test_eval.done
