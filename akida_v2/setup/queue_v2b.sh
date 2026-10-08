#!/usr/bin/env bash
# Follow-up to queue_v2.sh (waits for it): is the v2_res gain from the skip connections or from
# depth alone, and do the best activation and the best structure add up?
cd "$(dirname "$0")/.."
R=setup/wsl_run.sh
run() { mkdir -p runs/$1; bash $R python -u train.py --run-name "$@" > runs/$1/train.log 2>&1; echo "EXIT=$?" >> runs/$1/train.log; }
until [ -f runs/queue_v2.done ]; do sleep 60; done

run v2_plain6    --bits 8 --extra-blocks 256 256 256 256 256 256       # 7. same depth as v2_res, no skips (v1-legal structure)
run v2_res_gelu  --bits 8 --extra-blocks --res-blocks 6 --activation gelu   # 8. residual stack + GELU
echo QUEUE_DONE > runs/queue_v2b.done
