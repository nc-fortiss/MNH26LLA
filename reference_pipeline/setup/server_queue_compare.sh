#!/usr/bin/env bash
# The incremental comparison (see queue_compare.sh) on the GPU server, from raw data to results.
# Start inside tmux on the server:   tmux new -s compare 'bash reference_pipeline/setup/server_queue_compare.sh'
# Builds everything it needs (seeded, so identical to the laptop's sets), then trains and evaluates.
cd "$(dirname "$0")/.."
S="bash setup/server_run.sh"
BIG="--stem-filters 32 --widths 64 128 256 --extra-blocks 256 256"
ROT=$HOME/.cache/landing/rotation/combined
run() { mkdir -p runs/$1; $S python -u train.py --run-name "$@" > runs/$1/train.log 2>&1; echo "EXIT=$?" >> runs/$1/train.log; }
set -x
$S python prepare_data.py
(cd .. && bash reference_pipeline/setup/server_run.sh "cd .. && python -m preprocess.rotation.build_base && \
    python -m preprocess.rotation.build_extension --versions 2 && python -m preprocess.rotation.compose --rule soft75")
$S python -u precompute_frames.py --val --train --workers 12 > runs/precompute_frames.log 2>&1

run big_rotframe          $BIG --augment none --train-cache $ROT/base_soft75       --epoch-crops 5972
run big_rotframe_relight  $BIG --augment none --train-cache $ROT/base_soft75_relit --epoch-crops 5972
run big_noaug             $BIG --augment none
run noaug                 --augment none
$S python -u evaluate.py --out runs/robustness_eval_server.json runs/big_rotframe runs/big_rotframe_relight \
    runs/big_noaug runs/noaug > runs/robustness_eval_compare.log 2>&1
echo QUEUE_DONE > runs/queue_compare.done
