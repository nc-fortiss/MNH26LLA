#!/usr/bin/env bash
# Step 4, albedo randomization, on the GPU server. Start inside tmux:
#     tmux new -d -s albedo 'bash reference_pipeline/setup/server_queue_albedo.sh'
# 1. albedo test sets (CPU): synthetic + real Clementine patches (precompute_albedo.py)
# 2. waits until the shared GPU has been free for 10 minutes (teammates' runs first)
# 3. trains step 2 + albedo and step 3 + albedo, scores them, and scores every model on the albedo sets
cd "$(dirname "$0")/.."
S="bash setup/server_run.sh"
BIG="--stem-filters 32 --widths 64 128 256 --extra-blocks 256 256"
ROT=$HOME/.cache/landing/rotation/combined
TIF=$HOME/data_albedo/clementine_750nm_118m.tif
run() { mkdir -p runs/$1; $S python -u train.py --run-name "$@" > runs/$1/train.log 2>&1; echo "EXIT=$?" >> runs/$1/train.log; }
set -x

until [ -f $HOME/data_albedo/download.done ]; do sleep 60; done
$S "python -m pip install -q tifffile && nice -n 19 python -u precompute_albedo.py --clementine $TIF" > runs/precompute_albedo.log 2>&1

free=0                                                              # GPU free for 10 min in a row
while [ $free -lt 10 ]; do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then free=$((free + 1)); else free=0; fi
  sleep 60
done

run big_relight_gen_albedo      $BIG --augment rot+relight+albedo
run big_rotframe_relight_albedo $BIG --augment albedo --train-cache $ROT/base_soft75_relit --epoch-crops 5972
E="$S LANDING_CPU_ONLY=1 LANDING_REFERENCE=$HOME/refpipe/reference nice -n 19 python -u"
$E evaluate.py --out runs/eval_albedo_new.json runs/big_relight_gen_albedo runs/big_rotframe_relight_albedo > runs/eval_albedo_new.log 2>&1
$E evaluate.py --all --sets "albedo.*" --out runs/eval_albedo_all.json > runs/eval_albedo_all.log 2>&1
$E analysis/mission_metrics.py runs/big_relight_gen_albedo runs/big_rotframe_relight_albedo > runs/mission_albedo.log 2>&1
echo QUEUE_DONE > runs/queue_albedo.done
