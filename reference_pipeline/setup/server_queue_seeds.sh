#!/usr/bin/env bash
# Seed repeats (seeds 1 and 2) of the four key big-model runs, so step 1-3 differences can be judged
# against seed noise. Needs server_queue_compare.sh first (data, frame sets, Ahmed's datasets).
# Start inside tmux on the server:   tmux new -s seeds 'bash reference_pipeline/setup/server_queue_seeds.sh'
cd "$(dirname "$0")/.."
S="bash setup/server_run.sh"
BIG="--stem-filters 32 --widths 64 128 256 --extra-blocks 256 256"
ROT=$HOME/.cache/landing/rotation/combined
run() { mkdir -p runs/$1; $S python -u train.py --run-name "$@" > runs/$1/train.log 2>&1; echo "EXIT=$?" >> runs/$1/train.log; }
set -x
$S python -u precompute_relit.py --workers 12 > runs/precompute_relit.log 2>&1   # relit copies for rot+relight
for s in 1 2; do
  run rot_big_s$s               $BIG --seed $s --augment rot
  run big_rotframe_s$s          $BIG --seed $s --augment none --train-cache $ROT/base_soft75       --epoch-crops 5972
  run big_relight_gen_s$s       $BIG --seed $s --augment rot+relight
  run big_rotframe_relight_s$s  $BIG --seed $s --augment none --train-cache $ROT/base_soft75_relit --epoch-crops 5972
done
$S python -u evaluate.py --out runs/robustness_eval_seeds.json $(for s in 1 2; do for r in rot_big big_rotframe big_relight_gen big_rotframe_relight; do echo runs/${r}_s$s; done; done) \
    > runs/robustness_eval_seeds.log 2>&1
echo QUEUE_DONE > runs/queue_seeds.done
