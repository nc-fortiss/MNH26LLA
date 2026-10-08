#!/usr/bin/env bash
# Round 2: v2-native redesigns found by going through the full MetaTF docs, each one change
# against the round-1 best (v2_res_gelu: 8-bit, GELU, 6 residual blocks), plus its seed noise.
cd "$(dirname "$0")/.."
R=setup/wsl_run.sh
run() { mkdir -p runs/$1; bash $R python -u train.py --run-name "$@" > runs/$1/train.log 2>&1; echo "EXIT=$?" >> runs/$1/train.log; }
BEST="--bits 8 --activation gelu --extra-blocks --res-blocks 6"

run v2_res_gelu_s1  $BEST --seed 1                              # 9.  seed noise of the best model
run v2_invres       --bits 8 --activation gelu --extra-blocks --res-blocks 3 --res-type invres --res-kernel 7 --res-expand 2
                                                                # 10. ConvNeXt-like: dw 7x7 + expand + linear Add
run v2_context      $BEST --context                             # 11. + coarse context 16 -> 4 -> 16 (DepthwiseConv2DTranspose)
run v2_stem7        $BEST --stem-kernel 7 --stem-filters 64     # 12. larger input layer (7x7, 64 filters)
echo QUEUE_DONE > runs/queue_v2c.done
