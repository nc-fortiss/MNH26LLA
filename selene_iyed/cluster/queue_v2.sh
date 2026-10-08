#!/usr/bin/env bash
# v2 training queue. Run on the SERVER inside tmux:
#   tmux new -s v2
#   bash ~/selene/cluster/queue_v2.sh            # stage 1: the three v2 architectures (+ ablation)
#   bash ~/selene/cluster/queue_v2.sh seeds v2m  # stage 2: seeds 1 + 2 of the winner
# Ctrl-b d to detach. Each run writes runs/<name>/ and logs/train_v2_*.log.
# The team account is shared: check `nvidia-smi` / `ps -u $USER` first; two trainings at once
# both get slower (12 CPUs, 24 GB RAM, one GPU for the whole team).
set -uo pipefail
cd ~/selene
RUN="bash cluster/run.sh"

# val sets + lighting sweep (skipped if already built)
[ -d prepared/relit_e2 ] || $RUN make_val_sets.py --sweep

if [ "${1:-arch}" = "seeds" ]; then
    ARCH=${2:-v2m}
    for s in 1 2; do $RUN train_v2.py --arch "$ARCH" --seed $s; done
else
    $RUN train_v2.py --arch v2m                    # Ahmed's medium net + relight + frame rotation
    $RUN train_v2.py --arch v2l                    # k-hesselmann's big net, same recipe
    $RUN train_v2.py --arch v2x                    # medium + 4 context blocks (whole-crop view)
    $RUN train_v2.py --arch v2m --relight-p 0      # ablation: what does relighting buy?
fi

$RUN compare_runs.py
