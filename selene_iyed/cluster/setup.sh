#!/usr/bin/env bash
# Run ONCE on the SERVER:   bash ~/selene/cluster/setup.sh
# Builds the Python environment for TensorFlow + the Akida toolchain (MetaTF).
#
# The guide's example image is PyTorch; Akida needs TensorFlow, so we use a plain
# Python 3.11 image and let pip bring TensorFlow + its CUDA libraries. The driver
# (CUDA 13.0) comes in through --nv.
set -euo pipefail

IMG=~/images/py311.sif
VENV=~/venv-akida
AKIDA_VERSION=2.19.1   # version stored inside the reference .fbz files

mkdir -p ~/images
[ -f "$IMG" ] || apptainer pull "$IMG" docker://python:3.11-slim

run() { apptainer exec --nv "$IMG" bash -c "$1"; }

[ -d "$VENV" ] || run "python -m venv $VENV"
run "source $VENV/bin/activate && python -m pip install -U pip"

# Akida toolchain: same version as the reference models, else latest
run "source $VENV/bin/activate && \
     (pip install akida==$AKIDA_VERSION cnn2snn==$AKIDA_VERSION \
      || pip install akida cnn2snn)"
# quantizeml comes as a dependency of cnn2snn; tensorflow as one of quantizeml.
# Add the CUDA libraries for exactly the TensorFlow version pip picked:
run "source $VENV/bin/activate && \
     TFV=\$(python -c 'import tensorflow as tf; print(tf.__version__)') && \
     pip install \"tensorflow[and-cuda]==\$TFV\" pandas scipy matplotlib"

echo "---------------- versions / GPU check ----------------"
run "source $VENV/bin/activate && python - <<'EOF'
import importlib, tensorflow as tf
for m in ('akida', 'cnn2snn', 'quantizeml', 'tensorflow'):
    try:
        print(f'{m:12s}', importlib.import_module(m).__version__)
    except Exception as e:
        print(f'{m:12s} MISSING ({e})')
try:
    import tf_keras; print('tf_keras    ', tf_keras.__version__)
except ImportError:
    print('tf_keras     not installed (keras from tensorflow is used)')
print('GPU:', tf.config.list_physical_devices('GPU'))
EOF"
echo "setup done. Run things with:  bash ~/selene/cluster/run.sh <script.py> [args]"
