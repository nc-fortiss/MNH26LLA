#!/usr/bin/env bash
# Create the GPU training environment inside WSL2 (Ubuntu, Python 3.10-3.12).
# Usage:  bash setup/setup_wsl.sh   (from Windows: wsl bash <path-to>/setup/setup_wsl.sh)
set -euo pipefail

VENV="${VENV:-$HOME/.venvs/akida-gpu}"
HERE="$(cd "$(dirname "$0")" && pwd)"

python3 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel
python -m pip install -r "$HERE/requirements.txt"

# make the env selectable as a notebook kernel ("Python (akida-gpu)")
python -m ipykernel install --user --name akida-gpu --display-name "Python (akida-gpu)"

echo "--- verification ---"
TF_CPP_MIN_LOG_LEVEL=2 python - <<'EOF'
import tensorflow as tf, akida, cnn2snn, quantizeml
print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))
print("akida", akida.__version__, "| cnn2snn", cnn2snn.__version__, "| quantizeml", quantizeml.__version__)
print("virtual AKD1000 NPs:", len(akida.AKD1000().mesh.nps))
EOF
echo "Done. Activate with: source $VENV/bin/activate"
