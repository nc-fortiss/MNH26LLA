# 7 · Running on the AKD1000 (Jetson AGX Orin)

> **Answers:** how to run our models on the physical Akida board, and what the board measured.
> **Read if:** you're at the Jetson, or need hardware numbers (they're summarized in [6_results.md](6_results.md), section 5).
> **Status:** 2026-10-07. Setup verified on the team's Jetson; the 14k and 50k models ran with chip = simulator exactly.

The board is connected to an NVIDIA Jetson AGX Orin (ARM, `aarch64`). The system Python there is
3.9, too old for `akida` 2.19.3, so we use our own Python 3.11 environment in the home directory.
The organizers' setup and the system Python are not touched. Our board script needs only `akida`
and `numpy`: no TensorFlow, no GPU.

## One-time setup

**0. The driver must be there** (it was: all three print something):
```bash
lspci | grep -i -E "brainchip|1e7c"
lsmod | grep -i akida
ls /dev | grep -i akida
```

**1. Own Python environment** (Python 3.11 via `uv`, no sudo, everything in `~`):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv venv ~/akida-venv --python 3.11
source ~/akida-venv/bin/activate
uv pip install "akida==2.19.3" numpy
python -c "import akida; print(akida.__version__, akida.devices())"     # must list a device
```

**2. Code** (the repo is private: the password git asks for is a GitHub *personal access token*):
```bash
git clone https://github.com/nc-fortiss/MNH26LLA.git
cd MNH26LLA/reference_pipeline
```

**3. Data:** only the val split of `release_v4` is needed (~200 MB). Put it at `~/release_v4/val/`
(the folder must contain `X.npy`, `y.npy`, `valid.npy`, `index.csv`):
```bash
export LANDING_DATA=~/release_v4          # the folder that CONTAINS val/
```

## Every session

```bash
source ~/akida-venv/bin/activate
cd MNH26LLA/reference_pipeline && git pull          # newest models
export LANDING_DATA=~/release_v4

python run_on_akida.py --fbz runs/rot --n 64 --require-hw           # smoke test, seconds
python run_on_akida.py --require-hw 2>&1 | tee hw_run.txt           # all current candidates
python run_on_akida.py --fbz runs/big_relight --require-hw          # one chosen model
```

`run_on_akida.py` prepares the crops exactly like training (per-crop p99 → uint8), maps each model
onto the chip with `hw_only=True` (one hardware pass, or an error), runs it, compares every output
with the bit-accurate simulator, and prints the board's statistics. Per model it writes
`runs/<model>/akida_run_<time>.json`.

## Measured results

Measured results are in [6_results.md](6_results.md), section 5; the raw log of the first session is
`runs/hardware/2026-10-06_jetson_rot_models.txt`. In short: the board is `BC.00.000.002` (the
AKD1000), the models load in one pass with the same NP counts as the virtual AKD1000, and the chip's
outputs are **identical** to the simulator's (max difference 0.0).

**Still open:** the big models (`rot_big`, `big_relight`, `big_lowsun`). In the first session the
log ended right after `rot_big` was mapped, so it's unclear whether it finished.

## If something goes wrong

| symptom | likely cause / fix |
|---|---|
| `akida.devices()` is `[]` but the driver is loaded | `akida` version doesn't match the driver; send `modinfo $(lsmod \| grep -i akida \| awk '{print $1}' \| head -1)` |
| `No Akida board found` with `--require-hw` | environment not activated, or the board isn't visible (check step 0) |
| `not found: [...model.fbz]` | `git pull` first; or a typo in the run name |
| `FileNotFoundError ... val/X.npy` | `LANDING_DATA` points to `val/` itself instead of its parent folder |

## Remove everything again
```bash
rm -rf ~/akida-venv ~/.local/share/uv ~/.local/bin/uv ~/.local/bin/uvx ~/MNH26LLA
```
