# 7 · Running on the AKD1000 (Jetson AGX Orin, over SSH)

> **Answers:** how to run a model on the physical Akida board from your own laptop, keep the Jetson's code up to date, get the results back, and fix the chip when it hangs.
> **Read if:** you want to run something on the chip. Measured numbers are in [6c_hardware_power.md](6c_hardware_power.md) (and only there).
> **Status:** 2026-10-07. Every step tested over SSH: chip-hang fix, git loop, `nohup` runs, logs copied back. All 7 models run so far, including the submission candidate, give chip = simulator exactly.

The board is connected to an NVIDIA Jetson AGX Orin (ARM, `aarch64`). The Jetson's system Python is
3.9, too old for `akida` 2.19.3, so we use our own Python 3.11 environment in the home directory;
the organizers' setup and the system Python are not touched. Our board script needs only `akida`
and `numpy`: no TensorFlow, no GPU.

## The setup at a glance

| what | where |
|---|---|
| Jetson | `marius@10.0.32.38` (hostname `NC-Jetson-AGX-Orin`), reachable from the same network |
| repo on the Jetson | `~/obhHackathon/MNH26LLA` (= `/home/marius/obhHackathon/MNH26LLA`) |
| Python environment | `~/akida-venv` (Python 3.11, `akida` 2.19.3, `numpy`) |
| data (val split only) | `~/release_v4/val/`, so `LANDING_DATA=~/release_v4` |
| hardware logs | `~/hw_logs/` on the Jetson, copied to `runs/hardware/` in git afterwards |
| per-model results | `runs/<model>/akida_run_<time>.json` on the Jetson (not in git) |

**The rule: edit code only on your laptop.** Code and models (`runs/*/model.fbz`) travel through git:
laptop `git push`, then Jetson `git pull`. Never edit files in the Jetson's clone, or `git pull` starts
to conflict.

The board is shared by the whole team, and only one program can use the chip at a time.

## Every session

### 1. Push your changes (laptop)

From the repo root:
```bash
git add -A
git commit -m "what you changed"
git push
```
Teammates share `main`. For lots of small test commits, use your own branch (`git switch -c <branch>`,
then `git push -u origin <branch>`) and switch the Jetson to it in step 2.

### 2. Log in and update (Jetson)

```bash
ssh marius@10.0.32.38
source ~/akida-venv/bin/activate
cd ~/obhHackathon/MNH26LLA && git pull
cd reference_pipeline
export LANDING_DATA=~/release_v4
```

- `git pull` asks for a password: that's a **GitHub personal access token** (the repo is private). To
  type it only once a day: `git config --global credential.helper 'cache --timeout=36000'`. Don't use
  `store`, which saves the token as plain text on a shared account.
- **Your own branch:** `git fetch && git switch <branch>` instead of `git pull`. Run `git switch main`
  when you're done, so the next person finds the clone as they expect.

### 3. Check the chip, then run (Jetson)

```bash
akida devices                                        # must print: PCIe/NSoC_v2/0  (= the AKD1000)
ps aux | grep run_on_akida | grep -v grep            # empty = nobody else is using the chip
```
If `akida devices` fails with `errno(110): Connection timed out`, see [If the chip hangs](#if-the-chip-hangs).

**Smoke test** (smallest model, 64 crops, a few seconds):
```bash
python run_on_akida.py --fbz runs/rot --n 64 --require-hw
```

**Real runs:** start them with `nohup`, so the run keeps going if your SSH connection drops, and write
the log outside the repo:
```bash
mkdir -p ~/hw_logs
nohup python -u run_on_akida.py --fbz runs/big_relight --require-hw > ~/hw_logs/$(date +%F)_big_relight.txt 2>&1 &
tail -f ~/hw_logs/$(date +%F)_big_relight.txt        # Ctrl+C stops watching, not the run
```
`-u` makes Python write its output straight away; without it the log stays empty for a long time.

**How long it takes:** well under a minute per model for the full val set (1,544 crops, including
the simulator check). On 2026-10-07 the four small models together took about a minute.

| option | effect |
|---|---|
| `--fbz runs/a runs/b` | run these models one after another (run folders or `.fbz` files) |
| *(no `--fbz`)* | all current candidates (the `CANDIDATES` list in [run_on_akida.py](../run_on_akida.py)). The list changes over time: to repeat an old session, name its models with `--fbz` |
| `--n 64` | only the first 64 val crops (quick check) |
| `--require-hw` | stop with an error if there's no board. **Always use it on the Jetson**: without it the script quietly falls back to the simulator |
| `--no-sim-check` | skip the chip-vs-simulator comparison (faster) |

**New models:** smoke test them with `--n 64` first. It takes seconds and shows straight away whether
the model loads onto the chip.

What `run_on_akida.py` does: it prepares the crops exactly like training (per-crop p99 → uint8),
maps each model onto the chip with `hw_only=True` (one hardware pass, or an error), runs it, compares
every output with the bit-accurate simulator, and prints the board's statistics (frame rate; power
and energy per frame when the run is long enough to measure them).

### 4. Get the results back (laptop)

From the repo root, copy the log into `runs/hardware/` and commit it there (not on the Jetson):
```bash
scp marius@10.0.32.38:~/hw_logs/2026-10-07_big_relight.txt reference_pipeline/runs/hardware/
git add reference_pipeline/runs/hardware && git commit -m "board run: big_relight" && git push
```
The per-model JSON files aren't in git. Copy them if you need them:
```bash
scp 'marius@10.0.32.38:~/obhHackathon/MNH26LLA/reference_pipeline/runs/big_relight/akida_run_*.json' reference_pipeline/runs/big_relight/
```
New hardware numbers go into [6c_hardware_power.md](6c_hardware_power.md) (test runs: [6b_test.md](6b_test.md)), and nowhere else.

### Short runs in one command

Steps 2 and 3 from your laptop in one line. Keep the single quotes: they stop your own shell from
reading `~` and `&&`, so the Jetson gets them.
```bash
ssh -t marius@10.0.32.38 'source ~/akida-venv/bin/activate && cd ~/obhHackathon/MNH26LLA && git pull && cd reference_pipeline && LANDING_DATA=~/release_v4 python run_on_akida.py --fbz runs/rot --n 64 --require-hw'
```
`-t` lets `git pull` ask for the token. Only use this for short runs: if the connection drops, the
run stops. Long runs go through `nohup` (step 3).

## If the chip hangs

**Symptom:** `akida devices` or `run_on_akida.py` fails with
`RuntimeError: Error reading at 0xf0000010 len: 4 errno(110): Connection timed out`, or
`sudo dmesg | tail` shows `akida-pcie ...: DMA wait completion timed out`.

**Cause:** the chip has stopped answering. The driver is still loaded and the chip is still on the
PCIe bus. On 2026-10-07 it had been in this state since the evening before; `dmesg` showed the PCIe
link dropping and coming back before the first timeout. What triggered it is unknown: `rot_big` was
suspected (the 2026-10-06 log ended right after it was mapped), but on 2026-10-07 it ran fine, both
with 64 crops and on the full val set.

**Fix** (needs the `marius` password for `sudo`):
```bash
ps aux | grep -i -E "python|akida" | grep -v grep    # nobody's run still going? (jtop lines are only the system monitor)
sudo rmmod akida_pcie && sudo modprobe akida_pcie    # reload the driver: resets the chip
akida devices                                        # should list PCIe/NSoC_v2/0 again
```
Still failing? `sudo reboot` (this kicks everyone off the Jetson, so tell the team), wait a minute
and log in again. If even that doesn't help, run `sudo shutdown now`, unplug the power for 10 seconds
and plug it back in.

## If something else goes wrong

| symptom | likely cause / fix |
|---|---|
| `errno(110): Connection timed out`; `DMA wait completion timed out` in `dmesg` | the chip hangs: [reload the driver](#if-the-chip-hangs) |
| `ssh` times out | the Jetson's address may have changed: on the Jetson, `hostname -I` prints two addresses; use the first (the second, `172.17.0.1`, is Docker's internal network) |
| `akida.devices()` is `[]` but the driver is loaded | `akida` version doesn't match the driver; send `modinfo $(lsmod \| grep -i akida \| awk '{print $1}' \| head -1)` |
| `No Akida board found` with `--require-hw` | environment not activated, or the board isn't visible (check the driver, one-time setup step 0) |
| `not found: [...model.fbz]` | `git pull` first; or a typo in the run name |
| `FileNotFoundError ... val/X.npy` | `LANDING_DATA` points to `val/` itself instead of its parent folder |

## One-time setup

Already done on the team's Jetson; needed only for a fresh account or a new machine.

**On your laptop: SSH access.** You need the password of the `marius` account (ask the team). `ssh`
and `scp` are built into Windows 10/11, macOS and Linux; all commands in this document work in
PowerShell and in bash as written. Optional, to log in without a password (an SSH key):
```bash
ssh-keygen -t ed25519                     # press Enter at every question
# Windows (PowerShell):
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh marius@10.0.32.38 'mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys'
# macOS / Linux:
ssh-copy-id marius@10.0.32.38
```

**On the Jetson:**

0. The driver must be there (all three print something):
   ```bash
   lspci | grep -i -E "brainchip|1e7c"
   lsmod | grep -i akida
   ls /dev | grep -i akida
   ```
1. Own Python environment (Python 3.11 via `uv`, no sudo, everything in `~`):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source ~/.local/bin/env
   uv venv ~/akida-venv --python 3.11
   source ~/akida-venv/bin/activate
   uv pip install "akida==2.19.3" numpy
   python -c "import akida; print(akida.__version__, akida.devices())"     # must list a device
   ```
2. Code (the repo is private: the password git asks for is a GitHub *personal access token*):
   ```bash
   mkdir -p ~/obhHackathon && cd ~/obhHackathon
   git clone https://github.com/nc-fortiss/MNH26LLA.git
   ```
3. Data: only the val split of `release_v4` is needed (~200 MB). Put it at `~/release_v4/val/` (the
   folder must contain `X.npy`, `y.npy`, `valid.npy`, `index.csv`); `LANDING_DATA` then points to
   `~/release_v4`, the folder that *contains* `val/`.

**Remove everything again:**
```bash
rm -rf ~/akida-venv ~/.local/share/uv ~/.local/bin/uv ~/.local/bin/uvx ~/obhHackathon/MNH26LLA ~/hw_logs
```

## Measuring power

`run_on_akida.py` prints the board's statistics, but those cover only the **last** inference call,
and the power meter samples slowly: a short call (a small last batch, or a fast model) contains no
power sample at all. `analysis/akida_power.py` therefore runs all crops in one call per model and
also reads the board's idle (floor) power, so the model's own share can be separated:

```bash
scp reference_pipeline/analysis/akida_power.py marius@10.0.32.38:hw_models/        # from the laptop
python ~/hw_models/akida_power.py ~/hw_models/rot/model.fbz ~/hw_models/big_relight_gen/model.fbz \
    --modes AllNps Minimal                                                         # on the Jetson
```

## Hardware session log

| date | what ran | log (`runs/hardware/`) |
|---|---|---|
| 2026-10-06 | smoke test + `rot`, `rot_relight`, `rot_lowsun315`, `rot_ctx2`; log ends after `rot_big` was mapped | `2026-10-06_jetson_rot_models.txt` |
| 2026-10-07 | chip hung, driver reloaded; smoke test | `2026-10-07_rerun_smoke.txt` |
| 2026-10-07 | rerun of the four small models: same scores as the day before | `2026-10-07_rerun_4models.txt` |
| 2026-10-07 | `rot_big` with 64 crops, then the full val set: runs fine | `2026-10-07_rot_big_n64.txt`, `2026-10-07_rot_big_full.txt` |
| 2026-10-07 | `big_relight` with 64 crops, then `big_relight` + `big_lowsun` on the full val set (run by Claude over SSH; the Jetson's clone already had both models): both identical to the simulator | `2026-10-07_big_relight_n64.txt`, `2026-10-07_big_models_full.txt` |
| 2026-10-07 | `big_relight_gen` (current candidate, copied to `~/hw_models/` outside the clone by Claude over SSH): 64 crops, then the full val set; identical to the simulator | `2026-10-07_big_relight_gen_n64.txt`, `2026-10-07_big_relight_gen_full.txt` |
| 2026-10-07 | `big_lowsun_gen` (backup), same way: identical to the simulator | `2026-10-07_big_lowsun_gen_n64.txt`, `2026-10-07_big_lowsun_gen_full.txt` |
| 2026-10-08 | power: board idle floor, and `rot`, `rot_ctx2`, `rot_big`, `big_relight_gen` on the full val set in one call each (`analysis/akida_power.py`, copied to `~/hw_models/`) | `2026-10-08_power_floor.txt` |
| 2026-10-08 | power in both map modes (`AllNps`, `Minimal`) for `rot` and `big_relight_gen` | `2026-10-08_power_map_modes.txt` |
| 2026-10-08 | GPU baseline: `big_relight_gen` float model with TensorRT (FP16, INT8; batch 1, 64), power via `jtop` (`analysis/jetson_gpu_power.sh`, in `~/hw_models/gpu/`); Akida board not used | `2026-10-08_jetson_gpu/` |

Results of all sessions: [6c_hardware_power.md](6c_hardware_power.md) and [6b_test.md](6b_test.md).
