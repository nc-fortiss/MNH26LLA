# 6c · Hardware and power: the AKD1000 and a GPU baseline

> **Answers:** do our models run on the real chip with the simulator's accuracy, how fast, and how much power they need, compared with the same network on the Jetson's GPU.
> **Read if:** you need a hardware number or the power argument for the pitch. Overview: [6_results.md](6_results.md). How to run things on the board: [7_hardware_jetson.md](7_hardware_jetson.md).
> **Status:** 2026-10-08. Raw logs in `runs/hardware/`.

## 1. Accuracy and speed on the chip (AKD1000 on a Jetson AGX Orin)

`run_on_akida.py`, full val set (1,544 crops), sessions 2026-10-06 to 2026-10-08. Hidden-test runs
on the chip: [6b_test.md](6b_test.md).

| run | NPs used on the chip | AUC on chip (plain val) | chip = simulator | throughput |
|---|---|---|---|---|
| `rot` | 69 + HRC | 0.9266 | identical (max diff 0.0) | 167–205 fps |
| `rot_relight` | 69 + HRC | 0.9272 | identical | 163–182 fps |
| `rot_lowsun315` | 69 + HRC | 0.9263 | identical | 170–186 fps |
| `rot_ctx2` | 78 + HRC | 0.9354 | identical | 154–183 fps |
| `rot_big` | 65 + HRC | 0.9380 | identical | 111–120 fps |
| `big_relight` | 65 + HRC | 0.9400 | identical | 96 fps |
| `big_lowsun` | 65 + HRC | 0.9388 | identical | 93 fps |
| **`big_relight_gen`** (recommended) | 65 + HRC | **0.9398** | identical | 103–113 fps |
| `big_lowsun_gen` | 65 + HRC | 0.9391 | identical | 96 fps |

- The chip's outputs equal the simulator's **exactly** for every model run, so simulator AUCs are
  valid hardware results.
- Throughput is end-to-end as seen by the Jetson (including the transfer to the board); it is
  highest when all crops go through one call (the upper values, 2026-10-08).

## 2. Power on the chip

`analysis/akida_power.py`, 2026-10-08. The board's meter reports the power of the **whole board**,
which includes its idle ("floor") power of **0.92–0.93 W**, drawn with or without a model. What the
model itself costs is the part above that floor.

| run, map mode | fps | board power | above idle | energy per frame, model only | energy per frame, whole board |
|---|---|---|---|---|---|
| `rot` (14k), default | 205 | 1.19 W | 262 mW | 1.28 mJ | 5.8 mJ |
| `rot_ctx2` (50k), default | 183 | 1.21 W | 278 mW | 1.52 mJ | 6.6 mJ |
| `rot_big` (188k), default | 120 | 1.36 W | 427 mW | 3.56 mJ | 11.3 mJ |
| **`big_relight_gen`** (188k), default | 113 | 1.35 W | **420 mW** | **3.73 mJ** | 12.0 mJ |
| `rot` (14k), minimal | 84 | 0.98 W | 66 mW | 0.78 mJ | 11.7 mJ |
| `big_relight_gen` (188k), minimal | 32 | 1.06 W | 146 mW | 4.59 mJ | 33.5 mJ |

- **Map mode** decides how a model is spread over the chip's 78 neural processors (NPs). The
  default (`AllNps`) spreads each layer over as many NPs as possible: fast, more power at once.
  `Minimal` packs it onto as few as possible (18 instead of 66 for the big model): 3–4× less power,
  but much slower, so the big model's energy per frame rises. (Minimal-mode outputs were not
  compared with the simulator.)
- **Including the board's idle power, the default mode is the most efficient per frame**, because
  each frame finishes sooner.
- **At a realistic camera rate the board's idle power dominates.** At 10 frames per second the
  recommended model adds about 3.7 mJ × 10 /s ≈ **40 mW** to the board's 0.92 W idle.
- How to quote it: "the model needs **3.7 mJ per frame** on the AKD1000, ≈ 40 mW at 10 frames per
  second, up to ~110 frames per second".

## 3. GPU baseline: the same network on the Jetson's GPU

`analysis/export_onnx.py`, `analysis/jetson_gpu_power.sh`; logs in `runs/hardware/2026-10-08_jetson_gpu/`.
The recommended model's float version (before 4-bit quantization; val AUC 0.9428, checked after
export) runs on the Jetson AGX Orin's GPU with TensorRT, power mode MAXN. Power comes from the
module's rails (via `jtop`, every 0.5 s), as the difference to an idle window; the module idles at
**7.1 W**.

| precision, batch | fps | module power above idle | energy per frame above idle, GPU rail | energy per frame above idle, all rails |
|---|---|---|---|---|
| FP16, batch 1 | 7,941 | 18.1 W | 1.84 mJ | 2.28 mJ |
| FP16, batch 64 | 19,231 | 46.9 W | 1.82 mJ | 2.44 mJ |
| INT8, batch 1 | 9,671 | 14.1 W | 1.12 mJ | 1.46 mJ |
| INT8, batch 64 | 32,287 | 41.1 W | 0.91 mJ | 1.27 mJ |
| *AKD1000, for comparison* | *113* | *0.42 W* | – | *3.73 mJ* |

- **Per frame at full load, the GPU is more energy-efficient on this network** (1.3–2.4 mJ vs
  3.7 mJ above idle): the Orin is a much newer chip, our network is a dense CNN, and TensorRT runs
  it at 8,000–32,000 frames per second.
- **The difference is the power envelope.** The AKD1000 board idles at 0.92 W and adds 0.42 W at
  full speed; the Orin module idles at 7.1 W and adds 14–47 W at full load. At a lander-like 10
  frames per second the AKD1000 board draws ≈ 0.96 W, the Orin module ≈ 7.1 W.
- **Caveats:** `trtexec` times the GPU without the host's preprocessing, while the Akida numbers
  include the transfer to the board; MAXN optimizes speed, not efficiency (other power modes need
  sudo); the Akida board needs a host too (here the same Jetson); the INT8 engine is built without
  calibration data, so its speed and power are valid but its accuracy wasn't measured.
