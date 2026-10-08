"""Same network, conventional hardware: latency, throughput and power on a GPU (or CPU),
to put the AKD1000 numbers next to a standard deep-learning accelerator.

    bash cluster/run.sh bench_gpu.py runs/aug_relu6_seed0/float.h5        # server RTX A5000
    CUDA_VISIBLE_DEVICES= bash cluster/run.sh bench_gpu.py runs/aug_relu6_seed0/float.h5 --cpu

Run it ONLY when nobody else uses the GPU (nvidia-smi), otherwise power and speed are wrong.
GPU power comes from nvidia-smi (whole board), sampled every 100 ms: idle first, then under load.
Reported: batch-1 latency (one image at a time, as a lander would), batch-64 throughput,
board power under load, power above idle, energy per frame = power / throughput.
The float32 Keras model is used (what a GPU would run); the chip runs the 4-bit version.
"""
import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np


def gpu_power_sampler(samples, stop):
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits",
                                  "-i", "0"], capture_output=True, text=True, timeout=2).stdout
            samples.append(float(out.strip().splitlines()[0]))
        except Exception:  # noqa: BLE001 -- no GPU / no nvidia-smi: power stays unknown
            return
        time.sleep(0.1)


def measure_power(fn, seconds):
    samples, stop = [], threading.Event()
    t = threading.Thread(target=gpu_power_sampler, args=(samples, stop), daemon=True)
    t.start()
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        n += fn()
    dt = time.time() - t0
    stop.set()
    t.join()
    return n / dt, (float(np.mean(samples)) if samples else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5")
    ap.add_argument("--cpu", action="store_true", help="label the run as CPU (hide the GPU yourself)")
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args()

    import tensorflow as tf
    from akida_utils import get_keras
    keras = get_keras()
    model = keras.models.load_model(a.h5, compile=False)
    device = "CPU" if a.cpu or not tf.config.list_physical_devices("GPU") else "GPU"
    name = "unknown"
    if device == "GPU":
        name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
                              capture_output=True, text=True).stdout.strip()
    print(f"{a.h5}: {model.count_params():,} params on {device} ({name})")

    x1 = np.random.default_rng(0).integers(0, 256, (1, 256, 256, 1), dtype=np.uint8)
    x64 = np.random.default_rng(1).integers(0, 256, (64, 256, 256, 1), dtype=np.uint8)
    f = tf.function(lambda x: model(x, training=False))
    for _ in range(20):                      # warm-up (graph build, kernel selection)
        f(x1).numpy()
        f(x64).numpy()

    # idle power
    _, idle = measure_power(lambda: (time.sleep(0.05), 0)[1], 3.0)
    # batch 1: latency
    lat = []
    for _ in range(300):
        t = time.perf_counter()
        f(x1).numpy()
        lat.append(time.perf_counter() - t)
    fps1, p1 = measure_power(lambda: (f(x1).numpy(), 1)[1], a.seconds)
    # batch 64: throughput
    fps64, p64 = measure_power(lambda: (f(x64).numpy(), 64)[1], a.seconds)

    res = {"model": a.h5, "params": model.count_params(), "device": device, "device_name": name,
           "latency_ms_b1_median": round(1000 * float(np.median(lat)), 2),
           "latency_ms_b1_p95": round(1000 * float(np.percentile(lat, 95)), 2),
           "fps_b1": round(fps1, 1), "fps_b64": round(fps64, 1),
           "power_idle_w": idle, "power_b1_w": p1, "power_b64_w": p64}
    for b, fps, p in (("b1", fps1, p1), ("b64", fps64, p64)):
        if p is not None:
            res[f"energy_mj_{b}"] = round(1000 * p / fps, 2)
            res[f"energy_above_idle_mj_{b}"] = round(1000 * (p - idle) / fps, 2) if idle else None
    print(json.dumps(res, indent=2))
    out = Path(a.h5).with_name(f"bench_{device.lower()}.json")
    out.write_text(json.dumps(res, indent=2))
    print("saved", out)
    print("\nAKD1000 reference (ours v1, board): 145 fps, 6.9 ms/frame, 1.09 W, 7.05 mJ/frame")


if __name__ == "__main__":
    main()
