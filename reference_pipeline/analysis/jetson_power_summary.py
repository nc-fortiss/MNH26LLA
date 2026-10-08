"""Summarize a jetson_gpu_power.sh folder: power above idle and energy per frame per run.

    python3 jetson_power_summary.py gpu_power_<date>/          (plain Python 3, no packages needed)

Power logs (jtop_power_log.py, or tegrastats as root) contain the rails as `NAME <now>mW/<avg>mW`. For every log the mean of the
`now` values is taken per rail; the idle log gives the baseline. Throughput comes from trtexec
(`Throughput: X qps`, one query = one batch). Energy per frame above idle = (P_run - P_idle) / fps.
"""
import re
import statistics
import sys
from pathlib import Path

RAIL = re.compile(r"(\w+) (\d+)mW/(\d+)mW")


def rails(log: Path) -> dict:
    vals = {}
    for line in log.read_text().splitlines():
        for name, now, _ in RAIL.findall(line):
            vals.setdefault(name, []).append(int(now))
    return {k: statistics.mean(v) for k, v in vals.items()}


def main():
    d = Path(sys.argv[1])
    idle = rails(d / "idle.log")
    names = sorted(idle)
    print("idle power per rail (mW):", ", ".join(f"{k} {idle[k]:.0f}" for k in names))
    gpu = [k for k in names if "GPU" in k.upper()]
    rail_names = [k for k in names if k != "TOTAL"]                 # TOTAL (jtop) = sum of the rails
    print(f"\n{'run':12s} {'fps':>8s} " + " ".join(f"{k + ' +mW':>16s}" for k in names) +
          f" {'mJ/frame (GPU rail)':>20s} {'mJ/frame (all rails)':>21s}")
    for log in sorted(d.glob("run_*.log")):
        tag = log.stem.removeprefix("run_")
        b = int(tag.split("_b")[1])
        m = re.search(r"Throughput: ([\d.]+) qps", (d / f"trt_{tag}.txt").read_text())
        fps = float(m.group(1)) * b
        r = rails(log)
        above = {k: r[k] - idle[k] for k in names}
        e_gpu = sum(above[k] for k in gpu) / fps
        e_all = (above["TOTAL"] if "TOTAL" in above else sum(above[k] for k in rail_names)) / fps
        print(f"{tag:12s} {fps:8.1f} " + " ".join(f"{above[k]:16.0f}" for k in names) + f" {e_gpu:20.3f} {e_all:21.3f}")


if __name__ == "__main__":
    main()
