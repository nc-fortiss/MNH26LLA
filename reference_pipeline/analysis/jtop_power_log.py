"""Log the Jetson's power rails every 0.5 s via jtop, until killed (used by jetson_gpu_power.sh).

    python3 jtop_power_log.py out.log

tegrastats only shows the rails to root on this Jetson; the jtop service (group `jtop`) reads them
for normal users (0.5 s is the fastest interval it accepts). Lines use tegrastats' rail format (`NAME <now>mW/<avg>mW`), plus `TOTAL`, so
jetson_power_summary.py can parse either.
"""
import sys
import time

from jtop import jtop

with jtop(interval=0.5) as j, open(sys.argv[1], "w") as f:
    while j.ok():
        p = j.power
        rails = " ".join(f"{k} {v['power']}mW/{v['avg']}mW" for k, v in p["rail"].items() if "_" in k)
        f.write(f"{time.time():.2f} {rails} TOTAL {p['tot']['power']}mW/{p['tot']['avg']}mW\n")
        f.flush()
