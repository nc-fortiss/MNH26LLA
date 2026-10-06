"""Physics relighting: alignment-free calibration -- does the relit frame have as much shadow as the real
low-sun partner of the same ground? Grid over the main parameters on same-side train pairs."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from landing.config import DATA_DIR  # noqa: E402
from landing.relight import RelightParams, load_frames, relight_frame  # noqa: E402

fr = pd.read_csv(DATA_DIR / "train" / "index.csv").iloc[::4].reset_index(drop=True)
km = np.pi * 1737.4 / 180
lat, lon = fr.center_lat_deg.to_numpy(), fr.center_lon_deg.to_numpy()
d = np.hypot((lat[:, None] - lat[None]) * km, (lon[:, None] - lon[None]) * np.cos(np.radians(lat))[:, None] * km)
e = fr.sun_elevation_deg.to_numpy(); side = np.asarray(fr.pass_side, str)
ok = (d < 5) & (side[:, None] == side[None]) & (e[:, None] - e[None] > 7) & (e[None] < 14)
pairs = sorted(zip(*np.nonzero(ok)), key=lambda ij: d[ij])[:20]
print(f"{len(pairs)} same-side pairs, centres {np.mean([d[p] for p in pairs]):.1f} km apart on average, "
      f"sun {np.mean([e[i] for i, _ in pairs]):.1f} -> {np.mean([e[j] for _, j in pairs]):.1f} deg")


def shadow_share(img):
    n = np.clip(img / np.percentile(img, 99), 0, 1)
    return (n < 0.05).mean()


frames = {}
for i, j in pairs:
    for k in (i, j):
        if k not in frames:
            f, m = load_frames("train", frames=[k]); frames[k] = (f[0], m.iloc[0])
real = np.array([shadow_share(frames[j][0]) for _, j in pairs])
src = np.array([shadow_share(frames[i][0]) for i, _ in pairs])
print(f"shadow share: high-sun source {src.mean():.1%} | REAL low-sun partner {real.mean():.1%}  <- target\n")
rows = []
for n, win, hp, gain in itertools.product((1.0, 2.0), (31, 127, 511), (3.0, 8.0), (1.0, 1.5, 2.0)):
    p = RelightParams(n=n, flat_win=win, hp_km=hp, relief_gain=gain, soft_deg=0.0)
    sim = np.array([shadow_share(relight_frame(frames[i][0], frames[i][1], float(frames[j][1].sun_elevation_deg), p)[0])
                    for i, j in pairs])
    rows.append((n, win, hp, gain, sim.mean(), np.corrcoef(sim, real)[0, 1]))
df = pd.DataFrame(rows, columns=["n", "flat_win", "hp_km", "relief_gain", "relit_shadow", "corr_with_real"])
df["ratio_to_real"] = df.relit_shadow / real.mean()
print(df.sort_values("ratio_to_real").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
