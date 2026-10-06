# Relighting (optional)

Makes crops look as if the sun were lower, to narrow the gap between training (sun 10–30°) and
test (sun 4–10°). Optional: it adds relit copies to any train-ready dataset, e.g. one of the
rotation datasets. Rotation fixes the light's **direction**; this targets its **height**.

## Idea

For gentle slopes, brightness relative to flat ground ≈ 1 + cot(sun elevation) × slope (linear
photoclinometry; McEwen, *Icarus* 92, 1991). A lower sun only stretches the bright/dark deviations
from the flat-ground level, by k = cot(e_new) / cot(e). So we:

1. take a normalised crop and its real sun elevation `e` (from `index.csv`),
2. pick a target `e_new` (default 4–10°), with k capped at 4,
3. stretch every pixel's distance from the crop's median by k, clip at 0, renormalise.

Labels are copied unchanged: the terrain is the same.

## Does it look like a real low sun?

High-sun crops (≥ 27°) relit to 10.5° vs real crops rendered at 10–11° (280 crops each; different
terrain from the same map tiles):

| | high sun | relit | real low sun |
|---|---|---|---|
| black pixels | 0.8% | **9.0%** | **9.6%** |
| contrast (std) | 0.129 | **0.172** | **0.171** |
| median brightness | 0.451 | **0.238** | **0.281** |
| shadow in streaks ≥ 10 px | 18.4% | **38.4%** | **48.9%** |

Shadow amount and contrast match well; mid-tones come out too dark; long shadows fall short.

## Limitations

- **No cast shadows.** Each pixel is changed on its own, so a ridge can't throw a new shadow
  across the ground behind it, the most visible low-sun feature. Existing shadows only deepen.
- **Mid-tones too dark.** The median is a rough guess for the flat-ground level.
- **Only checked down to 10.5°** (k ≈ 3). Test goes to 4°; that's why k is capped at 4 by default.
- **Assumes a matte (Lambertian) surface.** The Moon's surface isn't one, so k is approximate.
- **Dark rock looks like slope.** Brightness differences from the rock itself get stretched too.
- **Noise is amplified** by k, and noise augmentation hurt in the dataset README's tests.
- **Untested in training.** Val has the same sun range as training, so it can't show a benefit.

## How to run

Setup (environment, `LANDING_DATA`, `LANDING_CACHE`): see [../README.md](../README.md). Run from
the `MNH26LLA` folder. `--source` is any train-ready dataset, e.g. one built by `rotation/`;
`<cache>` is the folder containing `LANDING_CACHE` (`/work/.cache/landing` in Docker).

```bash
python -m preprocess.relight.build --source <cache>/rotation/combined/base_soft75
# options: --fraction 0.25 (share of crops to add a relit copy of)  --sun 4 10  --max-k 4  --seed 0
```

Output: `<cache>/relight/<source name>_relit/`, train-ready:

```bash
cd reference_pipeline
LANDING_CACHE=<cache>/relight/base_soft75_relit python train.py --run-name relit --augment none
```

At the default fraction, a combined rotation set grows to 44,790 crops; `train.py` should peak at
roughly 9–10 GB (estimated from the 7.5 GB measured for 35,832 crops), so give Docker at least
12 GB.

| file | what |
|---|---|
| `build.py` | **run**: source dataset + relit copies → new train-ready dataset |
| `relight.py` | library: the relighting function and the target/k choice |
