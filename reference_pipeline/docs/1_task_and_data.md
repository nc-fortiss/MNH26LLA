# 1 · The task and the data

> **Answers:** what the model has to do, what the data looks like, and which variables it must generalize over.
> **Read if:** you're new to the project. Start here.
> **Status:** 2026-10-07. Facts from the dataset release (`release_v4/README.md`, in the data folder, not in git) and our own measurements.

## The task

A lander descending over the Moon looks straight down. For each image we must say **where it is
safe to land**.

| | |
|---|---|
| **input** | one 256×256-pixel grayscale crop of a synthetic lunar image (~15 km across, ~58 m per pixel) |
| **output** | a 16×16 grid: one score per cell (16×16 pixels ≈ 0.9 km of ground), higher = more likely landable |
| **score** | AUC over all cells (the only criterion for the ranking) |
| **hardware** | the model must run on BrainChip's **Akida v1 (AKD1000)**: see [2_akida_v1_basics.md](2_akida_v1_basics.md) |

![one sample](figures/01_anatomy.png)

*Figure 1. One frame (512×512) is cut into 4 crops. For each crop: the raw image, the normalized
image, the label grid, and the two quantities the label is computed from.*

## What "landable" means

The label is computed from the terrain's elevation model (SLDEM2015), **not** from the image:

```
hazard     = slope > 7°                         (measured over 116 m)
clearance  = distance to the nearest hazard × 2
landable   = median clearance over the cell ≥ 500 m
```

So a cell is landable only if no hazard lies within **250 m** of most of it. A flat crater floor
can be unlandable just because the rim is close. The model therefore has to look *beyond* each cell.

Because the label comes from the terrain, it is the same no matter how the scene is lit. That is
what makes lighting augmentation possible: we can change the image and keep the label.

## The data

| split | frames | crops | sun elevation | camera roll | used for |
|---|---|---|---|---|---|
| train | 1,493 | 5,972 | 10–30° | always 0° | training |
| val | 386 | 1,544 | 10–30° | always 0° | model selection (via the robustness sets, [6a_validation.md](6a_validation.md)) |
| test (hidden) | 840 | 3,360 | – | – | final scoring by the organizers |

- The three splits share **no ground** at all (verified by the organizers).
- The images are simulated: real lunar topography (SLDEM2015) rendered with a path tracer.
- In train/val the sun always comes from almost exactly east or west, so shadows always run along
  the image rows, and the camera heading is always the same.
- 40 % of the training cells are landable.

![examples](figures/02_gallery.png)

*Figure 2. Training crops with their labels (blue = landable), from almost nothing landable to almost everything.*

## What the model has to generalize over

The training data covers only a narrow slice of the conditions a lander can meet. Two variables
dominate how an optical image of the same terrain looks, and both vary freely in operation:

1. **Lighting.** Sun elevation and azimuth depend on the landing site's latitude and the local time.
   Low sun is operationally typical: landings are planned so that shadows reveal the relief (Apollo:
   ~5–14°), and polar sites never see high sun at all. Lower sun means longer shadows (at 4°, a
   100 m rim casts a 1.4 km shadow) and much more contrast; higher sun means fewer shadows and less
   contrast. Training covers only 10–30°, lit from east or west.
   → lighting augmentations over a broad range, [4_augmentation.md](4_augmentation.md) and [5_relighting.md](5_relighting.md)
2. **Camera heading.** A downward-looking camera has no preferred orientation; the lander's heading
   is arbitrary. Training images all have the same heading.
   → rotation augmentation, [4_augmentation.md](4_augmentation.md)

Generalizing over these two is standard practice for vision-based navigation and landing, and
it's what our augmentation and model selection are built around.

![lighting](figures/03_lighting.png)

*Figure 3. The same ground under two different suns: the image changes completely, the label doesn't.*

**Data provenance.** The dataset documentation we received also described the hidden test split
(its conditions and the organizers' reference results on it). 
Our design does not depend on it: augmentation ranges and model selection follow the general
physical and operational arguments above, and models are selected by robustness across a broad
lighting sweep, not by any particular condition ([6_results.md](6_results.md)).

## Input preprocessing (identical in training and on the chip)

Each crop is divided by its own 99th-percentile brightness, clipped to [0, 1] and stored as 8-bit
integers (0–255), the format the chip's input layer takes. Code: `landing/preprocess.py`.
Without this, brightness would follow the sun elevation (figure 4c), which the model shouldn't rely on.

![statistics](figures/04_stats.png)

*Figure 4. The training split at a glance: where the frames are, sun elevations, brightness vs. sun, landable share per crop, and how slope and clearance relate to the label.*

Figures 1–4: `analysis/explore_train.py`.
