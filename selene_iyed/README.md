# selene_iyed: a small, fast landing-site detector on the Akida chip

**In one sentence:** a 22k-parameter neural network looks at one lunar descent image and marks
which parts of the ground are safe to land on, and it runs on the real BrainChip Akida AKD1000.

## What it does

```
256×256 camera image  ──►  network on the Akida chip  ──►  16×16 grid: safe / not safe
```

## Results (v1, measured on the real chip)

| | ours v1 | team's big model (`big_relight_gen`) |
|---|---|---|
| Accuracy (AUC, hard images: low sun + rotated) | **0.931** | 0.929 |
| Accuracy (AUC, plain validation) | 0.938 | **0.940** |
| Speed | **145 images/s** (6.9 ms each) | 103 images/s |
| Energy per image | **7 mJ** | 12.5 mJ |
| Size | **22k parameters** | 188k |
| Chip gives the same answers as the simulation | yes | yes |

Same accuracy, **~45 % less energy, 1.4× faster, 8× smaller.**

![comparison](figures/slide_model_matrix.png)

## How we got there, in 5 ideas

1. **Train on what the chip sees:** images are turned into whole numbers 0–255 (uint8) the same
   way for training, calibration and the chip, so nothing changes at deployment.
2. **The Moon has no "up":** every training image is randomly rotated and mirrored (hint #1).
3. **Darker is harder:** brightness is normalised per image and dark tones are lifted (gamma), so
   shadows keep their detail; training images are also darkened at random.
4. **Judge on hard cases:** models are chosen on low-sun, rotated images, which rank models like
   the hidden test does (plain validation ranks them backwards).
5. **Round, then practise:** the model is rounded to 4-bit numbers (PTQ) and trained a bit more
   with rounding on (QAT), so the chip loses almost no accuracy.

## What's next: v2 (code ready, not trained yet)

v2 combines the best of the team: Ahmed's cheaper network and rotation inside the full image,
k-hesselmann's physics relighting (sun 2–40°, hint #2), and our pipeline. A 4-epoch test is
already more robust at a 2° sun than v1 (0.886 vs 0.857). Train it with
`bash cluster/queue_v2.sh` on the GPU server.

## More

- Full technical documentation: [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md)
- Presentation material (future work, comparisons): [docs/PRESENTATION_NOTES.md](docs/PRESENTATION_NOTES.md)
