# 1 · What Akida v2 changes for our model

> **Answers:** which v1 limits v2 removes, which of the new features could help a 256×256 → 16×16 landability map, what has to change in the code, and what we verified in the toolchain.
> **Read if:** you want to understand the v2 variant. v1 background: [docs/2_akida_v1_basics.md](../../docs/2_akida_v1_basics.md).
> **Status:** 2026-10-07. Rules from BrainChip's [Akida 2.0 capabilities](https://doc.brainchipinc.com/user_guide/hardware/2.0.html) (MetaTF 2.19.3), checks run with [analysis/fit_probe.py](../analysis/fit_probe.py) and a feature check (section 4). Model scores: [3_results.md](3_results.md).

## 1. The short version

The task, the data, the augmentation and the scoring stay exactly the same. v2 is a software
target in BrainChip's toolchain (`set_akida_version(AkidaVersion.v2)`), and the **simulator runs
v2 models bit-accurately without any chip**. So we can design and score v2 models now, without
knowing which v2 device will exist. The device only matters for the optional "does it fit" check.

## 2. v1 limits that v2 removes

| v1 limit | v2 | Could it help us? |
|---|---|---|
| ReLU capped at 6 only | plain ReLU, plus **GELU, SiLU, LeakyReLU, PReLU** through a look-up table | maybe a little: smoother activations sometimes train better (experiments 3–4) |
| 4-bit activations (16 levels), one scale per layer | **8-bit** (256 levels), one scale **per channel** | small: on v1 QAT already recovers most of the 4-bit loss (experiment 2) |
| no skip connections | **`Add`** and **`Concatenate`** | **most promising**: deep context stacks that still train well (experiments 5–6) |
| no upsampling | `Conv2DTranspose`, `DepthwiseConv2DTranspose` | not as a decoder (our 16×16 output is coarser than the input), but as a way back up from a coarse context path (section 6) |
| 3×3 kernels in practice | 5×5 and 7×7 depthwise, 7×7 input layer with up to 512 filters | maybe: one large-kernel block sees much more ground (section 6) |
| input height ≤ 256 | ≤ 384 | no: our crops are 256×256 |
| fused separable conv only | depthwise and pointwise as **separate** layers | a forced change, not an option (section 4) |
| on-chip learning of the last layer | removed | not used by us |

### What the new features are, in plain terms

- **Activation function**: the small non-linear "bend" after each layer. Without it, a network
  of any depth collapses to one linear operation. v1 only has *ReLU6* (clip below 0 and above 6).
  GELU and SiLU are smooth versions that let slightly negative values through. On v2 the chip
  applies them with a **look-up table**: it stores the function's value for every possible
  8-bit input, so any shape costs the same. They can't be combined with max pooling (we don't use pooling).
- **8-bit vs 4-bit**: how finely each value is rounded. 4 bits means 16 steps, 8 bits means 256.
  Finer steps lose less information, but each value costs twice the memory, so a layer needs
  more NPs.
- **Skip connection (`Add`)**: a block's input is added to its output, `x + f(x)`. The block only
  has to learn a *correction* to what it already sees. This is why very deep networks (ResNet)
  train at all: without the shortcut, the learning signal fades as it passes back through
  many layers. For us, depth at 16×16 means **context**: each extra 3×3 block widens the
  ground one output cell can see by 32 px (≈ 1.9 km). The label depends on hazards up to
  250 m away, and low-sun shadows reach far, so wider context helps. That pattern already
  showed up on v1.
- **`Concatenate`**: stacks two feature maps side by side. We use it to bring finer 32×32
  features (small slopes, crater rims) directly to the 16×16 stage, next to the coarse ones.

## 3. What changes in the code

| | v1 ([pipeline/landing/model.py](../../pipeline/landing/model.py)) | v2 ([landing_v2/model.py](../landing_v2/model.py)) |
|---|---|---|
| separable block | one `SeparableConv2D` + BN + ReLU6 | `DepthwiseConv2D` 3×3 + BN + act, then `Conv2D` 1×1 + BN + act |
| activation | ReLU6 | configurable: `relu6`, `relu`, `gelu`, `silu`, `leaky` |
| quantization | 8-bit first layer, 4-bit rest, per-tensor | 8-bit first layer, 4 or 8 bit rest, **per-channel** activation scales |
| convert / map target | `AkidaVersion.v1`, AKD1000 | `AkidaVersion.v2`, virtual IPv2 devices (fit report only) |
| new, optional | – | residual blocks at 16×16 (`--res-blocks`), 32×32 shortcut (`--skip32`) |
| output | last layer has no activation | the same; v2 appends a `Dequantizer` that turns integers back into scores |

Shared and unchanged (imported from `pipeline/landing/`): data cache, rotation and
relighting augmentation, loss, metrics, the robustness evaluation (`stress.py`), the simulator call.

## 4. What we verified in the toolchain (MetaTF 2.19.3)

Small untrained models, calibrated on 32 real val crops, converted for v2 and run in the
simulator. "Exact" means the simulator output equals the quantized Keras model output to the last bit.

| Feature | Converts for v2? | Simulator = quantized Keras? |
|---|---|---|
| ReLU6, ReLU, LeakyReLU, GELU, SiLU (8-bit); ReLU6, GELU (4-bit) | yes | exact |
| `Add` (residual block), also with GELU | yes | exact |
| `Concatenate` | yes | exact |
| depthwise without an activation before the 1×1 | yes | exact |
| **fused `SeparableConv2D`** | **no**: "Invalid block found during conversion" | – |

So the v1 network can't be taken over as is: every separable conv has to be split.

## 5. Hardware fit (informational)

The toolchain has four virtual v2 devices. All of them are **smaller than the AKD1000** (78 NPs):

| virtual device | NPs |
|---|---|
| `TwoNodesIPv2` | 8 |
| `FourNodesIPv2` | 16 |
| `SixNodesIPv2` | 24 |
| `TwelveNodesIPv2` | 48 |

`akida.AKD1500()` is reported as **IP v1** (32 NPs) in this toolchain version, even though some
press coverage calls it an Akida 2 chip. A model bigger than the device still runs, in several
**passes**: the NPs are reprogrammed between passes, which costs time, not accuracy.

Mapped in `Minimal` mode with `hw_only=True` (untrained weights, [analysis/fit_probe.py](../analysis/fit_probe.py)).
"NPs" = NPs used in the busiest pass, including the input unit, so a figure can be 1 above the device size.

| candidate | params | 4 nodes (16 NPs) | 12 nodes (48 NPs) |
|---|---|---|---|
| v1 network on AKD1000 (reference) | 188k | – | 18 of 78, 1 pass |
| v2 port, 4-bit | 190k | 17, 1 pass | 17, 1 pass |
| v2 port, 8-bit | 190k | 17, 2 passes | 28, 1 pass |
| + 6 residual blocks, 8-bit | 470k | 17, 5 passes | 49, 2 passes |
| + 32×32 shortcut (`Concatenate`), 8-bit | 373k | 17, 3 passes | 45, 1 pass (fails on 6 nodes: "partial reconfiguration with layers on the second branch is not supported") |
| + coarse context branch with `Conv2DTranspose` | 2.4M | fails | 40, 3 passes |

- 8-bit costs about 1.6× the NPs of 4-bit (17 → 28).
- Branching models (`Concatenate`) can fail to map when they need several passes. This is the one
  v2 feature where the device size matters for whether the model maps at all, not only for speed.
- Each run's actual fit report (trained weights) is in `runs/<run>/results.json` → `hardware`.

## 6. The whole v2 design space (checked against the full MetaTF docs)

After round 1 we went through the complete [MetaTF documentation](https://doc.brainchipinc.com/index.html):
hardware capabilities, Akida runtime, QuantizeML (including the advanced tutorial), CNN2SNN,
the model zoo and its layer blocks, and the segmentation, upgrade and PyTorch examples.
The Akida 2.0 hardware has exactly these layers: `InputConv2D`, `Conv2D`, `DepthwiseConv2D`,
`Conv2DTranspose`, `DepthwiseConv2DTranspose`, `Dense1D`, `Add`, `Concatenate`,
`BufferTempConv`/`DepthwiseBufferTempConv` (temporal), `Dequantizer`. Everything a v2 model can do
is built from these.

| option | what the docs allow | status for us |
|---|---|---|
| 8-bit weights/activations, per-channel scales | 4 or 8 bit | tested (round 1): clear win |
| LUT activations | GELU, SiLU, HardSiLU, LeakyReLU, PReLU | GELU/SiLU tested (round 1): small win. The others are similar shapes |
| residual `Add` | yes | tested (round 1): small on top of depth |
| `Concatenate` shortcut | yes | tested (round 1): no gain |
| **large depthwise kernels** | 5×5 and 7×7 (stride 1) | **round 2**: ConvNeXt-like inverted residual blocks (`v2_invres`) |
| **cheap upsampling** | `DepthwiseConv2DTranspose` 3×3/4×4, stride 2, 8-bit (what BrainChip's AkidaUNet uses) | **round 2**: coarse-context branch 16 → 4 → 16 (`v2_context`). Round 1 only tried an expensive full `Conv2DTranspose` version |
| **larger input layer** | `InputConv2D` 3×3–7×7, up to 512 filters, stride up to 6 | **round 2**: 7×7, 64 filters (`v2_stem7`) |
| models bigger than the device | several passes instead of v1's single-sequence limit | used throughout (all large runs need 2+ passes on small devices) |
| per-layer bit widths (`q_config`) | mixed precision per layer | not needed: saves NPs, not accuracy (8 bit is already lossless) |
| calibration batch ≥ 100, 2 epochs (doc recommendation) | – | we use 32 / 1. Irrelevant at 8 bit (ptq ≈ float), kept for comparability |
| knowledge distillation (`akida_models.distiller`) | teacher → student training | not tried. Would need a stronger, unconstrained teacher; applies to v1 too |
| 3-channel input | 1 or 3 channels | not tried; also possible on v1 (e.g. extra gamma channel for shadow detail) |
| full `Conv2D` 3×3 at 16×16 | yes | possible (converts and maps), not tried: dw+pw is the zoo's standard |
| global average pooling + `Dense1D` | GAP only for H ≤ 64, H×W ≤ 144 | dead end: a global vector can't be spread back onto the 16×16 grid |
| max pooling instead of stride 2 | 2×2 | dead end with LUT activations (incompatible) |
| attention / LayerNorm / resize | no hardware layer | not possible |
| temporal layers (`BufferTempConv`, TENNs) | frame sequences | not applicable: one image per decision |
| 384-pixel input | height ≤ 384 | not applicable: crops are 256×256 |

**Practical cost of `DepthwiseConv2DTranspose`:** QuantizeML implements it as one transposed
convolution per channel (`tf.vectorized_map`). Training the context branch is therefore ~4× slower
per epoch on our GPU (≈ 250 s vs ≈ 60 s), and the GPU sits mostly idle. Inference on the chip is unaffected.

All round-2 blocks were checked first. They convert, the simulator equals the quantized
Keras model to the bit, and they map onto `TwelveNodesIPv2` (the context branch: 1 pass). The
7×7 64-filter input layer no longer maps onto the 4-node device.

**Kept fixed in every run:** the augmentation (rotation + physics relighting, sun 2–40° in both
directions), so a v1/v2 difference can be attributed to the architecture.
