# 3 · Akida v1 reference: what the hardware allows for our model

> **Answers:** the exact layer and quantization rules of Akida v1, how NPs are counted, how big a model can get, and the pitfalls we hit.
> **Read if:** you design or debug a model. Beginner version: [2_akida_v1_basics.md](2_akida_v1_basics.md).
> **Status:** 2026-10-05; rules from BrainChip's docs (MetaTF 2.19.3) plus our own measurements on the virtual AKD1000. The real board behaved identically ([7_hardware_jetson.md](7_hardware_jetson.md)).

Our task: 256×256 grayscale crop in, 16×16 landability grid out, deployed on **Akida 1.0 / AKD1000**.
This note has two kinds of facts. Some come from BrainChip's documentation (MetaTF 2.19.3).
Others we **measured ourselves** by converting test models and mapping them onto a virtual
AKD1000 with [akida_v1_probe.py](../pipeline/analysis/akida_v1_probe.py). Each section says which kind it is.

Environment used: `~/.venvs/akida` (Python 3.12, akida 2.19.3, cnn2snn 2.19.3, quantizeml 1.2.5,
TF/tf_keras 2.19). There is no physical board, so everything here runs on the virtual device.

---

## 1. The rules that matter for us (TL;DR)

| Rule | Why it matters here |
|---|---|
| Input: **uint8, 1 or 3 channels, height ≤ 256** | Our 256×256×1 crops are exactly at the height limit. No upscaling, and no frame larger than one crop. |
| Activations: **bounded ReLU only, 1/2/4-bit, one scale per tensor** | No sigmoid/tanh/GELU, no unbounded ReLU. Use `ReLU(max_value=6)` everywhere. |
| Weights: **8-bit on the first layer, 2/4-bit on all other layers** | Accuracy has to survive 4-bit quantization, so plan for quantization-aware training (QAT). |
| **No skip connections, no concatenation, no transposed or upsampling convs** | A plain feed-forward chain only. No U-Net, no ResNet. |
| Stride 2 **only with 3×3 kernels** (input layer excepted); padding `same` only after the input layer | 256 → 16 means exactly **four ×2 downsampling steps** (stride 2 or 2×2 max pool). |
| Dense (FullyConnected) layers need a **1×1 spatial input** | A per-cell output must be fully convolutional, or use Flatten → Dense(256) and reshape to 16×16 on the host. |
| Final layer: **no activation** (it outputs raw scores) | A ReLU on the last layer fails conversion ("output_quantizer is mandatory"). |
| The chip has **78 NPs + 1 HRC**; a model should fit in **one sequence** | Our current models use 9–34 NPs at minimum, so there is a lot of headroom (see §5). |

---

## 2. The chip

From the [AKD1000 product brief](https://brainchip.com/wp-content/uploads/2025/08/Akida-AKD1000-SoC-Product-Brief-V2.3-Aug.25.pdf) (v2.3, Aug 2025) and the hackathon slides:

- **Process:** 28 nm digital CMOS, event-based ("spiking"), FCBGA-324 package.
- **Neural fabric:** 20 neural processing cores. The slides say 2,560 4-bit MAC units. Clock up to 300 MHz (the spec table lists 400 MHz max).
- **On-chip CPU:** ARM Cortex-M4 with FPU/DSP for pre- and post-processing. Our per-crop normalization (divide by p99, cast to uint8) and the sigmoid on the output can run here or on the host.
- **Input conversion:** a "pixel-spike converter" for grayscale or RGB data feeds the input layer. In the mapping summary this appears as the **HRC**.
- **Memory and I/O:** LPDDR4 for intermediate data and extra weights; PCIe 2.1 x2, USB 3.0, SPI, I2S, I3C, UART, JTAG; up to 32 chips can be chained.
- **Event-based compute:** only non-zero activations travel between layers, so activation sparsity directly lowers energy use.
- **What `akida.AKD1000()` reports (measured):** 78 NPs. Each NP can act as a **CNP1** (convolutional node). 54 of them can also act as a CNP2, 18 as an FNP3 and 4 as an FNP2 (fully connected nodes). The input layer runs on the separate **HRC**.

---

## 3. Toolchain flow

```
tf_keras float model ──► quantizeml.quantize (QAT) ──► cnn2snn.convert ──► akida.Model (.fbz) ──► .map(AKD1000())
     (uint8 input,           8-bit first layer,          inside                   int ops only        NPs / sequences
      Rescaling(1/255))      4-bit weights/acts,         set_akida_version(v1)
                             per-tensor activations
```

```python
import os; os.environ["TF_USE_LEGACY_KERAS"] = "1"           # MetaTF needs Keras 2 (tf_keras), not Keras 3
from quantizeml.models import quantize, QuantizationParams
from cnn2snn import convert, set_akida_version, AkidaVersion
import akida

QP_V1 = QuantizationParams(input_weight_bits=8, weight_bits=4, activation_bits=4,
                           per_tensor_activations=True)       # per-tensor is mandatory for v1
with set_akida_version(AkidaVersion.v1):                      # the default target is v2!
    qmodel = quantize(float_model, qparams=QP_V1, samples=calib_uint8, num_samples=1024, epochs=1)
    # ... QAT: qmodel is still a Keras model, so qmodel.fit(...) works
    ak = convert(qmodel)
ak.save("model.fbz")
ak.map(akida.AKD1000(), hw_only=True)                         # raises if it doesn't fit in one HW sequence
ak.summary()
```

- **Input scaling:** keep `Rescaling(1/255)` as the first layer of the Keras model and feed uint8. The converter folds it into the input layer. The older `convert(..., input_scaling=...)` path is deprecated. The reference v3 `.fbz` lost 0.10 AUC because its input scaling was wrong ([RESULTS.md §5](../pipeline/mnh26lla/reference_model_v4-20261005T104031Z-1-001/reference_model_v4/RESULTS.md)).
- **Calibration data:** use real crops normalized exactly as at inference. Without samples, quantizeml calibrates on 1,024 random inputs.
- **Software inference:** `model.forward(uint8)` returns int32 and `model.predict(uint8)` returns float. Both work on the CPU simulator **before** `map()`. After `map(virtual_device, hw_only=True)` they raise "An actual hardware device is required". To evaluate a model, reload it from the `.fbz` and don't map it.

---

## 4. Layer limits for v1 (BrainChip's documentation)

Source: [Akida 1.0 capabilities](https://doc.brainchipinc.com/user_guide/hardware/1.0.html). Keras blocks map to Akida layers as follows: Conv/SeparableConv + BN + ReLU (+ MaxPool) become one Akida layer, and BN is folded into the weights.

| Akida layer | Keras source | Input limits | Kernel / stride / padding | Pooling | Bits (in / w / act) |
|---|---|---|---|---|---|
| **InputConvolutional** | first `Conv2D` | W ≥ 5, **H 5–256**, **C = 1 or 3** | 3×3, 5×5, 7×7; stride 1/2/3; same or valid | max 1×2, 2×1, 2×2 (stride = size) | **8 / 8 / 1,2,4** |
| **Convolutional** | `Conv2D` | H, W ≤ 4096, C ≤ 2048 | 1×1, 3×3, 5×5, 7×7; stride 1/2 (**2 only for 3×3**); **same only** | max 2×2 stride 1/2; GAP (H ≤ 32) | 1,2,4 / 2,4* / 1,2,4 |
| **SeparableConvolutional** | `SeparableConv2D` (fused) | H, W ≤ 4096, C ≤ 2048 | 3×3, 5×5, 7×7; stride 1/2 (2 only for 3×3); same only | same as above | 1,2,4 / **2,4** / 1,2,4 |
| **FullyConnected** | `Dense` (after Flatten/GAP) | **H = W = 1**, H×W×C ≤ 57,334 | n/a | n/a | 1,2,4 / 2,4* / 1,2,4 |

\* The hardware supports 1-bit weights, but CNN2SNN only quantizes to 2 bits or more.

- **Input layer filter limits** for 1 / 3 input channels: 3×3 allows 512 / 192 filters, 5×5 allows 192 / 64, and 7×7 allows 96 / 32.
- **Max pooling** must be followed by another Conv or SeparableConv layer, so the last layer can't pool. Its padding must match the conv's padding (measured: `MaxPool2D(2)` with the default valid padding after a `same` conv fails to convert).
- **No dilated or grouped convolutions.** Depthwise separable convolutions must be *fused* (a single `SeparableConv2D`), not DepthwiseConv2D + 1×1 Conv2D. The unfused version is the v2 layout.
- **Edge learning** (on-chip training of the last layer) is v1-only. It needs a FullyConnected layer with binary inputs and weights and is meant for adding classes to a classifier. It's not useful for our dense grid.

**What we confirmed by trying it** ([akida_v1_probe.py](../pipeline/analysis/akida_v1_probe.py), section "Patterns expected to be illegal"):

| Pattern | Result |
|---|---|
| `Add` skip connection | conversion fails: "Layer add must have only one inbound layer" |
| Unbounded `ReLU()` | conversion fails: unsupported in AkidaVersion.v1 |
| `Conv2DTranspose` decoder | conversion fails: "Invalid block found" |
| 5×5 conv with stride 2 (not the first layer) | converts, but mapping fails: "stride 2 is only supported for 3×3 kernels" |
| 384×384 input | converts, but mapping fails: "maximum input second dimension size is 256" |
| `ReLU` on the final layer | conversion fails: "output_quantizer is mandatory" |

Several of these errors only show up at **`map()`** time, not at `convert()`. Always map with `hw_only=True` as part of the pipeline.

---

## 5. NPs, mapping modes, and how big a model can be (measured)

`map()` places each layer on NPs. If the model doesn't fit, or contains a layer the hardware can't run, it is split into several **sequences**. These are chain-loaded onto the chip one after another, or run partly in software. `hw_only=True` turns that into an error instead.

**The "69 of 78 NPs" figure in the reference results reflects the mapping mode, not the model's size.** The default `MapMode.AllNps` spreads a model over as many NPs as it can to maximize throughput. The same reference `.fbz` maps like this:

| Map mode | conv_0 | sep_1 (64×64) | sep_2 (32×32) | sep_3 (16×16) | head | total |
|---|---|---|---|---|---|---|
| `AllNps` (default) | 1 HRC | 24 | 22 | 22 | 1 | **69 + HRC** |
| `Minimal` | 1 HRC | 4 | 2 | 1 | 1 | **8 + HRC** |

In both modes the model is 1 sequence, 1 pass, and a 61 KB program.

To see how much room there is, we mapped test models onto a virtual AKD1000 in `Minimal` mode. They were briefly trained on 256–512 real crops; untrained weights cause a false failure, see §6. NP counts include the HRC.

| Candidate | Params | Receptive field (px) | NPs (min) | NPs (AllNps) | Fits in 1 sequence? |
|---|---|---|---|---|---|
| reference 16-32-64-128, sep conv | 14 k | 63 | 9 | 70 | yes, 61 KB |
| ref + 2 × sep128 at 16×16 | 50 k | 127 | 11 | 79 | yes |
| ×2 width 32-64-128-256 | 50 k | 63 | 16 | 74 | yes, 200 KB |
| ref + 4 × sep256 at 16×16 | 257 k | 191 | 13 | 77 | yes |
| ×2 width + 6 × sep256 at 16×16 | 463 k | 255 | 22 | 78 | yes, 603 KB |
| ×4 width 64-128-256-512 | 186 k | 63 | 34 | 77 | yes, 803 KB |
| ref with standard (non-separable) convs | 99 k | 63 | 9 | 70 | yes |
| ref + Flatten → Dense(256) head | 1–8 M | whole crop | 10–11 | n/a | yes, dense weights probably in LPDDR4 |
| ×8 width 128-256-512-1024 | 715 k | 63 | n/a | n/a | **no:** "Not enough CNP1" at the 512-ch 32×32 layer |
| standard convs 64-128-256 + 4 × 256 | 2.8 M | n/a | 86 | 138 | **no:** 2 sequences (`hw_only` fails) |

What this means:

- **The NP budget is set by feature-map size × channels, not by parameter count.** Early layers at 64×64 and 128×128 resolution dominate. Layers at 16×16 are cheap: four extra 256-channel blocks cost only +4 NPs.
- **Depth at 16×16 is the cheap way to grow the receptive field.** The label is non-local (a cell is unlandable if a hazard is within 250 m ≈ 4.3 px of it), and at low sun shadows reach far, so a wider view helps.
- Wide layers at high resolution are what run out of NPs (512+ channels at 32×32 or larger).
- We don't yet know **which map mode the organizers' scoring uses to count NPs**. Our copy has no `score_submission.py`. If NP count is judged, `Minimal` vs `AllNps` matters a lot.

---

## 6. Gotchas we hit

1. **`act_step should be between 0 and 65535`** when mapping the final (no-activation) layer. This is the output dequantization step overflowing a 16-bit hardware field.
   - It happened with **untrained or barely trained** weights and with heads fed by 256–1024 channels.
   - Two short epochs on real crops fixed it for every model we tested, including a head fed by 512 channels. One-epoch runs with heads fed by 512–1024 channels still failed.
   - Mitigation: map with `hw_only=True` right after every QAT run. If it persists, narrow the layer before the head.
2. **The conversion target defaults to v2.** Build, quantize and convert inside `with set_akida_version(AkidaVersion.v1):`. Otherwise quantizeml applies v2 rules (for example per-axis activations) and conversion produces v2 layers.
3. **Quantization precision.** v1 activations have only 16 levels (4-bit). In the tutorial, a Flatten → Dense regression head collapsed after quantization (PCK 0.94 → 0.33). A per-cell binary output that is ranked by AUC is more forgiving, but always compare float, quantized-Keras and Akida results.
4. **Input precision.** `X.npy` is float16 radiance, and the chip takes uint8. Normalize per crop (divide by p99, clip to [0, 1]) and then multiply by 255 and cast to uint8 on the host or the M4. Low-sun test crops are dark, so per-crop normalization is what keeps them usable after the cast to 8 bits.
5. **No board means no latency or power numbers.** `model.statistics` and power measurement need a real device. Only report mapping, NP count, program size and quantized accuracy (the release README says the same).

---

## 7. What this means for our model

A v1-legal model for this task looks like:

```
uint8 256×256×1 ─ Rescaling(1/255)
 └ Conv 3×3 /2, ReLU6                128×128   (InputConvolutional, 8-bit weights, runs on the HRC)
 └ SepConv 3×3 /2 + BN + ReLU6        64×64    ┐ 4-bit weights and activations;
 └ SepConv 3×3 /2 + BN + ReLU6        32×32    │ expensive in NPs because of resolution
 └ SepConv 3×3 /2 + BN + ReLU6        16×16    ┘
 └ N × SepConv 3×3 + BN + ReLU6       16×16    cheap: add context/receptive field here
 └ SepConv 3×3 (or Conv 1×1), 1 filter, no activation → 16×16×1 raw scores (sigmoid on host)
```

Design options, all within v1 limits:

- **Width and depth.** The reference (14 k params) leaves a lot unused. ×2 width plus 4–6 blocks at 16×16 still fits in about 20 NPs.
- **3-channel input.** The input layer accepts 3 channels. We could feed three host-computed views of the same crop, for example the p99 normalization, a gamma-boosted version for shadow detail, and local contrast. The trade-off: the 3×3 input layer drops to at most 192 filters, which is plenty.
- **Whole-crop context.** A Flatten → Dense(256) head maps on v1, but expect a bigger quantization hit (see §6.3). The fully convolutional head is the safer default.
- **Robustness to lighting and camera heading** comes from training (rotation and lighting augmentation, per-crop normalization), not from the hardware.

---

## 8. For later: what changes in v2

From [Akida 2.0 capabilities](https://doc.brainchipinc.com/user_guide/hardware/2.0.html) and the [Akida user guide](https://doc.brainchipinc.com/user_guide/akida.html); not explored yet:

- Input height up to 384, and 8-bit activations.
- Unbounded ReLU plus look-up-table activations (GeLU, SiLU, LeakyReLU, …).
- `Add` / `Concatenate` (skip connections), `Conv2DTranspose` and `DepthwiseConv2DTranspose` (decoders and upsampling), unfused depthwise layers, and `Dequantizer`.
- Virtual devices: `TwoNodesIPv2`, `FourNodesIPv2`, `SixNodesIPv2`, `TwelveNodesIPv2`.
- Edge learning (FullyConnected) is gone.

---

## Sources

- BrainChip MetaTF docs (v2.19.3): [Akida user guide](https://doc.brainchipinc.com/user_guide/akida.html) · [QuantizeML](https://doc.brainchipinc.com/user_guide/quantizeml.html) · [CNN2SNN](https://doc.brainchipinc.com/user_guide/cnn2snn.html) · [Akida 1.0 capabilities](https://doc.brainchipinc.com/user_guide/hardware/1.0.html) · [Installation](https://doc.brainchipinc.com/installation.html)
- [AKD1000 product brief v2.3](https://brainchip.com/wp-content/uploads/2025/08/Akida-AKD1000-SoC-Product-Brief-V2.3-Aug.25.pdf)
- Local: [reference RESULTS.md](../pipeline/mnh26lla/reference_model_v4-20261005T104031Z-1-001/reference_model_v4/RESULTS.md), [release README](../pipeline/mnh26lla/release_v4-20261005T104215Z-1-001/release_v4/README.md) (both in the data folder, not in git), and the organizers' tutorial notebook `spacecraft_pose_akida.ipynb` (hackathon material, not in git)
- Measurements: [akida_v1_probe.py](../pipeline/analysis/akida_v1_probe.py) (run with `~/.venvs/akida/Scripts/python.exe analysis/akida_v1_probe.py`). The "briefly trained" rows in §5 came from one-off variants of that script that trained each model for 1–2 epochs on real crops before quantizing.
