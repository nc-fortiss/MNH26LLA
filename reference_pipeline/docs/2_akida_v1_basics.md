# 2 · Akida v1 basics, explained from scratch

> **Answers:** what a neural network's building blocks do, and why the Akida chip restricts them (4-bit numbers, capped ReLU, no skip connections, …).
> **Read if:** you're new to neural networks or neuromorphic hardware. The compact version is [3_akida_v1_reference.md](3_akida_v1_reference.md).
> **Status:** 2026-10-05; stable background knowledge.

This is the beginner version of [3_akida_v1_reference.md](3_akida_v1_reference.md). It covers the
same rules but starts from zero:

- what each building block of a neural network does,
- which limits the Akida v1 chip adds that a normal computer or GPU doesn't have,
- **why** those limits exist.

A note on the "why": BrainChip documents *what* is allowed but rarely says *why*. Where this file
explains a reason, it says whether the reason comes from the docs, from something we measured, or
is our best interpretation of how the chip is built.

---

## Part 1: The big picture

### What our model has to do

We get a grayscale photo of the Moon, 256 × 256 pixels (about 15 km across). We must output a
16 × 16 grid: one yes/no answer per cell ("is this ~0.9 km patch safe to land on?"). Each output
cell covers 16 × 16 input pixels.

```
  input image 256×256           output grid 16×16
 ┌──────────────────┐          ┌────────────────┐
 │  ░░▒▒▓▓ crater   │  model   │ 0 0 1 1 1 0 …  │   1 = landable
 │  ░░  ▒▒  ░░      │ ───────► │ 0 1 1 1 0 0 …  │   0 = not landable
 │  …               │          │ …              │
 └──────────────────┘          └────────────────┘
```

### Where it has to run

Normally you train and run a neural network on a GPU, a graphics card that does billions of
multiplications per second with high-precision decimal numbers. Our model must instead run on
**Akida AKD1000**, a small, low-power chip built for devices like a spacecraft where every watt
counts.

The chip gets its efficiency from three design choices. Each one creates rules we have to follow.

| Design choice | What it buys | What it costs us |
|---|---|---|
| **Integers only, very few bits** (mostly 4-bit) | Smaller memory, much simpler and cheaper multiplier circuits | Numbers become coarse, so we have to "quantize" the model (Part 3) |
| **Event-based:** only non-zero values are processed | Zeros cost no energy, and typical networks produce lots of zeros | Some layer types don't fit this style of computing (Part 4) |
| **Weights stored inside the chip,** spread over 78 small processing units | No slow, power-hungry trips to external memory | The model must physically fit on the chip (Part 5) |

A GPU is like a huge general-purpose kitchen that can cook anything. Akida is like a very
efficient production line: fast and cheap per item, but it only handles the items it was built
for.

---

## Part 2: Neural network building blocks

You need these terms for everything that follows.

### Numbers, pixels and feature maps

- An image is a grid of numbers. Our raw data is **float16 radiance**: decimal numbers measuring
  brightness. Akida wants **uint8**, which means whole numbers from 0 to 255 (8 bits). So we
  rescale every image into 0–255.
- Each layer of a network turns its input grid into a new grid of numbers called a **feature map**.
  A feature map has a height, a width and a number of **channels**.
  - Our input has 1 channel (grayscale). A color photo has 3 (red, green, blue).
  - Inside the network a layer might output 64 channels: 64 different "detectors", e.g. one that
    lights up at bright edges, one for shadows, one for crater rims.
- A shape like `[64, 64, 32]` means 64 × 64 positions with 32 channels at each position.

### Convolution (Conv)

This is the workhorse of image networks. A small window called the **kernel**, for example 3 × 3
pixels, slides over the image. At each position it multiplies the 9 pixel values by 9 learned
numbers (the **weights**) and adds them up. That gives one output value.

```
input patch      kernel (learned)     output
┌──┬──┬──┐       ┌──┬──┬──┐
│ 2│ 5│ 1│       │-1│ 0│ 1│
├──┼──┼──┤   ×   ├──┼──┼──┤   →  sum of the 9 products = one number
│ 3│ 9│ 2│       │-1│ 0│ 1│      (this kernel responds to left→right
├──┼──┼──┤       ├──┼──┼──┤       brightness changes, i.e. edges)
│ 1│ 4│ 7│       │-1│ 0│ 1│
└──┴──┴──┘       └──┴──┴──┘
```

- A layer has many such kernels, called **filters**. Each filter produces one output channel.
- **Stride** is how far the window jumps each step. Stride 1 visits every position, so the output
  is as big as the input. **Stride 2** skips every other position, so the output is **half as
  tall and half as wide**. This is called *downsampling*.
- **Padding** decides what happens at the image border.
  - `same` adds a border of zeros so the output keeps the same size (at stride 1).
  - `valid` adds no border, so the output shrinks slightly.
- **Kernel size** (1×1, 3×3, 5×5, 7×7) is how big the window is. 3 × 3 is by far the most common.

### Separable convolution (SepConv)

A cheaper version of convolution that does the job in two steps:

1. **Depthwise:** one 3 × 3 filter per input channel, each looking only at its own channel
   (spatial patterns).
2. **Pointwise:** a 1 × 1 convolution that mixes the channels together.

Example: going from 64 to 128 channels with a 3 × 3 kernel takes
`3·3·64·128 = 73,728` weights as a normal convolution. The separable version takes
`3·3·64 + 64·128 = 8,768` weights, about **8× fewer**, and usually works nearly as well. That's
why small, efficient networks such as MobileNet and our reference model use it.

On Akida v1 both steps must happen inside **one** layer (`SeparableConv2D` in Keras, called
"fused"). Writing them as two separate Keras layers is the v2 style and does not convert for v1.

### Activation function (ReLU)

After each convolution, every number goes through a simple non-linear function. The standard
choice is **ReLU**: `output = max(0, x)`, which turns negatives into 0 and leaves positives
unchanged. Without this step, stacking layers would be pointless, because the whole network would
collapse into one big linear calculation.

A **bounded ReLU** also caps the top: `ReLU6 = min(max(0, x), 6)`.

```
  ReLU                    ReLU6 (bounded)
   │      /                │     ┌──────── 6
   │    /                  │    /
   │  /                    │  /
───┼/──────            ───┼/──────
```

Other activations (sigmoid, tanh, GELU, …) are smooth curves. Akida v1 supports none of them.

### Batch normalization (BN)

A training aid that rescales each channel to a sensible range. It has no special hardware on
Akida: when the model is converted, BN's scale and shift are **folded** (merged) into the
convolution's weights and bias. That's why the blocks look like `Conv → BN → ReLU` in Keras but
become a single Akida layer.

### Pooling

Pooling shrinks a feature map without learned weights.

- **Max pooling 2 × 2** keeps the largest value in each 2 × 2 block, halving height and width.
  It's an alternative to stride 2.
- **Global average pooling (GAP)** averages each channel over the whole image, leaving a single
  number per channel. It's used in classifiers ("is there a cat anywhere?"), not in our grid task.

### Dense, also called fully connected (FC)

Every input number is connected to every output number by its own weight. It's useful at the end
of a classifier. For an image input you first **flatten** the grid into one long list. It is very
expensive: a flattened 16 × 16 × 128 feature map is 32,768 numbers, and connecting it to 256
outputs takes 8.4 million weights.

### Logits and sigmoid

The last layer outputs raw scores called **logits**. A higher score means "more likely landable".
The **sigmoid** function squashes a score into a probability between 0 and 1. For ranking-based
metrics like AUC you don't even need the sigmoid: the order of the scores is what counts.

### Receptive field

The **receptive field** is how much of the input image one output value can "see". Each 3 × 3 layer
widens the view a bit, and each downsampling step makes later layers widen it faster.

This matters a lot here. A cell counts as unlandable if a hazard lies **within 250 m** of it, even
outside the cell (250 m ≈ 4.3 pixels). So the model must look beyond each cell's own 16 × 16
pixels. Low-sun test images also cast long shadows that extend far from the crater causing them.
The reference model sees 63 px (about 3.7 km) per output cell.

### Parameters

**Parameters** are all the learned numbers (weights and biases). The reference model has 14,144,
which is tiny: image classifiers on phones have millions.

---

## Part 3: Quantization, or why everything becomes 4-bit integers

### What it is

During training, every weight and activation is a 32-bit decimal number such as `0.73915…`.
**Quantization** replaces each of them with a small whole number plus a shared **scale** factor:

```
real value ≈ integer × scale
```

With **4 bits** you only have 16 possible integers. Example with activations bounded to the range
0…6:

```
16 levels (0..15), scale = 6 / 15 = 0.4
real value 2.31  →  integer 6  (6 × 0.4 = 2.4, closest level)
real value 0.15  →  integer 0  (→ becomes a zero = no event = free on Akida!)
real value 9.80  →  integer 15 (clipped at the top, 6.0)
```

Weights are similar but can be negative. With 4 bits you get roughly −7 … +7.

### Why the chip does it

A 4-bit multiplier is a tiny circuit compared with a 32-bit floating-point one, and 4-bit weights
take **8× less memory** than 32-bit ones. That's how a whole network fits inside the chip and runs
on about a watt. A GPU has gigabytes of memory and big floating-point units, so it doesn't need
this.

### The v1 rules about bits (from the docs)

| What | Allowed on v1 | On a GPU |
|---|---|---|
| First layer weights | 8-bit | 32-bit or 16-bit floats |
| All other weights | 4-bit or 2-bit | same |
| Activations (layer outputs) | 4, 2 or 1-bit, so at most 16 levels | same |
| Input pixels | 8-bit (0–255) | anything |

The first layer gets 8 bits because it sees the raw image. Errors there spread through everything
that follows, so BrainChip keeps that layer more precise.

### "Per-tensor activations" (mandatory on v1)

Every scale factor must be shared by a whole layer output (per **tensor**). It can't be chosen
separately for each channel (per **axis**). Per-channel scales are more accurate, because a channel
that only produces small values could otherwise get finer steps, but v1 doesn't support them.
QuantizeML's documentation simply states this is mandatory for v1, without giving a reason.

### Calibration and quantization-aware training (QAT)

- **Calibration:** to choose each layer's scale, you push a batch of real images through the model
  and measure the typical value ranges. Use real crops, normalized exactly as at inference.
  Otherwise the tool calibrates on random noise and picks bad ranges.
- **QAT:** after quantizing, accuracy usually drops a bit. You then train a few more epochs *with
  the rounding switched on*, so the model learns weights that still work after rounding.
  QuantizeML keeps the quantized model as a normal Keras model, so `model.fit(...)` just works.

### Why the bounded ReLU (ReLU6) is required

This connects the two ideas above. With only 16 output levels, the chip must know **in advance**
which range those 16 levels cover, because the step size (`scale`) is fixed when the model is
converted. A plain ReLU has no upper limit: one day an output might be 3, the next day 300. Any
fixed set of 16 steps would either be far too coarse or clip everything.

Capping the output (e.g. at 6) gives a known range that can be divided cleanly into 16 steps. On
the chip, the cap and the steps are built into how a neuron decides what to send: it compares its
running sum against a **threshold** and then counts how many **steps** above the threshold it is.

On a GPU none of this matters: a 32-bit float can hold 3 or 300 with no trouble.

Akida v2 allows up to 8-bit activations (256 levels) and also supports plain unbounded ReLU.

---

## Part 4: "Event-based": what's different about how Akida computes

### Regular processors compute everything

A GPU computes every multiplication in every layer, including all the ones where an input is 0.
`0 × weight` is wasted work, but on a GPU skipping it is not worth the bookkeeping.

### Akida only processes non-zero values

On Akida, each non-zero activation is sent as an **event** (BrainChip also calls it a "spike") to
the next layer: "position (12, 40), channel 7, value 9". Zeros are never sent. After ReLU and 4-bit
rounding, a large share of activations are exactly 0, so a large share of the work and energy
simply disappears. This is the "neuromorphic" part: biological neurons also only send signals when
they have something to say.

> Akida's "spikes" aren't the on/off pulses of biological neurons. They carry a small integer
> (1–15 for 4-bit). The event-based part is that only non-zero values travel.

### What this means for layer types

The chip is a **pipeline**. Layer 1's processing units send events straight to layer 2's units,
which send to layer 3's, and so on. Each unit has hard-wired logic for a few specific operations.
That explains (our interpretation; the docs only list the rules) why some common layer types are
missing on v1:

| Missing on v1 | What it does on a GPU | Why it's awkward on Akida v1 |
|---|---|---|
| **Skip connections** (`Add`, `Concatenate`, as in ResNet and U-Net) | Adds an early layer's output to a later layer's output | Events flow strictly from one layer to the next. Merging two event streams with different scales, arriving at different times, needs extra buffering and alignment hardware that v1 doesn't have. v2 added it. |
| **Transposed / upsampling convolutions** (decoders) | Makes feature maps *bigger* again | No circuit for it in v1. v2 added it. |
| **Smooth activations** (sigmoid, GELU, …) | Any math function | v1 neurons only do threshold-and-steps (bounded ReLU). v2 added a look-up table for other shapes. |
| **Dilated / grouped convolutions** | Kernel with gaps / channels split into groups | Not built in. Rarely needed. |
| **Unfused separable convs** | Depthwise and pointwise as separate layers | v1 does both steps inside one layer type. |

---

## Part 5: Fitting on the chip (NPs, mapping, sequences)

### NPs: the chip's processing units

The AKD1000 contains **78 NPs** (Neural Processors) plus one special input unit called the
**HRC**. Each NP is a small processor with its **own memory**, which holds the weights for its piece
of the work. A layer is split across one or more NPs: each NP handles some of the filters and/or
some of the image positions.

There are a few NP flavors:
- **CNP:** handles convolution layers. All 78 can do this.
- **FNP:** handles fully connected layers. 22 of the 78 can do this.
- **HRC:** a separate unit that runs only the **first layer**. It takes the normal 0–255 pixel grid
  (not events), applies the first convolution, and turns the result into events.

### Why "it must fit" is a real limit here and not on a GPU

On a GPU, weights live in big external memory and are fetched as needed. A bigger model is just
slower. On Akida, weights live **inside the NPs**. That is the whole point: it avoids fetching
from external memory, which costs most of the energy in ordinary chips. A layer that needs more NP
memory than exists **does not fit**.

### Sequences

**Mapping** (`model.map(device)`) is the step that assigns every layer to NPs.

- If everything fits, you get **1 sequence**: the whole model is loaded once and every image
  streams through it. That's the ideal case.
- If it doesn't fit, the tool splits the model into **several sequences**. For every image the chip
  loads part 1, runs it, then reloads with part 2, and so on. That works but is slow and
  power-hungry, which defeats the purpose.
- `hw_only=True` turns "doesn't fit" into an error instead of silently splitting. Use it.

### What uses up NPs (our measurements)

You might expect "more parameters means more NPs". That turned out to be **wrong**. The cost is
driven by **how big the feature map is** (height × width) times the number of channels:

| Layer of the reference model | Feature map | NPs needed (Minimal mode) |
|---|---|---|
| sep_1 | 64 × 64 × 32 | 4 |
| sep_2 | 32 × 32 × 64 | 2 |
| sep_3 | 16 × 16 × 128 | 1 |

Our interpretation: each NP also has to keep track of the running sums for every position it is
responsible for. Big maps have many positions, so they need more NPs even with few weights. Layers
at the small 16 × 16 stage are therefore cheap. We added four 256-channel layers there for only
+4 NPs, and that's the cheapest way to widen the receptive field.

### Map modes, and what "69 of 78 NPs" really means

- `AllNps` (the default) uses as many NPs as it can, splitting each layer into more parallel
  pieces so it runs faster.
- `Minimal` packs the model into as few NPs as possible.

The reference model uses **69** NPs in the default mode but only **8** in Minimal mode. So "69/78"
does not mean the model nearly fills the chip. It means the mapper spread it out for speed. We
still need to ask the organizers which mode they count.

---

## Part 6: Each v1 rule, explained

The rules from the main note, one by one: what each one says, how a GPU compares, and why the rule
exists.

### Input: uint8, 1 or 3 channels, at most 256 pixels tall
- **What it means:** our 256 × 256 × 1 crops fit exactly. No bigger images, no 4th channel.
- **On a GPU:** any size, any number of channels.
- **Why:** the HRC input unit has fixed-size buffers built for normal camera data (grayscale or RGB,
  8 bits per pixel). The exact reason for 256 isn't documented. v2 raised it to 384.
- **Opportunity:** 3 channels are allowed. We could feed three different versions of the same
  crop, e.g. normal, brightened and contrast-enhanced, computed before the chip.

### Activations: bounded ReLU only, at most 4 bits, one scale per layer
- **On a GPU:** any activation, 32-bit floats.
- **Why:** see Part 3. A fixed 16-level output needs a fixed range.

### Weights: 8-bit first layer, 2- or 4-bit elsewhere
- **On a GPU:** 32 or 16-bit floats.
- **Why:** small weights mean small on-chip memory and tiny multipliers (Part 3).
- **Consequence:** train the float model first, then quantize, then run QAT to win back accuracy.

### No skip connections, no concatenation, no transposed or upsampling convs
- **What it means:** the network is a single straight chain of layers.
- **Why:** see Part 4.
- **Consequence:** we can't use a U-Net, the usual design for "image in, grid out" tasks. Our grid
  is coarse (16 × 16), so a plain downsampling chain that ends at 16 × 16 works fine.

### Stride 2 only with 3 × 3 kernels; padding `same` only (except the first layer)
- **What it means:** 256 → 16 is four halvings (256 → 128 → 64 → 32 → 16). Each one must be a
  3 × 3 stride-2 convolution or a 2 × 2 max pool.
- **On a GPU:** any combination.
- **Why:** the convolution circuits support a fixed menu of modes. This combination isn't on it
  (undocumented why). Measured: a 5 × 5 stride-2 layer *converts* fine but **fails when mapped**.

### Fully connected layers need a 1 × 1 input
- **What it means:** an FC layer can't work on a grid directly, so you flatten first. For our grid
  output, the natural choice is to stay convolutional all the way to a 16 × 16 × 1 output.
- **Alternative:** Flatten → Dense(256) → reshape to 16 × 16 on the host. It maps (measured), and
  every output cell then sees the whole crop. The catch: 4-bit rounding hurts big dense layers a
  lot. In the tutorial, a dense head's accuracy collapsed from 0.94 to 0.33 after quantization.

### The final layer has no activation
- **What it means:** the last layer outputs raw scores (logits), and we apply the sigmoid ourselves
  afterwards, on the host computer or the chip's small built-in ARM CPU.
- **Why:** an activation needs an output quantizer (the fixed 16-level range from Part 3). The
  tools don't add one to the last layer, so conversion fails ("output_quantizer is mandatory").
  The raw scores also keep more detail than 16 levels would, which helps when ranking.

### The model should fit in one sequence
- **Why:** see Part 5. More sequences mean reloading the chip for every image.

---

## Part 7: The toolchain in plain words

```
1. Build + train      2. Quantize          3. Convert            4. Map
   (Keras, floats) ──► (QuantizeML:    ──► (CNN2SNN: turns   ──► (akida: place layers
                        round to 4-bit,     Keras layers into     onto the 78 NPs of a
                        calibrate, QAT)     Akida layers, .fbz)   real or virtual chip)
```

- **Keras / tf_keras:** the Python library we write the model in. MetaTF needs the older Keras 2
  (`tf_keras`), not Keras 3.
- **QuantizeML:** does the rounding (Part 3).
- **CNN2SNN:** "CNN to Spiking Neural Network". It converts the quantized model into Akida's
  integer, event-based format and saves a `.fbz` file.
- **akida:** runs the `.fbz`. Without a board it uses a **software simulator** that gives
  bit-for-bit the same results as the chip, just slower. A **virtual device**
  (`akida.AKD1000()`) lets us check whether a model *fits* without owning the chip.
- **Target version:** the tools default to Akida **v2**. For v1 you must wrap the steps in
  `with set_akida_version(AkidaVersion.v1):`, otherwise the v2 rules are applied.
- **Input scaling:** the model's first Keras layer should be `Rescaling(1/255)`, so the model takes
  0–255 integers just like the chip. Getting this wrong silently cost the earlier reference model
  0.10 AUC.

---

## Part 8: The surprises we hit, explained

1. **"act_step should be between 0 and 65535".** The chip stores the last layer's step size
   (Part 3) in a **16-bit** slot, which holds whole numbers up to 65,535. With untrained, random
   weights the scales came out absurd and didn't fit. After a little real training they did. So
   only trust a "does it fit" check on a trained model, and re-check after every training run.
2. **Errors appear late.** Some illegal layers convert without complaint and only fail at the
   mapping step. Always map with `hw_only=True` as part of the pipeline.
3. **After mapping, the simulator stops working.** Once a model is mapped to a *virtual* device it
   expects a real chip. To evaluate a model, load it fresh from the `.fbz` file and don't map it.
4. **Dark images and 8 bits.** The chip takes 0–255 integers. Without per-image normalization the
   very dark low-sun test images would use only a handful of those 256 values and lose most of
   their detail. That's why we divide each crop by its own brightness (99th percentile) first.
5. **No power or speed numbers.** We have no physical board, so we can't measure latency or energy
   and must not claim any.

---

## Part 9: What our v1 model looks like

```
uint8 256×256×1 → Rescaling(1/255)          make 0–255 integers into 0–1 for training
 └ Conv 3×3, stride 2, ReLU6     128×128     first layer, on the HRC, 8-bit weights
 └ SepConv 3×3, stride 2         64×64       ┐ each halves the size;
 └ SepConv 3×3, stride 2         32×32       │ big maps = many NPs
 └ SepConv 3×3, stride 2         16×16       ┘ now one position per output cell
 └ a few more SepConvs           16×16       cheap: widens the view so each cell
                                             can "see" hazards around it
 └ SepConv 3×3, 1 filter, no activation      → 16×16×1 raw scores
 (sigmoid applied afterwards on the host)    → probability of "landable"
```

What we're free to change, within the rules:
- the number of channels,
- how many layers sit at the 16 × 16 stage,
- using 3 input channels,
- the training tricks (rotation augmentation against the test set's random camera roll,
  normalization against its dark images).

---

## Part 10: What v2 relaxes (for later)

| v1 limit | v2 |
|---|---|
| bounded ReLU only | plain ReLU too, plus GELU, SiLU and others via a look-up table |
| 4-bit activations | up to 8-bit (256 levels instead of 16) |
| no skip connections | `Add` and `Concatenate` supported, so ResNet- and U-Net-style designs become possible |
| no upsampling | transposed convolutions supported, so decoders become possible |
| input height ≤ 256 | ≤ 384 |
| fused separable convs | depthwise and pointwise as separate layers |

---

## Quick glossary

| Term | One-line meaning |
|---|---|
| Activation | A layer's output values (also the non-linear function applied to them, e.g. ReLU) |
| AUC | Ranking score: probability that a random landable cell scores higher than a random unlandable one |
| Calibration | Measuring value ranges on real data to choose quantization scales |
| Channel | One "detector" layer of a feature map |
| Event / spike | A non-zero activation sent from one layer to the next on Akida |
| `.fbz` | Saved Akida model file |
| Feature map | The grid of numbers a layer outputs |
| Filter / kernel | The small learned window a convolution slides over the image |
| HRC | Akida's input unit; runs the first layer on raw pixels |
| Logit | Raw score before sigmoid |
| Mapping | Assigning layers to the chip's NPs |
| NP | One of Akida's 78 small processors, each with its own memory |
| QAT | Training a bit more with rounding switched on, to recover accuracy |
| Quantization | Replacing decimals with few-bit integers × a scale |
| Receptive field | How much of the input one output value can see |
| Sequence | One chunk of a model loaded onto the chip at a time (want: 1) |
| Stride | How far the convolution window jumps; stride 2 halves the size |
| uint8 | Whole number 0–255 |
