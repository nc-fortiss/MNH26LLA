"""An Akida-v2 fully convolutional network: 256x256x1 uint8 -> 16x16x1 logits.

Same skeleton as the v1 model (pipeline/landing/model.py), with the v2 differences:
  * no fused SeparableConv2D on v2   -> DepthwiseConv2D 3x3 + BN + act, then Conv2D 1x1 + BN + act
  * activations beyond ReLU6         -> plain ReLU, or GELU / SiLU / LeakyReLU via the chip's look-up table
  * skip connections (Add, Concatenate) -> optional residual blocks at 16x16 and a 32x32 shortcut
  * 5x5 / 7x7 depthwise kernels         -> optional ConvNeXt-like inverted residual blocks
  * DepthwiseConv2DTranspose            -> optional coarse-context branch (16 -> 4 -> 16)
  * input layer kernels up to 7x7       -> optional larger stem
  * the last layer still has no activation; v2 appends a Dequantizer, sigmoid stays on the host
Unchanged rules: uint8 input with Rescaling folded into the first layer, stride 2 only on 3x3
kernels, 'same' padding, BatchNorm folded at conversion (so convs use use_bias=False).
"""
import tf_keras as keras
from quantizeml.layers import DepthwiseConv2DTranspose            # not in Keras; BrainChip's layer
from tf_keras import layers

from .config import V2Config


def act(kind: str, name: str):
    if kind == "relu6":
        return layers.ReLU(6.0, name=name)
    if kind == "relu":
        return layers.ReLU(name=name)                                # unbounded: v2 only
    if kind == "leaky":
        return layers.LeakyReLU(0.1, name=name)                      # look-up table on v2
    if kind in ("gelu", "silu"):
        return layers.Activation("gelu" if kind == "gelu" else "swish", name=name)  # look-up table on v2
    raise ValueError(f"unknown activation {kind!r}")


def conv_block(x, filters, name, a, strides=1, kernel=3):
    x = layers.Conv2D(filters, kernel, strides=strides, padding="same", use_bias=False, name=name)(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return act(a, f"{name}_act")(x)


def sep_block(x, filters, name, a, strides=1):
    """v1's fused separable conv, written the v2 way: depthwise 3x3, then pointwise 1x1."""
    x = layers.DepthwiseConv2D(3, strides=strides, padding="same", use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = act(a, f"{name}_dw_act")(x)
    return conv_block(x, filters, f"{name}_pw", a, kernel=1)


def res_block(x, name, a):
    """x + pointwise(depthwise(x)), then the activation (needs v2's Add). The shortcut lets a deep
    16x16 stack train like a shallow one, so context can grow to the whole crop."""
    y = layers.DepthwiseConv2D(3, padding="same", use_bias=False, name=f"{name}_dw")(x)
    y = layers.BatchNormalization(name=f"{name}_dw_bn")(y)
    y = act(a, f"{name}_dw_act")(y)
    y = layers.Conv2D(x.shape[-1], 1, use_bias=False, name=f"{name}_pw")(y)
    y = layers.BatchNormalization(name=f"{name}_pw_bn")(y)
    return act(a, f"{name}_act")(layers.Add(name=f"{name}_add")([x, y]))


def invres_block(x, name, a, kernel=7, expand=2):
    """ConvNeXt-like inverted residual: large depthwise kernel (v2 allows 5x5/7x7), widen with a
    1x1 + activation, project back with a linear 1x1, add the input. One 7x7 block at 16x16 widens
    the view by 96 px (a 3x3 block: 32 px)."""
    c = x.shape[-1]
    y = layers.DepthwiseConv2D(kernel, padding="same", use_bias=False, name=f"{name}_dw")(x)
    y = layers.BatchNormalization(name=f"{name}_dw_bn")(y)
    y = conv_block(y, c * expand, f"{name}_exp", a, kernel=1)
    y = layers.Conv2D(c, 1, use_bias=False, name=f"{name}_proj")(y)
    y = layers.BatchNormalization(name=f"{name}_proj_bn")(y)
    return layers.Add(name=f"{name}_add")([x, y])                  # linear: no activation after the sum


def up_block(x, filters, name, a):
    """x2 upsampling the AkidaUNet way: DepthwiseConv2DTranspose 4x4/2 (8-bit only on v2), then 1x1."""
    x = DepthwiseConv2DTranspose(4, strides=2, padding="same", use_bias=False, name=f"{name}_dwt")(x)
    x = layers.BatchNormalization(name=f"{name}_dwt_bn")(x)
    x = act(a, f"{name}_dwt_act")(x)
    x = layers.Conv2D(filters, 1, use_bias=False, name=f"{name}_pw")(x)
    return layers.BatchNormalization(name=f"{name}_pw_bn")(x)


def context_branch(x16, a):
    """Coarse context: 16 -> 8 -> 4 (one 4x4 cell sees most of the crop), back up to 16x16 and
    added to the features at each scale (top half of a U-Net / feature pyramid)."""
    c = x16.shape[-1]
    x8 = sep_block(x16, c, "ctxdown_8", a, strides=2)
    x4 = sep_block(x8, c, "ctxdown_4", a, strides=2)
    x8 = act(a, "ctxmerge_8_act")(layers.Add(name="ctxmerge_8")([x8, up_block(x4, c, "ctxup_8", a)]))
    return act(a, "ctxmerge_16_act")(layers.Add(name="ctxmerge_16")([x16, up_block(x8, c, "ctxup_16", a)]))


def build_model(cfg: V2Config) -> keras.Model:
    a = cfg.activation
    inp = keras.Input((256, 256, 1), dtype="uint8", name="image")
    x = layers.Rescaling(1 / 255.0, name="rescale")(inp)            # folded into the input layer

    x = conv_block(x, cfg.stem_filters, "conv_0", a, strides=2, kernel=cfg.stem_kernel)  # 128x128 (InputConv2D)
    feats = {}
    for i, w in enumerate(cfg.widths, start=1):
        x = sep_block(x, w, f"sep_{i}", a, strides=2)               # 64 -> 32 -> 16
        feats[x.shape[1]] = x
    if cfg.skip32:                                                  # finer detail from 32x32, brought to 16x16
        s = conv_block(feats[32], cfg.skip32, "skip32", a, strides=2)
        x = layers.Concatenate(name="skip32_cat")([x, s])
    if cfg.context:
        x = context_branch(x, a)
    for j, w in enumerate(cfg.extra_blocks, start=1):
        x = sep_block(x, w, f"ctx_{j}", a)                          # stays 16x16
    for j in range(1, cfg.res_blocks + 1):
        if cfg.res_type == "invres":
            x = invres_block(x, f"res_{j}", a, cfg.res_kernel, cfg.res_expand)
        else:
            x = res_block(x, f"res_{j}", a)

    logits = layers.Conv2D(1, 3, padding="same", name="head")(x)    # 16x16x1, no activation
    return keras.Model(inp, logits, name=cfg.run_name)


def receptive_field(cfg: V2Config) -> int:
    """Input pixels seen by one output cell along the main path. Above 256 the cell sees the whole
    crop (padding fills the rest)."""
    r, jump = cfg.stem_kernel, 2
    for _ in cfg.widths:                                            # stride-2 layers
        r, jump = r + 2 * jump, jump * 2
    if cfg.context:                                                 # 2 more 3x3/2 down, 2 x 4x4/2 up
        r += 2 * 16 + 2 * 32 + 3 * 32 + 3 * 16
    k_res = cfg.res_kernel if cfg.res_type == "invres" else 3
    return r + jump * (2 * len(cfg.extra_blocks) + (k_res - 1) * cfg.res_blocks + 2)
