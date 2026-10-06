"""An Akida-v1-compliant fully convolutional network: 256x256x1 uint8 -> 16x16x1 logits.

Every choice below is forced or suggested by the v1 rules in explore/akida_v1_constraints.md:
  * uint8 input, 1 channel, height <= 256          -> Input(256, 256, 1, uint8) + Rescaling inside the model
  * bounded ReLU only                              -> ReLU(max_value=6)
  * no skip connections / upsampling              -> one straight chain of layers
  * stride 2 only with 3x3 kernels, 'same' padding -> every downsampling is a 3x3 stride-2 conv
  * separable convs must be fused                  -> SeparableConv2D (not Depthwise + 1x1)
  * last layer has no activation                   -> it outputs logits; sigmoid happens on the host
  * BatchNorm is folded into the weights at conversion, so convs use use_bias=False
"""
import tf_keras as keras
from tf_keras import layers

from .config import Config


def conv_block(x, filters, name, strides=1):
    x = layers.Conv2D(filters, 3, strides=strides, padding="same", use_bias=False, name=name)(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(6.0, name=f"{name}_relu")(x)


def sep_block(x, filters, name, strides=1):
    x = layers.SeparableConv2D(filters, 3, strides=strides, padding="same", use_bias=False, name=name)(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(6.0, name=f"{name}_relu")(x)


def build_model(cfg: Config) -> keras.Model:
    inp = keras.Input((256, 256, 1), dtype="uint8", name="image")
    x = layers.Rescaling(1 / 255.0, name="rescale")(inp)            # folded into the first layer by cnn2snn

    x = conv_block(x, cfg.stem_filters, "conv_0", strides=2)        # 128x128 - InputConvolutional (HRC)
    for i, w in enumerate(cfg.widths, start=1):
        x = sep_block(x, w, f"sep_{i}", strides=2)                  # 64 -> 32 -> 16
    for j, w in enumerate(cfg.extra_blocks, start=1):
        x = sep_block(x, w, f"ctx_{j}")                             # stays 16x16: more context per cell

    logits = layers.SeparableConv2D(1, 3, padding="same", name="head")(x)   # 16x16x1, no activation
    return keras.Model(inp, logits, name=cfg.run_name)


def receptive_field(cfg: Config) -> int:
    """Input pixels seen by one output cell (all kernels 3x3)."""
    r, jump = 1, 1
    for _ in range(1 + len(cfg.widths)):                            # stride-2 layers
        r, jump = r + 2 * jump, jump * 2
    return r + 2 * jump * (len(cfg.extra_blocks) + 1)               # stride-1 blocks + head
