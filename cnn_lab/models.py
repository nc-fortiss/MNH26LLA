"""Three networks, simple -> ambitious. All of them:  uint8 (256, 256, 1)  ->  float logits (16, 16, 1).

256 -> 16 is a factor 16 = 2^4, so every network has EXACTLY FOUR stride-2 blocks.
Everything here must pass `python -m cnn_lab.check_v1 --arch <name>` (the Akida v1 rules).

Common start and end of every network (write it the same way in all three):

    inp = keras.Input((256, 256, 1), dtype="uint8", name="image")
    x = layers.Rescaling(1 / 255.0, name="rescale")(inp)      # 0..255 -> 0..1, folded into layer 1 by cnn2snn
    ... blocks ...
    logits = <one last conv with 1 filter, NO BatchNorm, NO activation>(x)
    return keras.Model(inp, logits, name="...")

The first conv after Rescaling must be a normal Conv2D (it runs on Akida's input unit, the HRC),
use conv_block for it in every network.
"""
import tf_keras as keras
from tf_keras import layers

from .blocks import conv_block, sep_block  # noqa: F401  (you will use these)


def build_simple() -> keras.Model:
    """Net A, "plain CNN": only standard convolutions, ~61 k params, receptive field 31 px.

        Rescaling                                  256x256x1
        conv_block  16, stride 2                   128x128x16
        conv_block  32, stride 2                    64x64x32
        conv_block  64, stride 2                    32x32x64
        conv_block  64, stride 2                    16x16x64
        Conv2D 1, kernel 1x1, padding "same"        16x16x1   <- head: no BN, no ReLU
    """
    inp = keras.Input((256, 256, 1), dtype="uint8", name="image")
    x = layers.Rescaling(1 / 255.0, name="rescale")(inp)

    x = conv_block(x, 16, "conv_1", strides=2)      # 256 -> 128
    x = conv_block(x, 32, "conv_2", strides=2)      # 128 -> 64
    x = conv_block(x, 64, "conv_3", strides=2)      #  64 -> 32
    x = conv_block(x, 64, "conv_4", strides=2)      #  32 -> 16

    logits = layers.Conv2D(1, kernel_size=1, padding="same", name="head")(x)
    return keras.Model(inp, logits, name="simple")



def build_medium() -> keras.Model:
    """Net B, "separable + context": cheap separable convs, then 2 extra blocks at 16x16 (~68 k params).

        Rescaling                                   256x256x1
        conv_block  32, stride 2                    128x128x32   (input layer: normal conv)
        sep_block   64, stride 2                     64x64x64
        sep_block  128, stride 2                     32x32x128
        sep_block  128, stride 2                     16x16x128
        sep_block  128, stride 1   x2                16x16x128   "context": receptive field 63 -> 127 px
        SeparableConv2D 1, 3x3, padding "same"       16x16x1     <- head: no BN, no ReLU

    Why extra blocks at 16x16? Each one widens what an output cell "sees" by 2*16 = 32 px,
    and at 16x16 they are cheap on the chip (constraints doc section 5).
    """
    # TODO(you): write it. Tip: use a for-loop for the two context blocks (names "ctx_1", "ctx_2").
    inp = keras.Input((256, 256, 1), dtype="uint8", name="image")
    x = layers.Rescaling(1 / 255.0, name="rescale")(inp)
    x = conv_block(x, 32, "conv_1", strides=2)       # 256 -> 128   input layer (HRC): a normal conv
    x = sep_block(x, 64, "sep_2", strides=2)         # 128 -> 64
    x = sep_block(x, 128, "sep_3", strides=2)        #  64 -> 32
    x = sep_block(x, 128, "sep_4", strides=2)        #  32 -> 16

    for j in range(1, 3):                            # j = 1, 2: two context blocks, stay at 16x16
        x = sep_block(x, 128, f"ctx_{j}")            # stride 1 (the default): only widens the view

    logits = layers.SeparableConv2D(1, 3, padding="same", name="head")(x)   # 16x16x1, no BN, no ReLU
    return keras.Model(inp, logits, name="medium")


def build_ambitious(n_ctx: int = 4, ctx_kernel: int = 3, extra_hi_res: bool = False,
                    l2: float = 0.0) -> keras.Model:
    """Net C, "wide, deep, whole-crop view" (~360 k params with the defaults).

        Rescaling                                         256x256x1
        conv_block  32, stride 2                          128x128x32
        [if extra_hi_res] sep_block 64, stride 1          128x128x64   OFF by default: the most
                                                                          NP-expensive spot on the chip
        sep_block   64, stride 2                           64x64x64
        sep_block  128, stride 2                           32x32x128
        sep_block  256, stride 2                           16x16x256
        sep_block  256, stride 1, kernel ctx_kernel  x n_ctx   16x16x256   receptive field -> whole crop
        sep_block  128, stride 1                           16x16x128   narrow before the head
                                                                         (a head fed by 256+ channels can
                                                                          fail Akida mapping: "act_step")
        SeparableConv2D 1, 3x3, padding "same"             16x16x1     <- head: no BN, no ReLU

    Arguments are switches we test one at a time:
      n_ctx         number of context blocks at 16x16 (4..6 is measured to fit the chip)
      ctx_kernel    3 (safe) or 5 (legal, not yet mapped by us)
      extra_hi_res  extra block at 128x128 (legal, not yet mapped by us)
      l2            weight decay, pass it to every block (training-only, conversion never sees it)
    """
    # TODO(you): write it. Pass l2=l2 to every block.
    raise NotImplementedError("write build_ambitious (models.py)")


# name -> builder, used by check_v1.py and train_lab.py (--arch)
ARCHS = {
    "simple": build_simple,
    "medium": build_medium,
    "ambitious": build_ambitious,
}
