"""The network: uint8 256x256 image -> 16x16 grid of 'landable' scores (logits).

Akida v1 rules followed here:
  * input uint8, 1 channel, Rescaling(1/255) inside the model
  * every block: Conv -> (MaxPool) -> BatchNorm -> ReLU(max 6)   (bounded ReLU only)
  * first conv 3x3 stride 2; later strides only via 2x2 max-pool; padding 'same'
  * separable convs 3x3 (cheap: more layers fit in 78 NPs)
  * no Dense, no sigmoid: last layer = 1x1 conv, no activation (sigmoid on the host)

    256 -conv s2-> 128 -conv+pool-> 64 -sep+pool-> 32 -sep+pool-> 16 -sep-> 16 -sep-> 16 -1x1-> 16
"""
from akida_utils import get_keras

WIDTHS = (16, 32, 64, 64, 64, 64)


def _act(keras, x, name, activation):
    if activation == "relu6":
        return keras.layers.ReLU(6.0, name=name)(x)
    if activation == "relu":
        return keras.layers.ReLU(name=name)(x)
    if activation == "leaky":
        return keras.layers.LeakyReLU(0.1, name=name)(x)
    return keras.layers.Activation(activation, name=name)(x)  # e.g. sigmoid, tanh


def build_model(widths=WIDTHS, activation="relu6"):
    keras = get_keras()
    L = keras.layers
    w0, w1, w2, w3, w4, w5 = widths

    inp = keras.Input((256, 256, 1), dtype="uint8", name="input")
    x = L.Rescaling(1.0 / 255.0, name="rescale")(inp)

    # 1  input conv: edges, bright/dark spots                     -> 128x128
    x = L.Conv2D(w0, 3, strides=2, padding="same", use_bias=False, name="conv_0")(x)
    x = L.BatchNormalization(name="bn_0")(x)
    x = _act(keras, x, "act_0", activation)

    # 2  conv + pool: crater rims, shadows                         -> 64x64
    x = L.Conv2D(w1, 3, padding="same", use_bias=False, name="conv_1")(x)
    x = L.MaxPool2D(2, padding="same", name="pool_1")(x)  # v1: pool padding == conv padding
    x = L.BatchNormalization(name="bn_1")(x)
    x = _act(keras, x, "act_1", activation)

    # 3-4 separable + pool: whole craters                          -> 32 -> 16
    for i, w in ((2, w2), (3, w3)):
        x = L.SeparableConv2D(w, 3, padding="same", use_bias=False, name=f"sep_{i}")(x)
        x = L.MaxPool2D(2, padding="same", name=f"pool_{i}")(x)
        x = L.BatchNormalization(name=f"bn_{i}")(x)
        x = _act(keras, x, f"act_{i}", activation)

    # 5-6 separable at 16x16: each cell looks at its neighbours    (clearance rule)
    for i, w in ((4, w4), (5, w5)):
        x = L.SeparableConv2D(w, 3, padding="same", use_bias=False, name=f"sep_{i}")(x)
        x = L.BatchNormalization(name=f"bn_{i}")(x)
        x = _act(keras, x, f"act_{i}", activation)

    # 7  head: one logit per cell, NO activation                   -> 16x16x1
    out = L.Conv2D(1, 1, name="head")(x)
    return keras.Model(inp, out, name=f"selene_{activation}")


# ----------------------------------------------------------------------------- v2
# v2 follows the team's measured findings (repo nc-fortiss/MNH26LLA):
#  * Ahmed (branch "ahmed", cnn_lab "medium"): downsample with stride-2 SEPARABLE blocks, not a
#    full conv at 64x64 + max-pool. Our v1 conv_1 alone took 20 of 71 NPs; a separable stride-2
#    block does the same 2x shrink far cheaper, so the budget goes into width and context.
#  * context blocks at 16x16 widen what each cell sees by 32 px each (clearance rule), and a
#    3x3 separable head adds one more ring of context for free.
#  * k-hesselmann ("big", 188k): wider (256) also maps on the AKD1000, at 65 NPs.
#    256 -conv s2-> 128 -sep s2-> 64 -sep s2-> 32 -sep s2-> 16 -ctx..-> 16 -sep 3x3 head-> 16
ARCHS = {
    #        stem  down widths        context blocks        params  receptive field
    "v2m": (32, (64, 128, 128), (128, 128)),               # ~68k   127 px  (= Ahmed's medium)
    "v2x": (32, (64, 128, 128), (128, 128, 128, 128)),     # ~104k  191 px  (more context)
    "v2l": (32, (64, 128, 256), (256, 256)),               # ~188k  127 px  (= k-hesselmann's big)
}


def build_v2(arch="v2m", l2=0.0):
    keras = get_keras()
    L = keras.layers
    stem, down, ctx = ARCHS[arch]
    reg = keras.regularizers.l2(l2) if l2 > 0 else None

    def block(x, filters, name, strides=1, sep=True):
        if sep:
            x = L.SeparableConv2D(filters, 3, strides=strides, padding="same", use_bias=False,
                                  depthwise_regularizer=reg, pointwise_regularizer=reg, name=name)(x)
        else:
            x = L.Conv2D(filters, 3, strides=strides, padding="same", use_bias=False,
                         kernel_regularizer=reg, name=name)(x)
        x = L.BatchNormalization(name=f"{name}_bn")(x)
        return L.ReLU(6.0, name=f"{name}_relu")(x)

    inp = keras.Input((256, 256, 1), dtype="uint8", name="input")
    x = L.Rescaling(1.0 / 255.0, name="rescale")(inp)
    x = block(x, stem, "conv_0", strides=2, sep=False)       # 128  input layer (HRC): normal conv
    for i, w in enumerate(down, start=1):                    # 64, 32, 16
        x = block(x, w, f"sep_{i}", strides=2)
    for j, w in enumerate(ctx, start=1):                     # stay at 16x16, widen the view
        x = block(x, w, f"ctx_{j}")
    out = L.SeparableConv2D(1, 3, padding="same", name="head")(x)   # 16x16x1, no BN, no ReLU
    return keras.Model(inp, out, name=f"selene_{arch}")


def build(arch="v1", activation="relu6", l2=0.0):
    """One entry point: 'v1' = the model on the chip today (unchanged), or a v2 preset."""
    if arch == "v1":
        return build_model(activation=activation)
    return build_v2(arch, l2)


def masked_bce(y_true, y_pred):
    """Binary cross-entropy on logits, ignoring cells with valid == 0.
    y_true[..., 0] = label, y_true[..., 1] = valid."""
    import tensorflow as tf
    label, valid = y_true[..., 0:1], y_true[..., 1:2]
    loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=label, logits=y_pred)
    return tf.reduce_sum(loss * valid) / tf.maximum(tf.reduce_sum(valid), 1.0)


if __name__ == "__main__":
    import sys
    build(sys.argv[1] if len(sys.argv) > 1 else "v1").summary()
