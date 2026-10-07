"""The two building blocks every network in this lab is made of.

A "block" is the unit that cnn2snn turns into ONE Akida layer:

    convolution (no bias)  ->  BatchNormalization  ->  ReLU(max_value=6)

Why each piece (details in the notebook, sections 2-5):
  * convolution   learns local patterns (edges, crater rims, shadows); the weights ARE the network
  * use_bias=False BN's shift (beta) already plays the role of a bias, so a conv bias is redundant
  * BatchNorm      keeps each channel's activations at a sane scale -> faster, more stable training;
                   at conversion it is folded into the conv weights, so it costs nothing on the chip
  * ReLU(6)        the non-linearity; Akida v1 needs it BOUNDED (4-bit activations = 16 levels in 0..6)

Use the keras functional style: every function takes a tensor `x` and returns a new tensor.
Give every layer a unique `name` (e.g. f"{name}_bn"), it makes model.summary() readable and the
conversion error messages point at the right layer.
"""
import tf_keras as keras
from tf_keras import layers


def _reg(l2: float):
    """An L2 weight penalty, or None when l2 == 0 (used by the ambitious net)."""
    return keras.regularizers.l2(l2) if l2 > 0 else None


def conv_block(x, filters: int, name: str, strides: int = 1, kernel_size: int = 3, l2: float = 0.0):
    """Standard convolution block: Conv2D -> BatchNormalization -> ReLU(6).

    Shapes: (H, W, C_in) -> (H / strides, W / strides, filters)
    Params of the conv: kernel_size * kernel_size * C_in * filters  (no bias)
    """
    conv = layers.Conv2D(filters=filters, kernel_size=kernel_size, strides=strides, padding="same", use_bias=False,  kernel_regularizer=_reg(l2), name=name)
    bnorm = layers.BatchNormalization(name=f"{name}_bn")
    relu = layers.ReLU(max_value=6,name=f"{name}_relu")
    x=conv(x)
    x=bnorm(x)
    x=relu(x)
    return x
    
def sep_block(x, filters: int, name: str, strides: int = 1, kernel_size: int = 3, l2: float = 0.0):
    """Depthwise-separable block: SeparableConv2D -> BatchNormalization -> ReLU(6).

    A separable conv is two steps fused into one layer:
      depthwise: one kernel_size x kernel_size filter PER input channel (looks at space)
      pointwise: a 1x1 conv that mixes channels                       (looks at channels)
    Params: kernel_size*kernel_size*C_in  +  C_in*filters   (much less than Conv2D)

    Akida v1 needs the FUSED layers.SeparableConv2D, never DepthwiseConv2D + Conv2D(1x1).
    """
    # TODO(you): same three steps as conv_block, but with layers.SeparableConv2D.
    #             Its regularizer arguments are depthwise_regularizer= and pointwise_regularizer=
    #             (pass _reg(l2) to both).
    sepconv = layers.SeparableConv2D(filters=filters, kernel_size=kernel_size, strides=strides, padding="same", use_bias=False,  depthwise_regularizer=_reg(l2), pointwise_regularizer=_reg(l2), name=name)
    bnorm = layers.BatchNormalization(name=f"{name}_bn")
    relu = layers.ReLU(max_value=6,name=f"{name}_relu")
    x=sepconv(x)
    x=bnorm(x)
    x=relu(x)
    return x  
    