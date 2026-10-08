"""Probe what fits on Akida v1 (AKD1000) for the 256x256 -> 16x16 landability task.

Builds candidate Keras models, quantizes them with the v1 settings, converts with
cnn2snn targeting AkidaVersion.v1 and maps onto a *virtual* AKD1000 in both the
default (AllNps) and Minimal map modes. Weights are untrained: this only measures
what is legal and what it costs on the chip, not accuracy.

Run with the akida venv:
    ~/.venvs/akida/Scripts/python.exe analysis/akida_v1_probe.py
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import numpy as np
import tf_keras as keras
from tf_keras import layers

import akida
from akida import MapMode
from cnn2snn import AkidaVersion, convert, set_akida_version
from quantizeml.models import QuantizationParams, quantize

QP_V1 = QuantizationParams(input_weight_bits=8, weight_bits=4, activation_bits=4, per_tensor_activations=True)
CALIB = np.random.default_rng(0).integers(0, 256, (32, 256, 256, 1), dtype=np.uint8)


def conv_bn_relu(x, f, name, k=3, s=1):
    x = layers.Conv2D(f, k, strides=s, padding="same", use_bias=False, name=name)(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(6.0, name=f"{name}_relu")(x)


def sep_bn_relu(x, f, name, s=1, k=3):
    x = layers.SeparableConv2D(f, k, strides=s, padding="same", use_bias=False, name=name)(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(6.0, name=f"{name}_relu")(x)


def backbone(widths, extra=(), stem=16, sep=True, pool=False):
    """Stem conv /2, then one block per width with stride 2 (-> 16x16), then `extra` 16x16 blocks."""
    inp = keras.Input((256, 256, 1), dtype="uint8")
    x = layers.Rescaling(1 / 255.0)(inp)
    x = conv_bn_relu(x, stem, "conv_0", s=2)
    block = sep_bn_relu if sep else conv_bn_relu
    for i, w in enumerate(widths):
        if pool:
            x = block(x, w, f"b{i}")
            x = layers.MaxPool2D(2, padding="same", name=f"b{i}_pool")(x)
        else:
            x = block(x, w, f"b{i}", s=2)
    for j, w in enumerate(extra):
        x = block(x, w, f"x{j}")
    return inp, x


def sep_head(x):
    return layers.SeparableConv2D(1, 3, padding="same", name="head")(x)  # logits, no activation


def relu_head(x):
    """Bounded head: sidesteps the act_step overflow that untrained logit heads can hit (see notes)."""
    x = layers.SeparableConv2D(1, 3, padding="same", name="head")(x)
    return layers.ReLU(6.0, name="head_relu")(x)


def conv1x1_head(x):
    return layers.Conv2D(1, 1, padding="same", name="head")(x)


def make(widths, extra=(), head=sep_head, **kw):
    def f():
        inp, x = backbone(widths, extra, **kw)
        return keras.Model(inp, head(x))
    return f


def rf(n_stride2, n_extra, head_k=3):
    """Receptive field in input px for 3x3 kernels: stem + n_stride2 blocks (/2 each) + extra + head."""
    r, j = 1, 1
    for _ in range(1 + n_stride2):
        r, j = r + 2 * j, j * 2
    for _ in range(n_extra):
        r += 2 * j
    return r + (head_k - 1) * j


CANDIDATES = {
    # name: (builder, receptive field)
    "ref 16-32-64-128 (replica)": (make((32, 64, 128)), rf(3, 0)),
    "x2 width 32-64-128-256": (make((64, 128, 256), stem=32), rf(3, 0)),
    "x4 width 64-128-256-512": (make((128, 256, 512), stem=64), rf(3, 0)),
    "ref + 2x128 @16x16": (make((32, 64, 128), extra=(128, 128)), rf(3, 2)),
    "ref + 4x256 @16x16": (make((32, 64, 128), extra=(256,) * 4), rf(3, 4)),
    "x2 + 6x256 @16x16": (make((64, 128, 256), extra=(256,) * 6, stem=32), rf(3, 6)),
    "x4 width, ReLU head": (make((128, 256, 512), stem=64, head=relu_head), rf(3, 0)),
    "x2 + 6x256, ReLU head": (make((64, 128, 256), extra=(256,) * 6, stem=32, head=relu_head), rf(3, 6)),
    "x4 + 8x512, ReLU head": (make((128, 256, 512), extra=(512,) * 8, stem=64, head=relu_head), rf(3, 8)),
    "ref, 1x1 conv head": (make((32, 64, 128), head=conv1x1_head), rf(3, 0, 1)),
    "ref, standard convs": (make((32, 64, 128), sep=False), rf(3, 0)),
    "ref, maxpool instead of stride": (make((32, 64, 128), pool=True), None),
}


def unsupported():
    """Patterns expected to break v1 conversion; we record the actual error."""
    def skip_add():
        inp, x = backbone((32, 64, 128))
        y = sep_bn_relu(x, 128, "s")
        return keras.Model(inp, sep_head(layers.Add()([x, y])))

    def unbounded_relu():
        inp = keras.Input((256, 256, 1), dtype="uint8")
        x = layers.Rescaling(1 / 255.0)(inp)
        x = layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        return keras.Model(inp, sep_head(x))

    def conv5_stride2():
        inp, x = backbone((32,))
        x = conv_bn_relu(x, 64, "c5", k=5, s=2)
        return keras.Model(inp, sep_head(x))

    def upsample_decoder():
        inp, x = backbone((32, 64, 128, 128))  # down to 8x8
        x = layers.Conv2DTranspose(64, 3, strides=2, padding="same")(x)  # back to 16x16
        x = layers.ReLU(6.0)(x)
        return keras.Model(inp, sep_head(x))

    def input_too_big():
        inp = keras.Input((384, 384, 1), dtype="uint8")
        x = layers.Rescaling(1 / 255.0)(inp)
        x = conv_bn_relu(x, 16, "conv_0", s=2)
        x = sep_bn_relu(x, 32, "b0", s=2)
        return keras.Model(inp, sep_head(x))

    return {"Add skip connection": skip_add, "unbounded ReLU": unbounded_relu,
            "5x5 conv stride 2 (non-input)": conv5_stride2, "Conv2DTranspose decoder": upsample_decoder,
            "384x384 input (> 256 rows)": input_too_big}


def to_akida(build):
    with set_akida_version(AkidaVersion.v1):
        km = build()
        calib = CALIB if km.input_shape[1] == 256 else np.zeros((8,) + km.input_shape[1:], np.uint8)
        qm = quantize(km, qparams=QP_V1, samples=calib, num_samples=len(calib), batch_size=8, epochs=1)
        return km, convert(qm)


def nps(m, mode):
    m.map(akida.AKD1000(), hw_only=False, mode=mode)
    seqs = m.sequences
    hw = [s for s in seqs if s.backend == akida.BackendType.Hardware]
    n = sum(len(l.mapping.nps) for s in hw for p in s.passes for l in p.layers if l.mapping)
    return n, len(seqs), sum(len(s.passes) for s in seqs), sum(len(s.program or b"") for s in hw)


if __name__ == "__main__":
    keras.utils.set_random_seed(0)
    print(f"AKD1000 virtual device: {len(akida.AKD1000().mesh.nps)} NPs + 1 HRC (input layer); "
          "NP counts below include the HRC\n")
    print(f"{'candidate':34s} {'params':>8s} {'RF px':>6s} | {'NPs min':>7s} {'NPs all':>7s} {'seq':>3s} {'pass':>4s} {'prog KB':>7s}")
    for name, (build, r) in CANDIDATES.items():
        try:
            km, ak = to_akida(build)
            path = "probe_tmp.fbz"
            ak.save(path)
            n_min, *_ = nps(akida.Model(path), MapMode.Minimal)
            n_all, seq, passes, prog = nps(akida.Model(path), MapMode.AllNps)
            os.remove(path)
            print(f"{name:34s} {km.count_params():8,d} {str(r or '-'):>6s} | {n_min:7d} {n_all:7d} {seq:3d} {passes:4d} {prog / 1024:7.1f}")
        except Exception as e:  # noqa: BLE001
            print(f"{name:34s} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:110]}")

    print("\nPatterns expected to be illegal on v1:")
    for name, build in unsupported().items():
        try:
            _, ak = to_akida(build)
            try:
                ak.map(akida.AKD1000(), hw_only=True)
                print(f"  {name:32s} converts AND maps (hw_only) -- allowed")
            except Exception as e:  # noqa: BLE001
                print(f"  {name:32s} converts, but map(hw_only) fails: {str(e).splitlines()[0][:110]}")
        except Exception as e:  # noqa: BLE001
            print(f"  {name:32s} conversion fails: {type(e).__name__}: {str(e).splitlines()[0][:110]}")
