"""Probe what our 256x256 -> 16x16 landability model looks like on Akida v2 (IPv2).

Counterpart of pipeline/analysis/akida_v1_probe.py. Builds candidate Keras models, quantizes them with v2
settings, converts with cnn2snn targeting AkidaVersion.v2 and maps onto the virtual IPv2
devices (2/4/6/12 nodes) in Minimal mode with hw_only=True. The v1 submission architecture
is mapped onto the AKD1000 as the reference. Weights are untrained (calibrated on real val
crops): this measures what is legal and what it costs on the chip, not accuracy.

Run with the akida venv:
    ~/.venvs/akida/Scripts/python.exe analysis/fit_probe.py          (from akida_v2/)
"""
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import numpy as np
import tf_keras as keras
from tf_keras import layers

import akida
from cnn2snn import AkidaVersion, convert, set_akida_version
from quantizeml.models import QuantizationParams, quantize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import landing_v2  # noqa: E402,F401  (puts pipeline on the path)
from landing.config import DATA_DIR  # noqa: E402
from landing.preprocess import to_uint8  # noqa: E402

QP_V1 = QuantizationParams(input_weight_bits=8, weight_bits=4, activation_bits=4, per_tensor_activations=True)
QP_V2_4 = QuantizationParams(input_weight_bits=8, weight_bits=4, activation_bits=4)
QP_V2_8 = QuantizationParams(input_weight_bits=8, weight_bits=8, activation_bits=8)

CALIB = to_uint8(np.load(DATA_DIR / "val" / "X.npy", mmap_mode="r")[:64])[..., None]

V2_DEVICES = {"2 nodes": akida.TwoNodesIPv2, "4 nodes": akida.FourNodesIPv2,
              "6 nodes": akida.SixNodesIPv2, "12 nodes": akida.TwelveNodesIPv2}


# --- building blocks ------------------------------------------------------------------------
def conv(x, f, name, s=1, k=3, relu=6.0):
    x = layers.Conv2D(f, k, strides=s, padding="same", use_bias=False, name=name)(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(relu, name=f"{name}_relu")(x)


def sep(x, f, name, s=1, relu=6.0):
    """v1: one fused SeparableConv2D. v2 has no fused layer; written here as depthwise + pointwise."""
    x = layers.DepthwiseConv2D(3, strides=s, padding="same", use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = layers.ReLU(relu, name=f"{name}_dw_relu")(x)
    return conv(x, f, f"{name}_pw", k=1, relu=relu)


def fused_sep(x, f, name, s=1):
    x = layers.SeparableConv2D(f, 3, strides=s, padding="same", use_bias=False, name=name)(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(6.0, name=f"{name}_relu")(x)


def res_block(x, f, name, relu=None):
    """MobileNetV2-style residual block at constant resolution: x + pw(dw(x))."""
    y = layers.DepthwiseConv2D(3, padding="same", use_bias=False, name=f"{name}_dw")(x)
    y = layers.BatchNormalization(name=f"{name}_dw_bn")(y)
    y = layers.ReLU(relu, name=f"{name}_dw_relu")(y)
    y = layers.Conv2D(f, 1, use_bias=False, name=f"{name}_pw")(y)
    y = layers.BatchNormalization(name=f"{name}_pw_bn")(y)
    x = layers.Add(name=f"{name}_add")([x, y])
    return layers.ReLU(relu, name=f"{name}_relu")(x)


def stem(widths=(64, 128, 256), stem_f=32, relu=6.0):
    inp = keras.Input((256, 256, 1), dtype="uint8", name="image")
    x = layers.Rescaling(1 / 255.0, name="rescale")(inp)
    x = conv(x, stem_f, "conv_0", s=2, relu=relu)                        # 128
    feats = []
    for i, w in enumerate(widths, start=1):
        x = sep(x, w, f"sep_{i}", s=2, relu=relu)                         # 64, 32, 16
        feats.append(x)
    return inp, x, feats


def head(x):
    return layers.Conv2D(1, 3, padding="same", name="head")(x)           # logits; Dequantizer on v2


# --- candidates -------------------------------------------------------------------------------
def v1_big():
    """The current submission (big_relight) architecture, exactly as landing/model.py builds it."""
    inp = keras.Input((256, 256, 1), dtype="uint8")
    x = layers.Rescaling(1 / 255.0)(inp)
    x = conv(x, 32, "conv_0", s=2)
    for i, w in enumerate((64, 128, 256), 1):
        x = fused_sep(x, w, f"sep_{i}", s=2)
    for j in (1, 2):
        x = fused_sep(x, 256, f"ctx_{j}")
    out = layers.SeparableConv2D(1, 3, padding="same", name="head")(x)
    return keras.Model(inp, out)


def v2_port(relu=6.0):
    """Same network, v2 layer style (unfused depthwise + pointwise)."""
    inp, x, _ = stem(relu=relu)
    for j in (1, 2):
        x = sep(x, 256, f"ctx_{j}", relu=relu)
    return keras.Model(inp, head(x))


def v2_res(n=6, relu=None):
    """Port + residual blocks at 16x16: deeper context without the vanishing-gradient cost."""
    inp, x, _ = stem(relu=relu)
    for j in range(n):
        x = res_block(x, 256, f"res_{j}", relu=relu)
    return keras.Model(inp, head(x))


def v2_context(relu=None):
    """Port + a coarse context branch: 16 -> 8 -> 4 (whole-crop receptive field), back up to
    16x16 with transposed convs, merged with the 16x16 features (small FPN / U-Net top)."""
    inp, x16, _ = stem(relu=relu)
    x8 = sep(x16, 256, "down_8", s=2, relu=relu)
    x4 = sep(x8, 256, "down_4", s=2, relu=relu)
    u8 = layers.Conv2DTranspose(256, 4, strides=2, padding="same", use_bias=False, name="up_8")(x4)
    u8 = layers.BatchNormalization(name="up_8_bn")(u8)
    x8 = layers.ReLU(relu, name="up_8_relu")(layers.Add(name="merge_8")([x8, u8]))
    u16 = layers.Conv2DTranspose(256, 4, strides=2, padding="same", use_bias=False, name="up_16")(x8)
    u16 = layers.BatchNormalization(name="up_16_bn")(u16)
    x = layers.ReLU(relu, name="up_16_relu")(layers.Add(name="merge_16")([x16, u16]))
    x = sep(x, 256, "ctx", relu=relu)
    return keras.Model(inp, head(x))


def v2_multiscale(relu=None):
    """Port + skip from 32x32 (finer slope detail) brought down to 16x16 and concatenated."""
    inp, x16, feats = stem(relu=relu)
    f32 = conv(feats[1], 128, "skip_32", s=2, relu=relu)                # 32 -> 16
    x = layers.Concatenate(name="cat")([x16, f32])
    for j in (1, 2):
        x = sep(x, 256, f"ctx_{j}", relu=relu)
    return keras.Model(inp, head(x))


CANDIDATES = [
    # name, builder, akida version, qparams
    ("v1 big_relight (reference)", v1_big, AkidaVersion.v1, QP_V1),
    ("v2 port, 4-bit, ReLU6", v2_port, AkidaVersion.v2, QP_V2_4),
    ("v2 port, 8-bit, ReLU6", v2_port, AkidaVersion.v2, QP_V2_8),
    ("v2 port, 8-bit, ReLU", lambda: v2_port(relu=None), AkidaVersion.v2, QP_V2_8),
    ("v2 + 6 residual blocks, 8-bit", v2_res, AkidaVersion.v2, QP_V2_8),
    ("v2 + context branch (Conv2DTranspose), 8-bit", v2_context, AkidaVersion.v2, QP_V2_8),
    ("v2 + 32x32 skip (Concatenate), 8-bit", v2_multiscale, AkidaVersion.v2, QP_V2_8),
]


def receptive_field(model):
    """Rough receptive field along the longest path (kernel/stride bookkeeping over Conv-like layers)."""
    r, j = 1, 1
    for l in model.layers:
        k = getattr(l, "kernel_size", None)
        if k is None:
            continue
        s = l.strides[0]
        if isinstance(l, layers.Conv2DTranspose):
            r, j = r + (k[0] - 1) * j // 2, j // 2
        else:
            r, j = r + (k[0] - 1) * j, j * s
    return r


def mapping_stats(m):
    """passes, NPs in the busiest pass, distinct NPs used. A model bigger than the device runs in
    several passes (the NPs are reprogrammed between them), so NPs summed over passes can exceed it."""
    per_pass = [{(n.ident.col, n.ident.row, n.ident.id) for l in p.layers if l.mapping for n in l.mapping.nps}
                for s in m.sequences for p in s.passes]
    return len(per_pass), max(map(len, per_pass)), len(set().union(*per_pass))


def probe(name, builder, version, qp):
    print(f"\n=== {name}")
    fm = builder()
    print(f"params {fm.count_params():,}   receptive field ~{receptive_field(fm)} px")
    try:
        with set_akida_version(version):
            qm = quantize(fm, qparams=qp, samples=CALIB, num_samples=len(CALIB), batch_size=16, epochs=1)
            ak = convert(qm)
    except Exception as e:
        print(f"  convert FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
        return
    print("  akida layers:", ", ".join(sorted({str(l.parameters.layer_type).split('.')[-1] for l in ak.layers})))
    path = Path(os.environ.get("TEMP", "/tmp")) / "v2probe.fbz"
    ak.save(str(path))
    devices = {"AKD1000": akida.AKD1000} if version == AkidaVersion.v1 else V2_DEVICES
    for dname, dev in devices.items():
        m = akida.Model(str(path))
        try:
            m.map(dev(), hw_only=True, mode=akida.MapMode.Minimal)
            kb = sum(len(s.program) for s in m.sequences) / 1024
            passes, peak, used = mapping_stats(m)
            print(f"  {dname:>8}: OK   {passes} pass(es), {peak} NPs in busiest pass, {used} of "
                  f"{len(dev().mesh.nps)} NPs used, {len(m.sequences)} sequence, {kb:.0f} KB program")
        except Exception as e:
            print(f"  {dname:>8}: no   ({' '.join(str(e).split())[:220]})")


if __name__ == "__main__":
    only = sys.argv[1:]
    for c in CANDIDATES:
        if not only or any(o in c[0] for o in only):
            try:
                probe(*c)
            except Exception:
                traceback.print_exc()
