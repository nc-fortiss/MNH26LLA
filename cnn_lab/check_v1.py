"""Check a float Keras model against the Akida v1 rules, without akida/cnn2snn installed.

    python -m cnn_lab.check_v1 --arch simple
    python -m cnn_lab.check_v1 --arch ambitious --kw n_ctx=6 ctx_kernel=5
    python -m cnn_lab.check_v1 --demo-illegal        # see what failures look like

This only catches what can be seen in the Keras graph (layer types, activations, kernel/stride/padding,
straight chain, head). It does NOT replace the real conversion + mapping check, which also depends on
the trained weights (e.g. the "act_step" error) and on how many NPs the model needs.
Rules: reference_pipeline/explore/akida_v1_constraints.md, sections 1 and 4.
"""
import argparse
import ast
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import numpy as np
import tf_keras as keras
from tf_keras import layers

CONVS = ("Conv2D", "SeparableConv2D")
ALLOWED = {"InputLayer", "Rescaling", "BatchNormalization", "ReLU", "MaxPooling2D", *CONVS}


def _kind(layer) -> str:
    return type(layer).__name__


def receptive_field(model: keras.Model) -> int:
    """Input pixels one output cell sees, for a straight chain of convs / max-pools."""
    r, jump = 1, 1
    for l in model.layers:
        if _kind(l) in CONVS or _kind(l) == "MaxPooling2D":
            k = l.kernel_size[0] if _kind(l) in CONVS else l.pool_size[0]
            r, jump = r + (k - 1) * jump, jump * l.strides[0]
    return r


def check(model: keras.Model) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors break conversion or mapping; warnings are risky."""
    err, warn = [], []
    L = model.layers

    # --- input ------------------------------------------------------------------------
    if len(model.inputs) != 1 or len(model.outputs) != 1:
        err.append("model must have exactly one input and one output")
    inp = model.inputs[0]
    _, h, w, c = inp.shape
    if inp.dtype != "uint8":
        err.append(f"input dtype is {inp.dtype}, must be uint8 (the chip takes 8-bit pixels)")
    if h is None or h > 256:
        err.append(f"input height {h} > 256 (v1 input-layer limit)")
    if c not in (1, 3):
        err.append(f"input has {c} channels, v1 allows 1 or 3")
    if len(L) < 2 or _kind(L[1]) != "Rescaling":
        err.append("the first layer after Input must be Rescaling(1/255)")
    elif not (np.isclose(float(L[1].scale), 1 / 255) and float(L[1].offset) == 0):
        warn.append(f"Rescaling(scale={L[1].scale}, offset={L[1].offset}); the pipeline expects 1/255, 0")

    # --- every layer ------------------------------------------------------------------
    conv_idx = [i for i, l in enumerate(L) if _kind(l) in CONVS]
    if not conv_idx:
        err.append("no convolution layers")
        return err, warn
    first, last = conv_idx[0], conv_idx[-1]
    if _kind(L[first]) != "Conv2D":
        err.append(f"{L[first].name}: the first conv must be a normal Conv2D (Akida's input layer)")
    if last != len(L) - 1:
        err.append(f"the model must end with a conv; found {[l.name for l in L[last + 1:]]} after "
                   f"{L[last].name} (no BN / ReLU / pooling after the head)")

    for i, l in enumerate(L):
        k, nxt = _kind(l), (L[i + 1] if i + 1 < len(L) else None)
        if k not in ALLOWED:
            hint = " (use the fused SeparableConv2D)" if k == "DepthwiseConv2D" else ""
            err.append(f"{l.name}: {k} is not allowed in this lab's v1 chain{hint}")
            continue
        if isinstance(l.input, (list, tuple)) and k != "InputLayer":
            err.append(f"{l.name}: takes several inputs (Add/Concatenate/skip); v1 needs a straight chain")
        if len(l._outbound_nodes) > 1:
            err.append(f"{l.name}: its output feeds {len(l._outbound_nodes)} layers (a branch/skip); "
                       f"v1 needs a straight chain")

        if k in CONVS:
            ks, st = tuple(l.kernel_size), tuple(l.strides)
            tag = "input conv" if i == first else k
            if l.activation.__name__ != "linear":
                err.append(f"{l.name}: activation='{l.activation.__name__}' inside the conv; leave it "
                           f"linear and add a separate ReLU(6) layer (or nothing, for the head)")
            if ks[0] != ks[1] or st[0] != st[1]:
                err.append(f"{l.name}: kernel {ks} / strides {st} must be square")
            if tuple(l.dilation_rate) != (1, 1):
                err.append(f"{l.name}: dilated convs are not supported on v1")
            if getattr(l, "groups", 1) != 1:
                err.append(f"{l.name}: grouped convs are not supported on v1")
            if k == "SeparableConv2D" and l.depth_multiplier != 1:
                err.append(f"{l.name}: depth_multiplier must be 1")
            sizes = (1, 3, 5, 7) if (k == "Conv2D" and i != first) else (3, 5, 7)
            if ks[0] not in sizes:
                err.append(f"{l.name}: {ks[0]}x{ks[0]} kernel not allowed for a {tag} (allowed {sizes})")
            if i == first:
                if st[0] not in (1, 2, 3):
                    err.append(f"{l.name}: input conv stride must be 1, 2 or 3")
            else:
                if st[0] not in (1, 2):
                    err.append(f"{l.name}: stride must be 1 or 2")
                if st[0] == 2 and ks[0] != 3:
                    err.append(f"{l.name}: stride 2 is only allowed with 3x3 kernels "
                               f"(converts fine, then fails at mapping)")
                if l.padding != "same":
                    err.append(f"{l.name}: padding must be 'same' after the input layer")
            if i != last:                                           # hidden conv: [BN] -> ReLU(6)
                j = i + 1 + (nxt is not None and _kind(nxt) == "BatchNormalization")
                if j >= len(L) or _kind(L[j]) != "ReLU":
                    err.append(f"{l.name}: a hidden conv must be followed by [BatchNorm ->] ReLU(6)")
                if l.use_bias and nxt is not None and _kind(nxt) == "BatchNormalization":
                    warn.append(f"{l.name}: use_bias=True before BatchNorm is redundant (BN has its own shift)")
            else:                                                   # head
                if l.filters != 1:
                    warn.append(f"{l.name}: the head has {l.filters} filters, expected 1 (one logit per cell)")
                c_in = l.input.shape[-1]
                if c_in > 128:
                    warn.append(f"{l.name}: head is fed by {c_in} channels; >128 risks the 'act_step' "
                                f"mapping failure, add a narrower block before it")

        elif k == "BatchNormalization":
            if _kind(L[i - 1]) not in CONVS:
                err.append(f"{l.name}: BatchNorm must come directly after a conv (it gets folded into it)")
        elif k == "ReLU":
            if l.max_value is None:
                err.append(f"{l.name}: unbounded ReLU; use ReLU(max_value=6)")
            elif float(l.max_value) != 6.0:
                warn.append(f"{l.name}: ReLU max_value={float(l.max_value)}; the pipeline uses 6")
            if float(l.negative_slope) != 0 or float(l.threshold) != 0:
                err.append(f"{l.name}: leaky/thresholded ReLU is not supported on v1")
        elif k == "MaxPooling2D":
            if tuple(l.pool_size) != (2, 2) or l.padding != "same":
                err.append(f"{l.name}: use MaxPool2D(2, padding='same')")
            if nxt is None or _kind(nxt) not in CONVS:
                err.append(f"{l.name}: max-pooling must be followed by a conv")

        if k in CONVS and i != last:                                # NP budget hints (section 5)
            _, hh, _, ch = l.output_shape
            if hh >= 32 and ch > 256:
                warn.append(f"{l.name}: {ch} channels at {hh}x{hh}; wide high-res layers run out of NPs")

    # --- output -----------------------------------------------------------------------
    if tuple(model.output_shape[1:]) != (16, 16, 1):
        err.append(f"output shape {model.output_shape[1:]}, must be (16, 16, 1) "
                   f"(256 -> 16 needs exactly four stride-2 steps)")
    return err, warn


def report(model: keras.Model) -> bool:
    """Print the check, the receptive field and a forward-pass shape test. True if legal."""
    err, warn = check(model)
    print(f"\n== {model.name}: {model.count_params():,} params | receptive field {receptive_field(model)} px "
          f"| output {model.output_shape}")
    for e in err:
        print("  ERROR  ", e)
    for w in warn:
        print("  warning", w)
    if not err:
        y = model(np.zeros((1, *model.input_shape[1:]), np.uint8), training=False)
        print(f"  forward pass: uint8 {(1, *model.input_shape[1:])} -> {y.dtype.name} {tuple(y.shape)}")
        print("  OK: passes every Akida v1 rule this checker knows")
    return not err


def illegal_demo() -> keras.Model:
    """A model that breaks several rules on purpose."""
    inp = keras.Input((256, 256, 1), dtype="uint8")
    x = layers.Rescaling(1 / 255.0)(inp)
    x = layers.Conv2D(16, 3, strides=2, padding="same", activation="relu")(x)   # unbounded ReLU inside
    y = layers.Conv2D(16, 3, padding="same")(x)
    y = layers.ReLU()(y)                                                         # unbounded
    x = layers.Add()([x, y])                                                     # skip connection
    x = layers.Conv2D(32, 5, strides=2, padding="same")(x)                       # 5x5 stride 2
    x = layers.ReLU(6.0)(x)
    x = layers.Conv2D(1, 1, activation="sigmoid")(x)                             # activation on head
    return keras.Model(inp, x, name="illegal_demo")


def _parse_kw(items):
    return {k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in items or [])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", nargs="*", default=None, help="simple / medium / ambitious (default: all)")
    p.add_argument("--kw", nargs="*", help="builder arguments, e.g. n_ctx=6 ctx_kernel=5")
    p.add_argument("--demo-illegal", action="store_true")
    a = p.parse_args()
    if a.demo_illegal:
        report(illegal_demo())
        return
    from .models import ARCHS
    ok = True
    for name in a.arch or ARCHS:
        try:
            model = ARCHS[name](**_parse_kw(a.kw))
        except NotImplementedError as e:
            print(f"\n== {name}: not written yet ({e})")
            ok = False
            continue
        ok &= report(model)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
