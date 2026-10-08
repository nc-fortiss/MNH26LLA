"""Small helpers around the Akida toolchain (QuantizeML -> CNN2SNN -> akida), v1 only.

Everything that targets the chip goes through here, so the Akida-1.0 settings
(version context, 8/4/4 bits, per-tensor activations, uint8 input) live in ONE place.
"""
import inspect
from contextlib import contextmanager

import numpy as np


def get_keras():
    """MetaTF uses Keras 2 (tf_keras) when installed; fall back to tf.keras."""
    try:
        import tf_keras as keras
    except ImportError:
        from tensorflow import keras
    return keras


@contextmanager
def akida_v1():
    """Quantize/convert for Akida 1.0 (default would be 2.0)."""
    from cnn2snn import AkidaVersion, set_akida_version
    with set_akida_version(AkidaVersion.v1):
        yield


def v1_qparams():
    """8-bit first-layer weights, 4-bit weights/activations, per-tensor activations
    (mandatory for 1.0). Only passes the arguments this quantizeml version knows."""
    from quantizeml.models import QuantizationParams
    want = dict(input_weight_bits=8, weight_bits=4, activation_bits=4,
                per_tensor_activations=True, input_dtype="uint8")
    known = inspect.signature(QuantizationParams).parameters
    return QuantizationParams(**{k: v for k, v in want.items() if k in known})


def ptq(model, calib_uint8):
    """Post-training quantization. calib_uint8: (N, 256, 256, 1) uint8, the SAME
    preprocessing as training and the chip."""
    from quantizeml.models import quantize
    assert calib_uint8.dtype == np.uint8, "calibration samples must be uint8"
    with akida_v1():
        return quantize(model, qparams=v1_qparams(), samples=calib_uint8,
                        num_samples=len(calib_uint8), batch_size=32)


def to_akida(qmodel):
    from cnn2snn import convert
    with akida_v1():
        return convert(qmodel)


def check_compat(model):
    """Returns None if OK, else the error text."""
    from cnn2snn import check_model_compatibility
    try:
        with akida_v1():
            check_model_compatibility(model, input_dtype="uint8")
        return None
    except Exception as e:  # noqa: BLE001 -- we want the message, whatever it is
        return f"{type(e).__name__}: {e}"


def akida_predict(ak_model, x_uint8, batch=64):
    """Run the akida model in software. Must be an UNMAPPED model (after map(),
    inference needs a physical board -- see RESULTS.md section 5)."""
    out = [ak_model.predict(np.ascontiguousarray(x_uint8[i:i + batch])) for i in range(0, len(x_uint8), batch)]
    out = np.concatenate(out).astype(np.float32)
    return out.reshape(len(x_uint8), 16, 16)


def map_and_count_nps(fbz_path):
    """Load a FRESH copy from disk, map it onto a virtual AKD1000 (one pass, hw_only)
    and count the neural processors (NPs) it uses. AKD1000 has 78."""
    import akida
    m = akida.Model(str(fbz_path))
    m.map(akida.AKD1000(), hw_only=True)
    nps = 0
    try:
        for layer in m.layers:
            if layer.mapping is not None:
                nps += len(layer.mapping.nps)
    except AttributeError:
        nps = None  # API differs; the summary below still shows it
    m.summary()
    return nps
