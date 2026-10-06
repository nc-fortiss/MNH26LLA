"""Quantize -> convert -> map -> run, all targeting Akida v1 (AKD1000)."""
from pathlib import Path

import numpy as np

import akida
from cnn2snn import AkidaVersion, convert, set_akida_version
from quantizeml.models import QuantizationParams, quantize

# Akida v1 quantization rules: 8-bit first-layer weights, 4-bit everything else,
# one activation scale per layer (per-tensor) -- see explore/akida_v1_constraints.md section 4.
QPARAMS_V1 = QuantizationParams(input_weight_bits=8, weight_bits=4, activation_bits=4,
                                per_tensor_activations=True)


def quantize_v1(float_model, calib_x: np.ndarray, batch_size: int = 32):
    """Post-training quantization; calib_x are real uint8 crops (sets the activation ranges)."""
    with set_akida_version(AkidaVersion.v1):
        return quantize(float_model, qparams=QPARAMS_V1, samples=calib_x,
                        num_samples=len(calib_x), batch_size=batch_size, epochs=1)


def convert_v1(qmodel) -> akida.Model:
    with set_akida_version(AkidaVersion.v1):
        return convert(qmodel)


def hardware_report(fbz: Path) -> dict:
    """Map a fresh copy onto a virtual AKD1000 in both map modes. hw_only=True makes it fail
    loudly if the model does not fit in one hardware sequence or uses an illegal layer."""
    rep = {}
    for mode in (akida.MapMode.Minimal, akida.MapMode.AllNps):
        m = akida.Model(str(fbz))                                   # fresh: a mapped model can't run in software
        m.map(akida.AKD1000(), hw_only=True, mode=mode)
        nps = sum(len(l.mapping.nps) for s in m.sequences for p in s.passes for l in p.layers if l.mapping)
        rep[mode.name] = {"nps_incl_hrc": nps, "sequences": len(m.sequences),
                          "program_kb": round(sum(len(s.program) for s in m.sequences) / 1024, 1)}
    return rep


def akida_predict(fbz: Path, x: np.ndarray, batch_size: int = 64) -> np.ndarray:
    """Bit-accurate software simulation of the chip (no board needed). Returns float logits."""
    m = akida.Model(str(fbz))
    return np.concatenate([np.asarray(m.predict(x[s:s + batch_size]), np.float32)
                           for s in range(0, len(x), batch_size)])
