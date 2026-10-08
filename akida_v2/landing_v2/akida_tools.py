"""Quantize -> convert -> (optionally) map, targeting Akida v2. Running the model needs no device:
akida.Model.predict is the bit-accurate software simulator (landing.akida_tools.akida_predict)."""
from pathlib import Path

import akida
from cnn2snn import AkidaVersion, convert, set_akida_version
from quantizeml.models import QuantizationParams, quantize

from landing.akida_tools import akida_predict  # noqa: F401  (generic: works for v1 and v2 models)

from .config import V2Config

# Virtual IPv2 devices for the optional fit report (no physical v2 board is needed to run models).
DEVICES = {"FourNodesIPv2": akida.FourNodesIPv2, "TwelveNodesIPv2": akida.TwelveNodesIPv2}


def qparams(cfg: V2Config) -> QuantizationParams:
    """8-bit first layer as on v1; the rest 4 or 8 bit. v2 allows one activation scale per
    channel (per-axis), v1 only one per layer."""
    return QuantizationParams(input_weight_bits=8, weight_bits=cfg.weight_bits,
                              activation_bits=cfg.activation_bits, per_tensor_activations=False)


def quantize_v2(float_model, calib_x, cfg: V2Config, batch_size: int = 32):
    with set_akida_version(AkidaVersion.v2):
        return quantize(float_model, qparams=qparams(cfg), samples=calib_x,
                        num_samples=len(calib_x), batch_size=batch_size, epochs=1)


def convert_v2(qmodel) -> akida.Model:
    with set_akida_version(AkidaVersion.v2):
        return convert(qmodel)


def hardware_report(fbz: Path) -> dict:
    """Informational only: does the model map onto a virtual IPv2 device (Minimal mode, hardware
    only)? A model bigger than the device runs in several passes (NPs reprogrammed in between)."""
    rep = {}
    for name, dev in DEVICES.items():
        m = akida.Model(str(fbz))
        try:
            m.map(dev(), hw_only=True, mode=akida.MapMode.Minimal)
            per_pass = [{(n.ident.col, n.ident.row, n.ident.id) for l in p.layers if l.mapping
                         for n in l.mapping.nps} for s in m.sequences for p in s.passes]
            rep[name] = {"fits": True, "sequences": len(m.sequences), "passes": len(per_pass),
                         "nps_busiest_pass": max(map(len, per_pass)), "device_nps": len(dev().mesh.nps),
                         "program_kb": round(sum(len(s.program) for s in m.sequences) / 1024, 1)}
        except Exception as e:                                      # not fatal: the simulator still runs it
            rep[name] = {"fits": False, "error": " ".join(str(e).split())[:300]}
    return rep
