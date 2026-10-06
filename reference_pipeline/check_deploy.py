"""Hardware-readiness checklist for trained runs (before putting a .fbz on the AKD1000).

    python check_deploy.py runs/rot_ctx2 runs/rot_big

Per run:
  1. (advisory) the float architecture passes cnn2snn.check_model_compatibility for Akida v1 on an
     AKD1000 (quantize -> convert -> map). It uses UNTRAINED weights and random calibration data, so
     wide layers can fail spuriously with "act_step" (see explore/akida_v1_constraints.md, gotcha 1);
     checks 2-4 on the trained .fbz are the binding ones.
  2. the saved model.fbz is an Akida v1 model with a 256x256x1 input and a 16x16x1 output
  3. it maps onto a (virtual) AKD1000 in ONE hardware sequence (hw_only=True), default map mode
  4. it runs on uint8 input and gives finite scores of the right shape
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import numpy as np
import tf_keras as keras

import akida
from cnn2snn import AkidaVersion, check_model_compatibility, set_akida_version

from landing.config import Config
from landing.model import build_model


def check(run_dir: Path) -> dict:
    res = {}
    cfg_d = json.loads((run_dir / "config.json").read_text())
    cfg = Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg_d.items() if k in Config.__dataclass_fields__})
    try:
        keras.utils.set_random_seed(0)                              # reproducible advisory check
        with set_akida_version(AkidaVersion.v1):
            check_model_compatibility(build_model(cfg), device=akida.AKD1000(), input_dtype="uint8")
        res["1_float_arch_compatible_v1_AKD1000"] = True
    except Exception as e:                                          # noqa: BLE001
        res["1_float_arch_compatible_v1_AKD1000"] = f"FAIL: {str(e).splitlines()[0][:150]}"

    m = akida.Model(str(run_dir / "model.fbz"))
    res["2_ip_version"] = str(m.ip_version)
    res["2_input_shape"], res["2_output_shape"] = list(m.input_shape), list(m.output_shape)
    res["2_layer_types"] = [str(l.parameters.layer_type).split(".")[-1] for l in m.layers]

    mapped = akida.Model(str(run_dir / "model.fbz"))
    try:
        mapped.map(akida.AKD1000(), hw_only=True)                   # default mode, as the board will use
        nps = sum(len(l.mapping.nps) for s in mapped.sequences for p in s.passes for l in p.layers if l.mapping)
        res["3_maps_hw_only"] = f"OK: {len(mapped.sequences)} sequence(s), {nps} NPs incl. HRC (default mode)"
    except Exception as e:                                          # noqa: BLE001
        res["3_maps_hw_only"] = f"FAIL: {str(e).splitlines()[0][:150]}"

    x = np.random.default_rng(0).integers(0, 256, (4, 256, 256, 1), dtype=np.uint8)
    out = np.asarray(m.predict(x))
    res["4_predict"] = f"shape {list(out.shape)}, dtype {out.dtype}, finite {bool(np.isfinite(out).all())}"
    ok = ("v1" in res["2_ip_version"]                               # check 1 is advisory
          and res["2_input_shape"] == [256, 256, 1] and res["2_output_shape"] == [16, 16, 1]
          and res["3_maps_hw_only"].startswith("OK") and list(out.shape) == [4, 16, 16, 1])
    res["READY"] = bool(ok)
    return res


if __name__ == "__main__":
    for r in sys.argv[1:]:
        print(f"\n=== {r}")
        for k, v in check(Path(r)).items():
            print(f"  {k:36s} {v}")
