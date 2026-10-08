"""Export a run's FLOAT model to ONNX, for the GPU baseline on the Jetson (TensorRT).

    python analysis/export_onnx.py runs/big_relight_gen          -> runs/big_relight_gen/model_float.onnx

The GPU runs the network as it was before 4-bit quantization (float.weights.h5, the natural way
to deploy it on a GPU; TensorRT then uses FP16 or INT8). Same architecture as the chip's model;
the input is float32 0..255 instead of uint8 (TensorRT handles uint8 inputs poorly), the
Rescaling(1/255) stays inside the network. Checks the ONNX model against Keras and scores it on val.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["TF_USE_LEGACY_KERAS"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import tensorflow as tf  # noqa: E402
import tf2onnx  # noqa: E402
import tf_keras as keras  # noqa: E402

from landing import data  # noqa: E402
from landing.config import Config  # noqa: E402
from landing.metrics import scores  # noqa: E402
from landing.model import build_model  # noqa: E402

run = Path(sys.argv[1])
cfg = json.loads((run / "config.json").read_text())
c = Config(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items() if k in Config.__dataclass_fields__})
model = build_model(c)
model.load_weights(str(run / "float.weights.h5"))

conf = model.get_config()                                           # same network, float32 input
conf["layers"][0]["config"]["dtype"] = "float32"
fmodel = keras.Model.from_config(conf)
fmodel.set_weights(model.get_weights())

out = run / "model_float.onnx"
spec = [tf.TensorSpec([None, 256, 256, 1], tf.float32, name="image")]
tf2onnx.convert.from_keras(fmodel, input_signature=spec, opset=13, output_path=str(out))
print("saved", out, f"{out.stat().st_size / 1e6:.1f} MB")

val = data.load("val")
sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
name = sess.get_inputs()[0].name
k = model.predict(val["x"][:32], verbose=0)
o = sess.run(None, {name: val["x"][:32].astype(np.float32)})[0]
print(f"ONNX vs Keras on 32 crops: max abs diff {np.abs(k - o).max():.2e}")
logits = np.concatenate([sess.run(None, {name: val["x"][s:s + 64].astype(np.float32)})[0] for s in range(0, len(val["x"]), 64)])
print("ONNX float model on val:", scores(logits, val["y"], val["valid"]))
