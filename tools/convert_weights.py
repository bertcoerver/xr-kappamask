"""KappaZeta's Keras weights for KappaMask, as the ONNX files xr-kappamask runs.

    git clone https://github.com/kappazeta/km_predict
    pip install -e ".[convert]"                      # TensorFlow 2.15: Python 3.11 or older
    python tools/convert_weights.py km_predict

The network is built by km_predict's own code, its weights are fetched from
where km_predict fetches them, and the export is checked against Keras on a
random sub-tile. Output: `l2a_deeplabv3plus.onnx` and `l1c_deeplabv3plus.onnx`
where `xr_kappamask.weights_path` looks, or in the folder given second.
"""

import os
import sys
import types
import urllib.request
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import onnxruntime
import tensorflow as tf
import tf2onnx

import xr_kappamask as xk

SOURCE = "http://kappamask.s3-website.eu-central-1.amazonaws.com/model_weights/2022-09-13"     # km_predict's default

km_predict = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else xk.weights_path("L2A").parent
out.mkdir(parents=True, exist_ok=True)

# model.py imports two scikit-learn metrics that only training uses.
sys.modules["sklearn"] = types.ModuleType("sklearn")
sys.modules["sklearn.metrics"] = types.SimpleNamespace(confusion_matrix=None, multilabel_confusion_matrix=None)
sys.path.insert(0, str(km_predict))
from architectures import ARCH_MAP  # noqa: E402

for level, spec in xk.LEVELS.items():
    name = f"{level.lower()}_deeplabv3plus"
    keras_weights = out / f"{name}.hdf5"
    if not keras_weights.exists():
        urllib.request.urlretrieve(f"{SOURCE}/{name}.hdf5", keras_weights)

    # The network finds two of its layers by Keras' running layer numbers, which start over here.
    tf.keras.backend.clear_session()
    network = ARCH_MAP["DeepLabv3Plus"]()
    network.set_batch_size(1)
    network.construct(xk.core.TILE, xk.core.TILE, len(spec["bands"]), len(xk.CLASSES))
    network.model.load_weights(keras_weights)

    shape = (None, xk.core.TILE, xk.core.TILE, len(spec["bands"]))
    tf2onnx.convert.from_keras(network.model, input_signature=(tf.TensorSpec(shape, tf.float32, name="bands"),),
                               opset=17, output_path=str(out / f"{name}.onnx"))

    x = np.random.default_rng(0).random((1,) + shape[1:], dtype=np.float32)
    session = onnxruntime.InferenceSession(str(out / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    exported = session.run(None, {"bands": x})[0]
    keras = network.model.predict(x, verbose=0)
    same = (exported.argmax(-1) == keras.argmax(-1)).mean()
    print(f"{level}: {out / (name + '.onnx')}  largest difference {np.abs(exported - keras).max():.1e}, "
          f"same class in {same:.4%} of the pixels")
