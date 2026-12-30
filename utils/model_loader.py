"""Load trusted local weights once. Never deserialize a user-supplied model."""

import os

import numpy as np
from PIL import Image

from config import ARTIFACTS, FOODS, ROOT
from scripts.fetch import verify
from utils.image_preprocessor import preprocess

PROMPTS_SHA = "cab79372c9793d4526fa32392426668c908c4f30f6123c3b84e07aa99ff82181"
OTHER_START = len(FOODS)
NONFOOD_START = OTHER_START + 11


def probabilities(values, size):
    scores = np.asarray(values, dtype=np.float32)
    if (
        scores.shape != (size,)
        or not np.isfinite(scores).all()
        or scores.min() < 0
        or not np.isclose(scores.sum(), 1, atol=1e-4)
    ):
        raise ValueError("Invalid probability vector")
    return scores


def load(key):
    name, digest = ARTIFACTS[key]
    path = ROOT / name
    verify(path, digest)
    if key == "clip":
        import onnxruntime as ort

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        path_text = ROOT / "data/prompts.npy"
        verify(path_text, PROMPTS_SHA)
        vocabulary = np.load(path_text, allow_pickle=False)
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

        def predict(image):
            (vector,) = session.run(["image_embeds"], {"pixel_values": preprocess(image, key)})
            logits = vocabulary @ (vector[0] / np.linalg.norm(vector[0])) * 100
            exp = np.exp(logits - logits.max())
            return probabilities(exp / exp.sum(), 61)
    else:
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
        import tensorflow as tf

        model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
        if model.input_shape != (None, 256, 256, 3) or model.output_shape != (None, len(FOODS)):
            raise ValueError("Unexpected model signature")

        @tf.function(input_signature=[tf.TensorSpec((1, 256, 256, 3), tf.float32)])
        def forward(x):
            return model(x, training=False)

        def predict(image):
            return probabilities(forward(preprocess(image, key)).numpy()[0], len(FOODS))

    predict(Image.new("RGB", (256, 256)))
    return predict
