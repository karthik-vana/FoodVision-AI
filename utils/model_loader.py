"""Load trusted local weights once. Never deserialize a user-supplied model."""

import os

import numpy as np
from PIL import Image

from config import ARTIFACTS, FOODS, ROOT
from scripts.fetch import verify
from utils.image_preprocessor import preprocess
from utils.transfer import classify, encoder, softmax, weights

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


class VisionClassifier:
    """Keep one copy of the encoder for both models."""

    def __init__(self, base=None):
        if base is None:
            path = ROOT / "data/prompts.npy"
            verify(path, PROMPTS_SHA)
            self.vocabulary = np.load(path, allow_pickle=False)
            self.embed = encoder()
            self.head = None
        else:
            self.vocabulary = base.vocabulary
            self.embed = base.embed
            self.head = weights()

    def both(self, image):
        vector = self.embed(image)
        gate = probabilities(softmax(self.vocabulary @ vector * 100), 61)
        if self.head is None:
            return gate, gate
        return probabilities(classify(self.head, vector, gate), 61), gate

    def __call__(self, image):
        return self.both(image)[0]


def load(key, base=None):
    if key in ("clip", "foodvision"):
        predict = VisionClassifier((base or VisionClassifier()) if key == "foodvision" else None)
    else:
        name, digest = ARTIFACTS[key]
        path = ROOT / name
        verify(path, digest)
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
