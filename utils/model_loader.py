"""Load trusted local weights once. Never deserialize a user-supplied model."""

import hashlib
import os
import urllib.request
from threading import Lock

import numpy as np
from PIL import Image

from config import ARTIFACTS, CNN_DIGESTS, FOODS, REFITS, ROOT
from scripts.fetch import verify
from utils.cnn_features import cnn_features
from utils.image_preprocessor import preprocess
from utils.transfer import (
    classify,
    encoder,
    fusion_scores,
    matrix_file,
    plus_weights,
    softmax,
    weights,
)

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


class FoodVisionPlus(VisionClassifier):
    """Share CLIP, add whole-frame SigLIP 2 features and score each image once."""

    def __init__(self, base):
        self.embed = base.embed
        self.vocabulary = base.vocabulary
        self.head, self.siglip_prompts = plus_weights()
        self.whole_frame = encoder("siglip")

    def both(self, image):
        scores, gate = fusion_scores(
            self.embed(image),
            self.whole_frame(image),
            self.head,
            self.vocabulary,
            self.siglip_prompts,
        )
        return probabilities(scores, 61), probabilities(gate, 61)


class ModelUnavailable(RuntimeError):
    pass


def fetch_cnn(key):
    """First use on Vercel only. The request contains no data from the uploaded photo."""
    digest = CNN_DIGESTS[key]
    base = "https://raw.githubusercontent.com/karthik-vana/FoodVision-AI/41c76621e64a6cf846b15f3315308f36d52ea0b4/data/cnn/"
    try:
        with urllib.request.urlopen(base + key + ".onnx", timeout=20) as response:
            content = response.read(42 * 1024 * 1024)
    except OSError as error:
        raise ModelUnavailable("Model download failed") from error
    if hashlib.sha256(content).hexdigest() != digest:
        raise ModelUnavailable("Invalid model checksum")
    return content


class CompactCNN:
    """Validate on startup. Create each CPU session only on first selection."""

    def __init__(self, key):
        self.key = key
        self.path = ROOT / "data/cnn" / (key + ".onnx")
        self.remote = os.getenv("VERCEL") == "1" and not self.path.is_file()
        if not self.remote:
            verify(self.path, CNN_DIGESTS[key])
        self.lock = Lock()
        self.session = None

    @property
    def pending(self):
        return self.remote and self.session is None

    def outputs(self, image):
        import onnxruntime as ort

        with self.lock:
            if self.session is None:
                settings = ort.SessionOptions()
                settings.intra_op_num_threads = 2
                settings.inter_op_num_threads = 1
                settings.enable_cpu_mem_arena = False
                model = ort.InferenceSession(
                    fetch_cnn(self.key) if self.remote else str(self.path),
                    settings,
                    providers=["CPUExecutionProvider"],
                )
                if model.get_inputs()[0].shape != [1, 3, 256, 256] or model.get_outputs()[
                    0
                ].shape != [1, len(FOODS)]:
                    raise ValueError("Unexpected model signature")
                self.session = model
        pixels = np.ascontiguousarray(preprocess(image, self.key).transpose(0, 3, 1, 2))
        values, pooled = self.session.run(None, {"pixels": pixels})
        return probabilities(values[0], len(FOODS)), pooled[0]

    def __call__(self, image):
        return self.outputs(image)[0]


class RefitCNN:
    """Use the original backbone with an independently trained output layer."""

    def __init__(self, key, model):
        self.model = model
        _, channels, digest = REFITS[key]
        self.head = matrix_file(
            ROOT / "data" / (key + ".npy"), digest, (len(FOODS), channels + 2 * len(FOODS) + 1)
        )

    @property
    def pending(self):
        return self.model.pending

    def __call__(self, image):
        features = cnn_features(*self.model.outputs(image))
        scores = softmax(self.head[:, :-1] @ features + self.head[:, -1])
        return probabilities(scores, len(FOODS))


def load(key, base=None, *, original=False):
    if key in REFITS:
        return RefitCNN(key, base or CompactCNN(REFITS[key][0]))
    if key in CNN_DIGESTS and not original:
        return CompactCNN(key)
    if key == "plus":
        predict = FoodVisionPlus(base or VisionClassifier())
    elif key in ("clip", "foodvision"):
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
