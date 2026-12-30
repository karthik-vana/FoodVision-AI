"""Shared image encoder and a lightweight food classifier trained on frozen features."""

import numpy as np

from config import ARTIFACTS, FOODS, ROOT
from scripts.fetch import verify
from utils.image_preprocessor import preprocess

HEAD_SHA = "55143b6a4387c11a1e02db92e87613dc7b1650d1ea66cdf3e01b7815ac9f104f"
HEAD = ROOT / "data/foodvision.npy"


def encoder():
    import onnxruntime as ort

    name, digest = ARTIFACTS["clip"]
    verify(ROOT / name, digest)
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ROOT / name), options, providers=["CPUExecutionProvider"])

    def embed(image):
        (vector,) = session.run(["image_embeds"], {"pixel_values": preprocess(image, "clip")})
        return vector[0] / np.linalg.norm(vector[0])

    return embed


def weights():
    verify(HEAD, HEAD_SHA)
    matrix = np.load(HEAD, allow_pickle=False)
    if matrix.shape != (len(FOODS), 513) or not np.isfinite(matrix).all():
        raise ValueError("Invalid classifier weights")
    return matrix


def softmax(logits):
    values = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def classify(matrix, vector, gate):
    # Only reallocate the original mass assigned to the 34 supported classes.
    output = gate.copy()
    logits = matrix[:, :-1] @ vector + matrix[:, -1]
    output[: len(FOODS)] = softmax(logits) * gate[: len(FOODS)].sum()
    return output
