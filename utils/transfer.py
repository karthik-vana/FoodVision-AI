"""Shared image encoder and a lightweight food classifier trained on frozen features."""

import numpy as np

from config import ARTIFACTS, FOODS, ROOT, SIGLIP_VISION
from scripts.fetch import verify
from utils.image_preprocessor import preprocess

HEAD_SHA = "55143b6a4387c11a1e02db92e87613dc7b1650d1ea66cdf3e01b7815ac9f104f"
PLUS_SHA = "1871b3f30c95823249742d2c632ae2b590587358aa3e3458ea69fa5cd8408243"
SIG_TEXT_SHA = "5c182f4b24ea748eca6fe0b8287f4a7b2579451464671ed98de48dbeec722856"
HEAD = ROOT / "data/foodvision.npy"


def encoder(key="clip"):
    import onnxruntime as ort

    name, digest = SIGLIP_VISION if key == "siglip" else ARTIFACTS[key]
    output = "pooler_output" if key == "siglip" else "image_embeds"
    verify(ROOT / name, digest)
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ROOT / name), options, providers=["CPUExecutionProvider"])

    def embed(image):
        (vector,) = session.run([output], {"pixel_values": preprocess(image, key)})
        return vector[0] / np.linalg.norm(vector[0])

    return embed


def matrix_file(path, digest, shape):
    verify(path, digest)
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != shape or not np.isfinite(matrix).all():
        raise ValueError("Invalid classifier weights")
    return matrix


def weights():
    return matrix_file(HEAD, HEAD_SHA, (len(FOODS), 513))


def plus_weights():
    return (
        matrix_file(ROOT / "data/plus.npy", PLUS_SHA, (len(FOODS), 1281)),
        matrix_file(ROOT / "data/siglip-prompts.npy", SIG_TEXT_SHA, (61, 768)),
    )


def fusion_scores(clip, siglip, head, clip_prompts, siglip_prompts):
    # Both encoders vote on whether the photo shows a supported food.
    gate = softmax((clip_prompts @ clip + siglip_prompts @ siglip) * 50)
    scores = classify(head, np.concatenate([clip, siglip]), gate)
    return scores, gate


def softmax(logits):
    values = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def classify(matrix, vector, gate):
    # Only reallocate the original mass assigned to the 34 supported classes.
    output = gate.copy()
    logits = matrix[:, :-1] @ vector + matrix[:, -1]
    output[: len(FOODS)] = softmax(logits) * gate[: len(FOODS)].sum()
    return output
