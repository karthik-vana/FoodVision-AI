"""Freeze a fixed zero-shot vocabulary without using evaluation images."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from config import CLIP, FOODS, ROOT
from scripts.fetch import download

# Use known synonyms and descriptions, especially for regional foods.
DESCRIPTIONS = {
    "pakode": "Indian pakora vegetable fritters",
    "kulfi": "Indian kulfi milk ice cream popsicle",
    "dhokla": "yellow Indian dhokla savory sponge cakes",
    "masala_dosa": "Indian masala dosa crispy rolled crepe with chutney",
    "chole_bhature": "Indian chole bhature chickpea curry with puffed fried bread",
    "crispy_chicken": "crispy fried chicken",
    "burger": "hamburger or cheeseburger",
    "chapati": "Indian chapati roti round flatbread",
    "paani_puri": "Indian pani puri golgappa street food",
    "dal_makhani": "Indian dal makhani black lentil curry",
    "fries": "french fries",
    "chai": "a cup of Indian masala chai milk tea",
    "kaathi_rolls": "Indian kathi roll wrap in a flatbread",
    "pav_bhaji": "Indian pav bhaji bread rolls with vegetable curry",
    "momos": "Nepalese momo dumplings",
    "idli": "Indian idli white steamed rice cakes",
    "kadai_paneer": "Indian kadai paneer cubes with bell peppers in curry",
}
OTHER = [
    "salad bowl",
    "fresh fruit",
    "soup",
    "pasta or noodles",
    "plain rice",
    "beverage",
    "grilled fish or steak",
    "raw vegetables",
    "a mixed meal on a tray",
    "cake",
    "other food",
]
NONFOOD = [
    "a person",
    "an animal",
    "a vehicle",
    "a landscape",
    "a tree or plant",
    "a building",
    "an electronic device",
    "clothing",
    "a household object",
    "furniture",
    "a room",
    "a document or text",
    "a screen or screenshot",
    "an abstract drawing",
    "an empty plate",
    "an unrelated non-food object",
]


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def build(folder):
    tokenizer, model = folder / "tokenizer.json", folder / "text_model_quantized.onnx"
    download(
        CLIP + tokenizer.name,
        tokenizer,
        "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    )
    download(
        CLIP + "onnx/" + model.name,
        model,
        "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    )
    tok = Tokenizer.from_file(str(tokenizer))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    ort.disable_telemetry_events()
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def centroid(prompts):
        vectors = []
        for prompt in prompts:
            tokens = np.array([tok.encode(prompt).ids], dtype=np.int64)
            vectors.append(normalize(session.run(None, {"input_ids": tokens})[0])[0])
        return normalize(np.mean(vectors, axis=0))

    rows = []
    for key in FOODS:
        food = key.replace("_", " ")
        name = DESCRIPTIONS.get(key, food)
        rows.append(
            centroid(
                [
                    f"a photo of {food}",
                    f"a photo of {name}, a type of food",
                    f"a close up photo of delicious {name}",
                ]
            )
        )
    for name in OTHER + NONFOOD:
        rows.append(centroid([f"a photo of {name}", f"a close up photo of {name}"]))
    np.save(ROOT / "data/prompts.npy", np.stack(rows), allow_pickle=False)


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1] if len(sys.argv) > 1 else ".cache/clip"))
