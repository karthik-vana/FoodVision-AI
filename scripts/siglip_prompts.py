"""Generate fixed SigLIP 2 text features offline. No gallery or test examples are read."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from config import FOODS, ROOT, SIGLIP
from scripts.fetch import download
from scripts.prompts import DESCRIPTIONS, NONFOOD, OTHER, normalize

NAMES = {
    **DESCRIPTIONS,
    "butter_naan": "butter naan, an Indian tandoor flatbread with blistered brown spots and butter",
    "sandwich": "a sandwich made with slices of bread and filling",
    "pakode": "pakora or pakode, Indian gram flour vegetable fritters",
    "kulfi": "Indian kulfi, traditional frozen milk dessert served on a stick or sliced",
    "samosa": "samosa, an Indian triangular fried pastry with a savory filling",
    "taquito": "Mexican taquitos, tightly rolled fried corn tortillas",
    "chicken_curry": "chicken curry in spiced gravy",
    "kaathi_rolls": "Indian kathi rolls, stuffed paratha street food wraps",
    "baked_potato": "a baked jacket potato with toppings",
    "sushi": "Japanese sushi, nigiri or maki rolls",
}


def build(folder):
    tokenizer, model = folder / "tokenizer.json", folder / "text_model_int8.onnx"
    download(
        SIGLIP + tokenizer.name,
        tokenizer,
        "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    )
    download(
        SIGLIP + "onnx/" + model.name,
        model,
        "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400",
    )
    tok = Tokenizer.from_file(str(tokenizer))
    tok.enable_padding(length=64, pad_id=0, pad_token="<pad>")
    tok.enable_truncation(max_length=64)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    ort.disable_telemetry_events()
    net = ort.InferenceSession(str(model), opt, providers=["CPUExecutionProvider"])
    print([(v.name, v.shape) for v in net.get_inputs() + net.get_outputs()], flush=True)

    def text_vector(text):
        encoded = tok.encode(text.lower())
        fields = {
            "input_ids": np.int64([encoded.ids]),
            "attention_mask": np.int64([encoded.attention_mask]),
        }
        values = net.run(None, {v.name: fields[v.name] for v in net.get_inputs()})
        return normalize(next(a for a in values if a.ndim == 2))[0]

    vectors = []
    for key in [*FOODS, *OTHER, *NONFOOD]:
        food = key.replace("_", " ")
        name = NAMES.get(key, food)
        texts = [f"a photo of a {food}.", f"a close up photo of {name}.", f"{name}"]
        vectors.append(normalize(np.mean([text_vector(t) for t in texts], axis=0)))
    matrix = np.stack(vectors)
    assert matrix.shape == (61, 768) and np.isfinite(matrix).all()
    np.save(ROOT / "data/siglip-prompts.npy", matrix, allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / ".cache/siglip")
    build(parser.parse_args().folder)
