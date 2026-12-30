"""Forensic comparison only. Reproduce the old web endpoint's RGB / 255 path."""

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from config import ARTIFACTS, FOODS, ROOT
from scripts.benchmark import dataset, evaluate
from scripts.fetch import verify


def main(folder):
    os.environ.update(
        TF_ENABLE_ONEDNN_OPTS="0", TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="1"
    )
    import tensorflow as tf

    from utils.image_preprocessor import preprocess

    path, sha = ARTIFACTS["resnet"]
    verify(ROOT / path, sha)
    model = tf.keras.models.load_model(ROOT / path, compile=False, safe_mode=True)
    truth, scores = [], []
    for label, path in dataset(folder):
        if label == "nonfood":
            continue
        with Image.open(path) as source:
            image = source.convert("RGB")
        x = np.asarray(image.resize((256, 256)), np.float32)[None] / 255.0
        raw = np.asarray(image.resize((256, 256), Image.Resampling.NEAREST), np.float32)
        expected = tf.keras.applications.resnet50.preprocess_input(raw.copy())
        np.testing.assert_allclose(preprocess(image, "resnet")[0], expected, atol=1e-5)
        scores.append(model(x, training=False).numpy()[0])
        truth.append(FOODS.index(label))
    print(evaluate(truth, scores))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
