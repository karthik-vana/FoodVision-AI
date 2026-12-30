"""Retrain the final decision layer on frozen CNN outputs. No gallery or test labels."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from config import CNN_DIGESTS, FOODS, ROOT
from scripts.fetch import verify
from scripts.train import ridge
from scripts.train_plus import combine, training_rows
from utils.cnn_features import cnn_features
from utils.model_loader import CompactCNN

N = len(FOODS)


def fit(images, rows):
    y = np.array([FOODS.index(row["label"]) for row in rows])
    groups = np.array(
        [int(hashlib.sha256(row["author"].encode()).hexdigest(), 16) % 5 for row in rows]
    )
    if len(y) != len(images) or np.min(np.bincount(y, minlength=N)) < 3:
        raise ValueError("Missing training examples")
    x = cnn_features(images[:, :N], images[:, N:]).astype(float)
    # Separate score scales for pooled activations, probability features and
    # the original log probabilities, learned using out-of-fold predictions.
    q = x.shape[1]
    base = np.zeros((N, q + 1))
    base[:, q - N : q] = np.eye(N)
    estimators = [base]
    logits = [x[:, -N:]]
    for start, end in [(0, q - 2 * N), (q - 2 * N, q - N)]:
        block = x[:, start:end]
        for strength in [0.01, 0.2]:
            out = np.zeros((len(y), N))
            for fold in range(5):
                valid = groups == fold
                reg = ridge(block[~valid], y[~valid], strength)
                out[valid] = block[valid] @ reg[:, :-1].T + reg[:, -1]
            reg = ridge(block, y, strength)
            current = np.zeros_like(base)
            current[:, start:end] = reg[:, :-1]
            current[:, -1] = reg[:, -1]
            estimators.append(current)
            logits.append(out)
    coeff = combine(logits, y)
    oof = np.stack(logits, axis=2) @ coeff
    print(
        "Author-grouped selection",
        int((oof.argmax(1) == y).sum()),
        "/",
        len(y),
        "original",
        int((images[:, :N].argmax(1) == y).sum()),
        "weights",
        coeff.tolist(),
    )
    return np.array(
        sum(k * mat for k, mat in zip(coeff, estimators, strict=True)), dtype=np.float32
    )


def extract(key, rows, folder):
    model = CompactCNN(key)
    vectors = []
    for row in rows:
        path = folder / (row["sha256"] + ".jpg")
        verify(path, row["sha256"])
        with Image.open(path) as photo:
            probs, pooled = model.outputs(ImageOps.exif_transpose(photo).convert("RGB"))
        vectors.append(np.concatenate([probs, pooled]))
    return np.stack(vectors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=CNN_DIGESTS)
    parser.add_argument("--images", type=Path, default=ROOT / ".cache/images")
    args = parser.parse_args()
    rows = training_rows()
    head = fit(extract(args.model, rows, args.images), rows)
    path = ROOT / ".cache" / (args.model + ".npy")
    path.parent.mkdir(exist_ok=True)
    np.save(path, head, allow_pickle=False)
    print("SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
