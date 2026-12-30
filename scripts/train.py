"""Fit a food classifier without accessing gallery or held-out labels during fitting."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from config import FOODS, ROOT
from utils.transfer import encoder, softmax

K = len(FOODS)


def vectors(rows, folder, key="clip"):
    folder.mkdir(exist_ok=True, parents=True)
    embed = None
    values = []
    for row in rows:
        path = folder / (row["sha256"] + ".jpg")
        if not path.exists():
            req = urllib.request.Request(
                row["url"],
                headers={
                    "User-Agent": "FoodVisionClassifier/1.0 (https://github.com/karthik-vana/FoodVision-AI)"
                },
            )
            with urllib.request.urlopen(req, timeout=45) as response:
                content = response.read(2**20)
            if hashlib.sha256(content).hexdigest() != row["sha256"]:
                raise ValueError(f"Unexpected image at {row['source']}")
            path.write_bytes(content)
            time.sleep(1)
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected image at {path}")
        if embed is None:
            embed = encoder(key)
        with Image.open(path) as photo:
            values.append(embed(ImageOps.exif_transpose(photo).convert("RGB")))
    return np.stack(values)


def ridge(x, y, penalty):
    """Class-balanced regularized least squares, with an unpenalized intercept."""
    w = 1 / np.bincount(y, minlength=K)[y]
    center = np.average(x, axis=0, weights=w)
    feats = x - center
    cov = (feats.T * w) @ feats
    coeff = np.linalg.solve(cov + penalty * np.eye(cov.shape[0]), (feats.T * w) @ np.eye(K)[y])
    return np.column_stack((coeff.T, -center @ coeff))


def fit(x, rows):
    # Use only out-of-fold training predictions to pick ridge strength, scale and blend.
    y = np.array([FOODS.index(r["label"]) for r in rows])
    if min(np.bincount(y, minlength=K)) < 3:
        raise ValueError("Insufficient training examples per class")
    groups = np.array([int(hashlib.sha256(r["author"].encode()).hexdigest(), 16) % 5 for r in rows])
    p = np.load(ROOT / "data/prompts.npy", allow_pickle=False)[:K].astype(float) * 100
    baseline = x @ p.T
    w = 1 / np.bincount(y)[y]
    best = None
    for penalty in [0.01, 0.05, 0.2, 1.0]:
        predicted = np.zeros_like(baseline)
        for g in range(5):
            mask = groups == g
            m = ridge(x[~mask], y[~mask], penalty)
            predicted[mask] = x[mask] @ m[:, :-1].T + m[:, -1]
        # Estimate a single score scale from the held-back folds.
        scale = baseline.std(axis=1).mean() / predicted.std(axis=1).mean()
        for alpha in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
            logits = baseline + alpha * scale * predicted
            for temp in [0.8, 1.0, 1.2, 1.5, 1.8, 2.2, 2.8, 3.5]:
                probs = softmax(logits / temp)
                loss = -np.average(np.log(probs[np.arange(len(y)), y]), weights=w)
                if best is None or loss < best[0]:
                    best = (
                        loss,
                        penalty,
                        alpha * scale,
                        temp,
                        float((logits.argmax(1) == y).mean()),
                    )
    loss, penalty, weight, temp, acc = best
    matrix = ridge(x, y, penalty) * weight
    matrix[:, :-1] += p
    print(
        json.dumps(
            {
                "images": len(rows),
                "classes": K,
                "penalty": penalty,
                "visual_weight": weight,
                "temperature": temp,
                "grouped_validation_loss": loss,
                "grouped_validation_accuracy": acc,
            },
            indent=2,
        )
    )
    return (matrix / temp).astype(np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / ".cache/training")
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/foodvision.npy")
    args = parser.parse_args()
    training = json.loads((ROOT / "docs/training.json").read_text())
    head = fit(vectors(training, args.images), training)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.save(args.output, head, allow_pickle=False)
    print("SHA256", hashlib.sha256(args.output.read_bytes()).hexdigest())
