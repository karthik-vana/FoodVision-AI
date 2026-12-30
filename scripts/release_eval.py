"""Reproduce the release metrics. No training data is read here."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from config import CNN_DIGESTS, FOODS, REFITS, ROOT
from scripts.benchmark import evaluate
from scripts.fetch import verify
from scripts.train import vectors
from utils.cnn_features import cnn_features
from utils.image_preprocessor import decode
from utils.model_loader import PROMPTS_SHA, CompactCNN
from utils.predictor import rank
from utils.transfer import (
    classify,
    encoder,
    fusion_scores,
    matrix_file,
    plus_weights,
    softmax,
    weights,
)


def records(name):
    if name == "gallery":
        return [
            {"label": k, "photo": f"static/gallery/{k}/{i}.webp"}
            for k in FOODS
            for i in range(1, 11)
        ]
    return json.loads((ROOT / "docs" / (name + ".json")).read_text())


def extract(name, rows, folder):
    if name == "gallery":
        output = {}
        for key in ("clip", "siglip"):
            model = encoder(key)
            items = []
            for row in rows:
                with decode((ROOT / row["photo"]).read_bytes(), "meal.webp", "image/webp") as photo:
                    items.append(model(photo))
            output[key] = np.stack(items)
        return output
    output = {k: vectors(rows, folder, k) for k in ("clip", "siglip")}
    for key in CNN_DIGESTS:
        model = CompactCNN(key)
        items = []
        for row in rows:
            path = folder / (row["sha256"] + ".jpg")
            verify(path, row["sha256"])
            with Image.open(path) as photo:
                items.append(
                    np.concatenate(model.outputs(ImageOps.exif_transpose(photo).convert("RGB")))
                )
        output[key] = np.stack(items)
    return output


def predictions(data):
    n = len(FOODS)
    prompts = matrix_file(ROOT / "data/prompts.npy", PROMPTS_SHA, (61, 512))
    head = weights()
    plus, sig_prompts = plus_weights()
    new = {
        k: matrix_file(ROOT / "data" / (k + ".npy"), digest, (n, d + 2 * n + 1))
        for k, (origin, d, digest) in REFITS.items()
        if origin in data
    }
    for i, (x, y) in enumerate(zip(data["clip"], data["siglip"], strict=True)):
        gate = softmax(prompts @ x * 100)
        runs = {
            "plus": fusion_scores(x, y, plus, prompts, sig_prompts),
            "foodvision": (classify(head, x, gate), gate),
            "clip": (gate, gate),
        }
        for key in CNN_DIGESTS:
            if key in data:
                runs[key] = (data[key][i, :n], gate)
        for key, m in new.items():
            original = data[REFITS[key][0]][i]
            feats = cnn_features(original[:n], original[n:])
            runs[key] = (softmax(m[:, :-1] @ feats + m[:, -1]), gate)
        yield runs


def score(rows, runs):
    result = {}
    for key in runs[0]:
        truth, scores = [], []
        counts = Counter()
        controls = Counter()
        for row, items in zip(rows, runs, strict=True):
            label = row["label"]
            s, gate = items[key]
            pred = rank(s, gate)
            choices = [r["food"] for r in pred["alternatives"]]
            if label == "nonfood":
                controls[pred["decision"]] += 1
                continue
            truth.append(FOODS.index(label))
            scores.append(s)
            counts[pred["decision"]] += 1
            counts["displayed_correct"] += int(label in choices[:1])
            counts["displayed_top_five"] += int(label in choices)
            counts["wrong_strong_match"] += int(
                pred["decision"] == "match" and label not in choices[:1]
            )
        result[key] = {
            **evaluate(truth, scores),
            "screened_foods": dict(counts),
            "nonfood_controls": dict(controls),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / ".cache/images")
    args = parser.parse_args()
    result = {}
    for name in ["holdout", "evaluation", "gallery"]:
        rows = records(name)
        result[name] = score(rows, list(predictions(extract(name, rows, args.images))))
    print(json.dumps(result, indent=2))
