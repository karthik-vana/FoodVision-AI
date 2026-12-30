"""Score both classifiers on the same precomputed features and decision rules."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from config import FOODS, ROOT
from scripts.benchmark import evaluate
from scripts.train import vectors
from utils.predictor import rank
from utils.transfer import classify, softmax, weights


def compare(rows, features):
    vocab = np.load(ROOT / "data/prompts.npy", allow_pickle=False)
    head = weights()
    output = {}
    for model in ["clip", "foodvision"]:
        truth, probabilities, choices = [], [], []
        counts = {}
        for row, vector in zip(rows, features, strict=True):
            key = row["label"]
            gate = softmax(vocab @ vector * 100)
            scores = gate if model == "clip" else classify(head, vector, gate)
            result = rank(scores, gate)
            options = [r["food"] for r in result["alternatives"]]
            decision = result["decision"]
            group = counts.setdefault("nonfood" if key == "nonfood" else "food", {}).setdefault(
                decision, Counter()
            )
            group["n"] += 1
            if key != "nonfood":
                group["correct"] += int(key in options[:1])
                group["in_five"] += int(key in options)
                truth.append(FOODS.index(key))
                probabilities.append(scores)
            choices.append([key, FOODS[int(scores[: len(FOODS)].argmax())], decision])
        output[model] = {
            **evaluate(truth, probabilities),
            "decisions": counts,
            "predictions": choices,
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", choices=["holdout", "evaluation"])
    parser.add_argument("--images", type=Path)
    args = parser.parse_args()
    rows = json.loads((ROOT / "docs" / (args.manifest + ".json")).read_text())
    print(
        json.dumps(
            compare(rows, vectors(rows, args.images or ROOT / ".cache" / args.manifest)), indent=2
        )
    )
