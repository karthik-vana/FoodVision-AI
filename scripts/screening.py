"""Measure the actual decision policy, including abstentions, on the same frozen set."""

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from config import ROOT
from scripts.benchmark import dataset
from utils.model_loader import load
from utils.predictor import rank


def summarize(folder):
    predict = load("clip")
    groups = {}
    for label, path in dataset(folder):
        with Image.open(path) as source:
            scores = predict(source.convert("RGB"))
        result = rank(scores, scores)
        group = "nonfood" if label == "nonfood" else "food"
        counts = groups.setdefault(group, {}).setdefault(result["decision"], Counter())
        counts["samples"] += 1
        if group == "food":
            options = [r["food"] for r in result["alternatives"]]
            counts["top_one"] += int(label in options[:1])
            counts["top_five"] += int(label in options)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / ".cache/evaluation")
    print(json.dumps(summarize(parser.parse_args().images), indent=2, sort_keys=True))
