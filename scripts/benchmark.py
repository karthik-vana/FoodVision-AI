"""Run one model per process. The frozen manifest contains no training or UI samples."""

import argparse
import hashlib
import json
import resource
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from config import ARTIFACTS, FOODS, ROOT
from utils.model_loader import load


def dataset(folder):
    rows = json.loads((ROOT / "docs/evaluation.json").read_text())
    seen = set()
    folder.mkdir(parents=True, exist_ok=True)
    for row in rows:
        sha = row["sha256"]
        if sha in seen or row["captured"] <= "2026-03-03":
            raise ValueError("Duplicate or pre-release sample")
        seen.add(sha)
        path = folder / (sha + ".jpg")
        if not path.exists():
            request = urllib.request.Request(
                row["url"],
                headers={
                    "User-Agent": "FoodVisionEvaluation/1.0 (https://github.com/karthik-vana/FoodVision-AI)"
                },
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                path.write_bytes(response.read())
            time.sleep(1)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected bytes for {row['source']}")
        yield row["label"], path


def evaluate(truth, scores):
    # Closed-set comparison: condition all models on the same 34 classes.
    y = np.asarray(truth)
    p = np.asarray(scores)[:, : len(FOODS)].astype(float)
    p /= p.sum(axis=1, keepdims=True)
    top = p.argmax(axis=1)
    acc = top == y
    conf = p.max(axis=1)
    ece = 0
    for i in range(10):
        mask = np.minimum((conf * 10).astype(int), 9) == i
        if mask.any():
            ece += mask.mean() * abs(acc[mask].mean() - conf[mask].mean())
    f1 = [
        2 * ((top == k) & (y == k)).sum() / ((top == k).sum() + (y == k).sum())
        for k in np.unique(y)
    ]
    return {
        "samples": len(truth),
        "classes": len(f1),
        "correct": int(acc.sum()),
        "accuracy": float(acc.mean()),
        "macro_f1": float(np.mean(f1)),
        "ece": float(ece),
        "brier": float(np.mean(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1))),
    }


def run(key, folder):
    files = list(dataset(folder))
    start = time.perf_counter()
    model = load(key, original=True)
    startup = time.perf_counter() - start
    truth, scores, elapsed, predictions = [], [], [], []
    for label, path in files:
        if label == "nonfood" and key != "clip":
            continue
        with Image.open(path) as source:
            image = source.convert("RGB")
        start = time.perf_counter()
        result = model(image)
        elapsed.append((time.perf_counter() - start) * 1000)
        if label != "nonfood":
            truth.append(FOODS.index(label))
            scores.append(result)
        predictions.append([label, int(result.argmax()), round(float(result.max()), 4)])
    summary = dict(
        model=key,
        **evaluate(truth, scores),
        load_warmup_s=startup,
        median_ms=float(np.median(elapsed[: len(truth)])),
        p95_ms=float(np.percentile(elapsed[: len(truth)], 95)),
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    print(json.dumps({**summary, "open_set_predictions": predictions}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[*ARTIFACTS, "foodvision"])
    parser.add_argument("--images", type=Path, default=ROOT / ".cache/evaluation")
    args = parser.parse_args()
    run(args.model, args.images)
