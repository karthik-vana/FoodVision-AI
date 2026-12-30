"""Fit an image/text ensemble using only author-grouped training folds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from config import FOODS, ROOT
from scripts.train import ridge, vectors
from utils.transfer import softmax

# Commons regenerated these thumbnails. Do not silently train on replacement bytes.
EXCLUDED = {
    "5856a0c3eaae5d3b560dcb9139cbe7721647cab9e842089ccac8a6336acf57f5",
    "e5eb48b1da54f58dfceaaed0d58923e96a67e1f41c547f731acc033b8f1730cc",
}


def training_rows():
    records = json.loads((ROOT / "docs/training.json").read_text())
    return [row for row in records if row["sha256"] not in EXCLUDED]


def combine(logits, truth):
    """Fit nonnegative model weights using class-balanced cross-entropy."""
    # Standardize each expert's score spread to condition the small Newton solve.
    x = np.stack(logits, axis=2)
    std = x.std(axis=1).mean(axis=0)
    x = x / std
    sample = 1 / np.bincount(truth)[truth]
    sample /= sample.sum()
    targets = np.eye(len(FOODS))[truth]
    beta = np.full(len(std), 0.5)
    reg = 0.005

    def loss(b):
        p = softmax(x @ b)
        return -sample @ np.log(p[np.arange(len(truth)), truth]) + reg * np.dot(b, b) / 2

    for _ in range(30):
        p = softmax(x @ beta)
        mu = (p[:, :, None] * x).sum(1)
        grad = sample @ (mu - (targets[:, :, None] * x).sum(1)) + reg * beta
        free = (beta > 0) | (grad < 0)
        if not free.any() or np.max(np.abs(grad[free])) < 1e-7:
            break
        z = x - mu[:, None, :]
        h = np.einsum("nk,nki,nkj->ij", sample[:, None] * p, z, z) + reg * np.eye(len(std))
        step = np.zeros_like(beta)
        step[free] = np.linalg.solve(h[free][:, free], grad[free])
        for i in range(20):
            candidate = np.maximum(0, beta - step * (0.5**i))
            if loss(candidate) < loss(beta):
                beta = candidate
                break
        else:
            break
    return beta / std


def fit(clip, sig, rows):
    n = len(FOODS)
    y = np.array([FOODS.index(row["label"]) for row in rows])
    if len(rows) != len(clip) or len(rows) != len(sig) or min(np.bincount(y, minlength=n)) < 3:
        raise ValueError("Training manifest and examples disagree")
    groups = np.array(
        [int(hashlib.sha256(row["author"].encode()).hexdigest(), 16) % 5 for row in rows]
    )
    blocks, logits = [], []
    for x, prompt in [(clip, "prompts"), (sig, "siglip-prompts")]:
        prior = np.load(ROOT / f"data/{prompt}.npy", allow_pickle=False)[:n].astype(float)
        blocks.append(np.column_stack([prior, np.zeros(n)]))
        logits.append(x @ prior.T)
        # Blend both a lightly and a strongly regularized visual classifier.
        for penalty in [0.03, 0.5]:
            pred = np.zeros((len(y), n))
            for g in range(5):
                test = groups == g
                model = ridge(x[~test], y[~test], penalty)
                pred[test] = x[test] @ model[:, :-1].T + model[:, -1]
            logits.append(pred)
            blocks.append(ridge(x, y, penalty))
    coeff = combine(logits, y)
    scores = np.stack(logits, axis=2) @ coeff
    print(
        json.dumps(
            {
                "training": len(rows),
                "coefficients": coeff.tolist(),
                "grouped_selection_accuracy": float((scores.argmax(1) == y).mean()),
            },
            indent=2,
        )
    )
    a = sum(k * m for k, m in zip(coeff[:3], blocks[:3], strict=True))
    b = sum(k * m for k, m in zip(coeff[3:], blocks[3:], strict=True))
    return np.column_stack([a[:, :-1], b[:, :-1], a[:, -1] + b[:, -1]]).astype(np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / ".cache/images")
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/plus.npy")
    args = parser.parse_args()
    rows = training_rows()
    head = fit(vectors(rows, args.images), vectors(rows, args.images, "siglip"), rows)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.save(args.output, head, allow_pickle=False)
    print("SHA256", hashlib.sha256(args.output.read_bytes()).hexdigest())
