"""Softmax confidence is relative to this vocabulary. Flag weak matches while retaining the first prediction."""

import logging

import numpy as np

from config import FOODS, MODEL_NAMES
from utils.model_loader import NONFOOD_START, load

log = logging.getLogger(__name__)


def rank(scores, screening):
    winner = int(screening.argmax())
    if winner >= NONFOOD_START:
        return {"decision": "nonfood", "alternatives": []}
    # A mixed plate can win a generic screen label. Abstain when the supported
    # dishes together have less than one fifth of the score.
    if winner >= len(FOODS) and float(screening[: len(FOODS)].sum()) < 0.2:
        return {"decision": "unsupported", "alternatives": []}
    order = np.argsort(-scores[: len(FOODS)])[:5]
    first, second = order[:2]
    uncertain = (
        float(scores[first]) < 0.80
        or scores[first] - scores[second] < 0.15
        or winner != first
        or screening[winner] < 0.50
    )
    return {
        "decision": "uncertain" if uncertain else "match",
        "alternatives": [
            {"food": FOODS[n], "confidence": round(float(scores[n]), 5)} for n in order
        ],
    }


class Predictor:
    def __init__(self, enabled):
        self.models = {}
        # Always screen uploads, including when an optional legacy classifier is selected.
        for key in dict.fromkeys(["clip", *enabled]):
            if key not in MODEL_NAMES:
                raise ValueError("Unknown model in configuration")
            try:
                self.models[key] = load(key, self.models.get("clip"))
            except Exception as exc:  # noqa: BLE001 - framework-specific load failures must preserve manual lookup
                log.error("Model unavailable key=%s reason=%s", key, type(exc).__name__)
                if key == "clip":
                    break

    def predict(self, image, key):
        if key in ("foodvision", "plus"):
            scores, gate = self.models[key].both(image)
            return rank(scores, gate)
        gate = self.models["clip"](image)
        if key == "clip" or gate.argmax() >= NONFOOD_START:
            return rank(gate, gate)
        scores = self.models[key](image)
        return rank(scores, gate)
