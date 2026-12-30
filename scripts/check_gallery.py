"""Run the three CLIP-based choices against every shipped library example."""

import json

from scripts.release_eval import extract, predictions, records, score


def check():
    rows = records("gallery")
    data = extract("gallery", rows, None)
    return score(rows, list(predictions(data)))


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
