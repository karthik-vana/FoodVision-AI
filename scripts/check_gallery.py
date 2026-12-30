"""Exercise all shipped WebP examples with the actual decoder, weights and decision policy."""

import json
from collections import Counter

from config import FOODS, ROOT
from utils.image_preprocessor import decode
from utils.model_loader import load
from utils.predictor import rank


def check():
    model = load("foodvision")
    results = {"clip": Counter(), "foodvision": Counter()}
    for key in FOODS:
        for n in range(1, 11):
            data = (ROOT / "static/gallery" / key / f"{n}.webp").read_bytes()
            with decode(data, "meal.webp", "image/webp") as image:
                trained, general = model.both(image)
            for model_key, scores in [("clip", general), ("foodvision", trained)]:
                result = rank(scores, general)
                choices = [row["food"] for row in result["alternatives"]]
                counts = results[model_key]
                counts["photos"] += 1
                counts[result["decision"]] += 1
                counts["top_one"] += int(key in choices[:1])
                counts["in_five"] += int(key in choices)
                counts["wrong_automatic"] += int(
                    result["decision"] == "match" and key not in choices[:1]
                )
    return results


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
