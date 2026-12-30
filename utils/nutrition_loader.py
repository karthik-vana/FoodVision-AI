"""The model index, public slug, source record and thumbnail must agree."""

import json
import math

from config import FOODS, LABELS, ROOT


def catalog():
    data = json.loads((ROOT / "data/nutrition.json").read_text())
    if len(set(FOODS)) != 34 or set(FOODS) != set(data):
        raise ValueError("Nutrition keys do not match model classes")
    for key, label in zip(FOODS, LABELS, strict=True):
        values = data[key]["per_100g"]
        if (
            not {"calories_kcal", "carbs_g", "protein_g", "fat_g"} <= values.keys()
            or not all(math.isfinite(v) and v >= 0 for v in values.values())
            or sum(i["grams"] for i in data[key]["ingredients"]) != 100
        ):
            raise ValueError(f"Invalid nutrition for {key}")
        data[key]["name"] = key.replace("_", " ").title()
        data[key]["photo"] = f"/static/images/classes/{label}.jpg"
    return data
