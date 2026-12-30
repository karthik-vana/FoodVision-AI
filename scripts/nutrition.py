"""Build per-100 g estimates from the USDA SR Legacy April 2018 CSV release."""

import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

SOURCE = "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip"
SHA256 = "b80817294b8850530aaedf2e515c02593b1824f763a0ff356e5c2081643e6fd0"
FIELDS = {
    "1008": "calories_kcal",
    "1003": "protein_g",
    "1005": "carbs_g",
    "1004": "fat_g",
    "1079": "fiber_g",
    "2000": "sugar_g",
    "1087": "calcium_mg",
    "1089": "iron_mg",
    "1092": "potassium_mg",
    "1106": "vitamin_a_ug_rae",
    "1162": "vitamin_c_mg",
}

# Edible grams of the prepared item or representative components per 100 g.
# Mixtures are explicit portion assumptions, not USDA analyses of these dishes.
RECIPES = {
    "apple_pie": {175012: 100},
    "baked_potato": {170093: 100},
    "burger": {170694: 100},
    "butter_naan": {171845: 95, 173410: 5},
    "chai": {173227: 54, 171265: 40, 169655: 6},
    "chapati": {171844: 100},
    "cheesecake": {172711: 100},
    "chicken_curry": {171477: 45, 170457: 20, 170000: 12, 171284: 15, 172336: 5, 173647: 3},
    "chole_bhature": {173757: 40, 171845: 35, 170457: 10, 170000: 7, 172336: 8},
    "crispy_chicken": {170718: 100},
    "dal_makhani": {172427: 55, 170457: 15, 170859: 10, 173410: 5, 173647: 15},
    "dhokla": {174288: 35, 171284: 12, 173647: 46, 172336: 4, 169655: 3},
    "donut": {172758: 100},
    "fried_rice": {167668: 100},
    "fries": {170698: 100},
    "hot_dog": {174614: 55, 172796: 45},
    "ice_cream": {167575: 100},
    "idli": {168882: 65, 172427: 25, 173647: 10},
    "jalebi": {168936: 36, 169655: 34, 172336: 15, 173647: 15},
    "kaathi_rolls": {171844: 40, 171477: 32, 172185: 10, 170000: 8, 170427: 6, 172336: 4},
    "kadai_paneer": {172223: 45, 170427: 15, 170457: 22, 170000: 12, 172336: 6},
    "kulfi": {171265: 50, 170859: 28, 169655: 17, 170567: 5},
    "masala_dosa": {169714: 22, 172427: 12, 170440: 32, 170000: 7, 172336: 6, 173647: 21},
    "momos": {168936: 24, 171477: 28, 169975: 18, 170000: 8, 173647: 20, 172336: 2},
    "omelette": {172185: 100},
    "paani_puri": {168936: 17, 170440: 20, 173757: 13, 172336: 7, 169997: 3, 173647: 40},
    "pakode": {174288: 28, 170000: 30, 170440: 15, 172336: 14, 173647: 13},
    "pav_bhaji": {172796: 35, 170440: 22, 170457: 15, 170420: 12, 170000: 10, 173410: 6},
    "pizza": {173292: 100},
    "samosa": {168936: 25, 170440: 40, 170420: 12, 172336: 12, 173647: 11},
    "sandwich": {170309: 100},
    "sushi": {168882: 61, 175167: 30, 171705: 7, 169655: 2},
    "taco": {170689: 100},
    "taquito": {169771: 100},
}


def build(path):
    with open(path, "rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected USDA archive. Review provenance before changing the pin.")
    ids = {str(key): {} for recipe in RECIPES.values() for key in recipe}
    with zipfile.ZipFile(path) as archive:

        def rows(name):
            key = next(n for n in archive.namelist() if n.endswith("/" + name + ".csv"))
            with archive.open(key) as stream:
                yield from csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))

        names = {r["fdc_id"]: r["description"] for r in rows("food") if r["fdc_id"] in ids}
        for r in rows("food_nutrient"):
            key, field = r["fdc_id"], r["nutrient_id"]
            if key in ids and field in FIELDS and r["amount"]:
                ids[key][field] = float(r["amount"])

    data = {}
    for food, weights in RECIPES.items():
        if sum(weights.values()) != 100:
            raise ValueError(food)
        ingredients = [{"fdc_id": k, "name": names[str(k)], "grams": g} for k, g in weights.items()]
        values = {}
        for field, name in FIELDS.items():
            # Never substitute zero for missing source values.
            if all(field in ids[str(k)] for k in weights):
                values[name] = round(
                    sum(ids[str(k)][field] * g for k, g in weights.items()) / 100, 3
                )
        data[food] = {"per_100g": values, "ingredients": ingredients}
    return data


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "data/nutrition.json"
    content = json.dumps(build(sys.argv[1]), indent=2, ensure_ascii=False) + "\n"
    if "--check" in sys.argv:
        if target.read_text() != content:
            sys.exit("Nutrition data differs from USDA rebuild")
    else:
        target.write_text(content)
