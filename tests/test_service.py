import ast
import hashlib
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from werkzeug.datastructures import MultiDict

from app import app, create_app
from config import FOODS, LABELS, MODEL_NAMES, ROOT, Config
from scripts.benchmark import evaluate
from scripts.fetch import verify
from utils.image_preprocessor import InvalidImage, decode, preprocess
from utils.model_loader import ModelUnavailable, fetch_cnn, probabilities
from utils.nutrition_loader import catalog
from utils.predictor import rank

PIZZA = (ROOT / "static/images/classes/pizza.jpg").read_bytes()


def upload(client, data=PIZZA, name="meal.jpg", kind="image/jpeg", model="clip", **kwargs):
    return client.post(
        "/predict", data={"image": (io.BytesIO(data), name, kind), "model": model}, **kwargs
    )


def encode(image, kind, **options):
    out = io.BytesIO()
    image.save(out, kind, **options)
    return out.getvalue()


class Contract(unittest.TestCase):
    def test_class_order_across_trainers_and_reports(self):
        self.assertEqual(len(set(LABELS)), 34)
        for folder in ["Custom_CNN", "ResNet", "VGG16"]:
            directory = ROOT / folder
            tree = ast.parse(next(directory.glob("*.py")).read_text())
            labels = next(
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.List) and len(node.elts) == 34
            )
            self.assertEqual(ast.literal_eval(labels), list(LABELS))
            report = next(directory.glob("*.txt")).read_text(errors="replace")
            section = report.split("Class                    TP")[1].split("TOTAL")[0]
            self.assertEqual(
                [
                    line.strip().rsplit(maxsplit=4)[0]
                    for line in section.splitlines()
                    if len(line.split()) >= 5 and line.strip()[-1].isdigit()
                ],
                list(LABELS),
            )

    def test_classes_nutrition_and_serving_basis(self):
        data = catalog()
        self.assertEqual(set(FOODS), set(data))
        for item in data.values():
            self.assertTrue((ROOT / item["photo"].lstrip("/")).is_file())
            self.assertEqual(sum(row["grams"] for row in item["ingredients"]), 100)
            self.assertGreater(item["per_100g"]["calories_kcal"], 0)
        self.assertGreater(data["chicken_curry"]["per_100g"]["protein_g"], 10)
        self.assertGreater(data["kaathi_rolls"]["per_100g"]["protein_g"], 10)

    def test_gallery_and_data_splits(self):
        seen = set()
        pixels = set()
        for key in FOODS:
            base = ROOT / "static/gallery" / key
            credits = json.loads((base / "index.json").read_text())
            self.assertEqual(len(credits), 10)
            for number, row in enumerate(credits, 1):
                path = base / f"{number}.webp"
                with Image.open(path) as photo:
                    self.assertEqual(photo.format, "WEBP")
                    photo.verify()
                pixels.add(hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertTrue(row["license"])
                self.assertTrue(
                    row["source"].startswith("https://commons.wikimedia.org/wiki/File:")
                )
                self.assertNotIn(row["source"], seen)
                seen.add(row["source"])
        self.assertEqual(len(pixels), 340)
        digests = set()
        for name in ["training", "holdout", "evaluation"]:
            rows = json.loads((ROOT / "docs" / f"{name}.json").read_text())
            if name != "evaluation":
                self.assertEqual(set(FOODS), {r["label"] for r in rows})
            for row in rows:
                self.assertNotIn(row["sha256"], digests)
                self.assertNotIn(row["source"], seen)
                digests.add(row["sha256"])
                seen.add(row["source"])

    def test_preprocessing(self):
        photo = Image.new("RGB", (85, 111), (10, 80, 230))
        for key in ["custom_cnn", "vgg16", "resnet", "clip"]:
            tensor = preprocess(photo, key)
            self.assertEqual(tensor.dtype, np.float32)
            if key == "clip":
                self.assertEqual(tensor.shape, (1, 3, 224, 224))
                continue
            expected = (
                [126.061, -36.779, -113.68] if key == "resnet" else np.array([10, 80, 230]) / 255
            )
            self.assertEqual(tensor.shape, (1, 256, 256, 3))
            np.testing.assert_allclose(tensor[0, 0, 0], expected, atol=1e-5)

    def test_corrupt_artifact_and_invalid_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "weights")
            path.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                verify(path, hashlib.sha256(b"known").hexdigest())
        for bad in [[np.nan, 0], [1], [-1, 2], [0.4, 0.4]]:
            with self.assertRaises(ValueError):
                probabilities(bad, 2)

    def test_pinned_remote_models(self):
        with patch("utils.model_loader.urllib.request.urlopen") as request:
            reader = request.return_value.__enter__.return_value
            reader.read.return_value = b"corrupt"
            with self.assertRaises(ModelUnavailable):
                fetch_cnn("custom_cnn")
            reader.read.return_value = (ROOT / "data/cnn/custom_cnn.onnx").read_bytes()
            self.assertEqual(fetch_cnn("custom_cnn"), reader.read.return_value)
            request.side_effect = TimeoutError()
            with self.assertRaises(ModelUnavailable):
                fetch_cnn("resnet")

    def test_screening_and_uncertainty(self):
        for k, decision in [(0, "match"), (34, "unsupported"), (45, "nonfood")]:
            scores = np.eye(61)[k]
            result = rank(scores, scores)
            self.assertEqual(result["decision"], decision)
            self.assertEqual(len(result["alternatives"]), 5 if not k else 0)
        # Empty plate can win among individual screen labels on a real dish.
        split = np.zeros(61)
        split[:4] = 0.18
        split[59] = 0.28
        self.assertEqual(rank(split, split)["decision"], "uncertain")
        near_tie = np.array([0.53, 0.47] + [0.0] * 59)
        self.assertEqual(rank(near_tie, near_tie)["decision"], "uncertain")

    def test_manifest_is_distinct(self):
        records = json.loads((ROOT / "docs/evaluation.json").read_text())
        self.assertEqual(len(records), len({row["sha256"] for row in records}))
        self.assertTrue(all(row["license"] and row["captured"] > "2026-03-03" for row in records))
        for img in (ROOT / "static/images/classes").glob("*.jpg"):
            self.assertNotIn(
                hashlib.sha256(img.read_bytes()).hexdigest(), {r["sha256"] for r in records}
            )
        self.assertEqual(evaluate([0, 1], [[1, 0], [0, 1]])["ece"], 0)


class Service(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_pages_and_headers(self):
        for route in ["/", "/home", "/about", "/api/foods", "/api/status", "/ready", "/health"]:
            response = self.client.get(route)
            self.assertEqual(response.status_code, 200, route)
            self.assertIn("default-src 'self'", response.headers["Content-Security-Policy"])
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(self.client.get("/metrics").status_code, 404)

    def test_real_model_and_no_echo(self):
        result = upload(self.client)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json["decision"], "match")
        self.assertEqual(result.json["alternatives"][0]["food"], "pizza")
        self.assertEqual(len(result.json["alternatives"]), 5)
        self.assertLess(len(result.data), 1024)
        self.assertNotIn(b"image", result.data)
        self.assertEqual(result.headers["Cache-Control"], "no-store")

    def test_shared_encoder_and_model_choice(self):
        engine = app.extensions["engine"]
        self.assertIs(engine.models["clip"].embed, engine.models["foodvision"].embed)
        self.assertIn("foodvision", self.client.get("/api/foods").json["models"])
        self.assertIs(engine.models["clip"].embed, engine.models["plus"].embed)
        self.assertIs(engine.models["resnet"], engine.models["resnet_refit"].model)
        for key in ["clip", "foodvision", "plus"]:
            result = upload(self.client, model=key)
            self.assertEqual(result.json["model"], key)
            self.assertEqual(result.json["alternatives"][0]["food"], "pizza")
            self.assertEqual(result.json["decision"], "match")

    def test_every_model_returns_a_sorted_prediction(self):
        catalog = self.client.get("/api/foods").json
        self.assertEqual(set(catalog["models"]), set(MODEL_NAMES))
        for key in catalog["models"]:
            with self.subTest(model=key):
                response = upload(self.client, model=key)
                self.assertEqual(response.status_code, 200)
                result = response.json
                self.assertEqual(result["model"], key)
                self.assertIn(result["decision"], ["match", "uncertain"])
                choices = result["alternatives"]
                self.assertEqual(len(choices), 5)
                self.assertEqual(len({item["food"] for item in choices}), 5)
                scores = [item["confidence"] for item in choices]
                self.assertEqual(sorted(scores, reverse=True), scores)
                self.assertTrue(all(0 <= value <= 1 for value in scores))

    def test_thumbnails_use_deployable_paths(self):
        for key, food in self.client.get("/api/foods").json["foods"].items():
            self.assertEqual(food["photo"], f"/static/images/classes/{key}.jpg")
            with self.client.get(food["photo"]) as response:
                self.assertEqual(response.status_code, 200)
                with Image.open(io.BytesIO(response.data)) as img:
                    img.verify()

    def test_gallery_labels(self):
        # Product examples are smoke checks, separate from the evaluation manifest.
        for food in ["masala_dosa", "sushi", "burger", "fried_rice", "cheesecake"]:
            with self.subTest(food=food):
                image = (ROOT / "static/images/classes" / f"{food}.jpg").read_bytes()
                response = upload(self.client, image)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["alternatives"][0]["food"], food)

    def test_unavailable_model_and_safe_errors(self):
        with patch("utils.predictor.load", side_effect=FileNotFoundError("private path")):
            broken = create_app().test_client()
        self.assertEqual(broken.get("/health").status_code, 200)
        self.assertEqual(broken.get("/ready").status_code, 503)
        self.assertEqual(upload(broken).status_code, 503)
        self.assertEqual(len(broken.get("/api/foods").json["foods"]), 34)
        with patch.object(
            app.extensions["engine"], "predict", side_effect=RuntimeError("private path")
        ):
            response = upload(self.client)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(b"private", response.data)

    def test_upload_validation(self):
        self.assertEqual(upload(self.client, b"").status_code, 400)
        self.assertEqual(upload(self.client, b"not a photo").status_code, 422)
        self.assertEqual(upload(self.client, PIZZA[:800]).status_code, 422)
        self.assertEqual(upload(self.client, name="spoof.png", kind="image/png").status_code, 422)
        self.assertEqual(upload(self.client, name="meal.html").status_code, 422)
        self.assertEqual(upload(self.client, kind="text/html").status_code, 422)
        self.assertEqual(upload(self.client, model="../other").status_code, 400)
        self.assertEqual(
            upload(self.client, headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403
        )
        self.assertEqual(self.client.post("/predict", data="bad").status_code, 415)
        dup = MultiDict(
            [("image", (io.BytesIO(PIZZA), "one.jpg")), ("image", (io.BytesIO(PIZZA), "two.jpg"))]
        )
        self.assertEqual(self.client.post("/predict", data=dup).status_code, 400)
        self.assertEqual(upload(self.client, b"x" * (Config.MAX_IMAGE_BYTES + 1)).status_code, 413)
        self.assertEqual(
            upload(self.client, b"x" * (Config.MAX_CONTENT_LENGTH + 1)).status_code, 413
        )

    def test_formats_limits_animation_and_orientation(self):
        pic = Image.new("RGB", (100, 80))
        for kind in ["PNG", "JPEG", "BMP", "WEBP"]:
            self.assertEqual(
                decode(encode(pic, kind), "x." + kind, "image/" + kind.lower()).size, (100, 80)
            )
        exif = Image.Exif()
        exif[274] = 6
        self.assertEqual(
            decode(encode(pic, "JPEG", exif=exif), "x.jpg", "image/jpeg").size, (80, 100)
        )
        invalid = [
            encode(pic, "TIFF"),
            encode(Image.new("RGB", (63, 80)), "PNG"),
            encode(Image.new("1", (5000, 4000)), "PNG"),
            encode(pic, "PNG", save_all=True, append_images=[Image.new("RGB", pic.size, "red")]),
        ]
        for data in invalid:
            with self.assertRaises(InvalidImage):
                decode(data, "fake.png", "image/png")

    def test_rate_limit_and_protected_metrics(self):
        class Locked(Config):
            RATE_PER_MINUTE = 1
            METRICS_TOKEN = "test-value"

        client = create_app(Locked, predictor=app.extensions["engine"]).test_client()
        self.assertEqual(upload(client, b"x").status_code, 422)
        self.assertEqual(
            upload(client, b"x", headers={"X-Forwarded-For": "192.0.2.1"}).status_code, 429
        )
        stats = client.get("/metrics", headers={"Authorization": "Bearer test-value"}).json
        self.assertEqual(stats["counts"], {"http_422": 1, "http_429": 1})
        self.assertIn("p95", stats["latency_ms"])
        self.assertGreater(stats["rss_bytes"], 0)

    def test_redis_failure_and_no_image_retention(self):
        class Cached(Config):
            REDIS_URL = "redis://localhost:6379/0"
            CACHE_KEY = "k" * 32

        service = create_app(Cached, predictor=app.extensions["engine"])
        cache = service.extensions["cache"]
        store = {}
        cache.client = Mock()
        cache.client.get.side_effect = store.get
        cache.client.setex.side_effect = lambda key, ttl, payload: store.update({key: payload})
        client = service.test_client()
        self.assertFalse(upload(client).json["cached"])
        self.assertTrue(upload(client).json["cached"])
        payload = next(iter(store.values()))
        self.assertLess(len(payload), 1024)
        self.assertNotIn(PIZZA[:32], payload)
        self.assertNotIn(b"meal.jpg", payload)
        self.assertNotIn(b"base64", payload)
        cache.client.get.side_effect = ConnectionError()
        self.assertEqual(upload(client).status_code, 200)
        self.assertEqual(cache.state, "backoff")

    def test_concurrent_backpressure(self):
        gate, release = Event(), Event()

        def hold(*unused):
            gate.set()
            release.wait(10)
            return {"decision": "unsupported", "alternatives": []}

        service = create_app(predictor=Mock(models={"clip": None}, predict=hold))
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(upload, service.test_client()) for _ in range(4)]
            self.assertTrue(gate.wait(4))
            try:
                from concurrent.futures import FIRST_COMPLETED, wait

                done, _ = wait(jobs, timeout=4, return_when=FIRST_COMPLETED)
                self.assertEqual(next(iter(done)).result().status_code, 503)
                self.assertEqual(service.test_client().get("/health").status_code, 200)
            finally:
                release.set()
            self.assertTrue(any(job.result().status_code == 200 for job in jobs))
