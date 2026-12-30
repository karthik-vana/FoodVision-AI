"""FoodVision Flask application. Photos live only for the duration of a request."""

import hmac
import io
import os
import time
from threading import BoundedSemaphore

from flask import Flask, Request, g, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from config import MODEL_NAMES, Config
from utils.image_preprocessor import TYPES, InvalidImage, decode
from utils.model_loader import ModelUnavailable
from utils.monitor import Monitor
from utils.nutrition_loader import catalog
from utils.predictor import Predictor
from utils.redis_cache import RedisCache


class MemoryRequest(Request):
    def _get_file_stream(self, *args, **kwargs):
        # Werkzeug's default would spool files over 500 KiB to disk.
        return io.BytesIO()


def create_app(config_class=Config, *, predictor=None):
    app = Flask(__name__)
    app.request_class = MemoryRequest
    app.config.from_object(config_class)
    config = app.config
    if config["TRUSTED_PROXY_HOPS"]:
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=config["TRUSTED_PROXY_HOPS"])

    size_error = f"Choose a photo up to {config['MAX_IMAGE_MB']} MB."
    foods = catalog()
    default = config["MODEL"]
    engine = predictor or Predictor((default, *config["ENABLED_MODELS"]))
    models = {key: name for key, name in MODEL_NAMES.items() if key in engine.models}
    app.json.sort_keys = False
    cache = RedisCache(config["REDIS_URL"], config["CACHE_KEY"])
    monitor = Monitor()
    capacity = BoundedSemaphore(2)
    app.extensions.update(cache=cache, monitor=monitor, engine=engine)

    @app.before_request
    def start():
        g.start = time.monotonic()

    @app.after_request
    def headers(response):
        response.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
                "Content-Security-Policy": (
                    "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; "
                    "object-src 'none'; frame-ancestors 'self' https://huggingface.co; "
                    "base-uri 'none'; form-action 'self'"
                ),
            }
        )
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"
        if request.endpoint == "predict":
            elapsed = (time.monotonic() - g.start) * 1000
            monitor.record(response.status_code, elapsed, g.get("decision"), g.get("cached"))
            response.headers["Server-Timing"] = f"total;dur={elapsed:.1f}"
        return response

    @app.get("/")
    @app.get("/home")
    @app.get("/about")
    def home():
        return render_template("index.html")

    @app.get("/api/foods")
    def library():
        return jsonify(foods=foods, models=models, default=default)

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.get("/ready")
    @app.get("/api/status")
    def status():
        ready = default in models and "clip" in models
        return jsonify(
            status="ready" if ready else "unavailable",
            models_available=list(models),
            on_demand=[
                k
                for k, m in engine.models.items()
                if getattr(m, "remote", False) and m.session is None
            ],
            total_classes=len(foods),
            cache=cache.state,
        ), 200 if ready else 503

    @app.get("/metrics")
    def metrics():
        token = config["METRICS_TOKEN"]
        if not token or not hmac.compare_digest(
            request.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()
        ):
            return "", 404
        return jsonify(**monitor.snapshot(), cache=cache.state)

    @app.post("/predict")
    def predict():
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            return jsonify(error="Use the scanner on this site."), 403
        if not monitor.allow(request.remote_addr or "unknown", config["RATE_PER_MINUTE"]):
            return (
                jsonify(error="Too many scans. Wait a minute and retry."),
                429,
                {"Retry-After": "60"},
            )
        if request.mimetype != "multipart/form-data":
            return jsonify(error="Upload one photo using the image field."), 415
        # Absorb short bursts before asking for a retry. Decode only after admission.
        if not capacity.acquire(timeout=2):
            return (
                jsonify(error="Both scanners are busy. Retry in a few seconds."),
                503,
                {"Retry-After": "3"},
            )
        try:
            if (
                list(request.files) != ["image"]
                or len(request.files.getlist("image")) != 1
                or set(request.form) - {"model"}
            ):
                return jsonify(error="Choose one photo to analyze."), 400
            upload = request.files["image"]
            model = request.form.get("model", default)
            if model not in MODEL_NAMES:
                return jsonify(error="Choose a listed model."), 400
            data = upload.read(config["MAX_IMAGE_BYTES"] + 1)
            if len(data) > config["MAX_IMAGE_BYTES"]:
                return jsonify(error=size_error), 413
            if not data or not upload.filename:
                return jsonify(error="The photo is empty. Choose another."), 400
            if model not in models:
                return jsonify(
                    error="This model is unavailable. Retry or choose a food manually."
                ), 503
            ext = upload.filename.lower().rpartition(".")[2]
            if not any(
                ext in extensions and upload.mimetype == f"image/{kind.lower()}"
                for kind, extensions in TYPES.items()
            ):
                return jsonify(error="Choose a JPEG, PNG, WebP or BMP."), 422
            key = cache.key(data, model, upload.mimetype)
            result = cache.get(key)
            g.cached = result is not None
            if result is None:
                with decode(data, upload.filename, upload.mimetype) as photo:
                    result = engine.predict(photo, model)
                cache.put(key, result)
            g.decision = result["decision"]
            return jsonify(**result, model=model, cached=g.cached)
        except ModelUnavailable:
            return jsonify(error="This model could not load. Retry or select FoodVision Plus."), 503
        except InvalidImage as exc:
            return jsonify(error=str(exc)), 422
        finally:
            capacity.release()

    @app.errorhandler(Exception)
    def error(exc):
        if isinstance(exc, HTTPException):
            message = size_error if exc.code == 413 else exc.name
            return jsonify(error=message), exc.code
        app.logger.error(
            "Request failed endpoint=%s reason=%s", request.endpoint, type(exc).__name__
        )
        return jsonify(
            error="We couldn’t complete this request. Retry or choose a food manually."
        ), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
