import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = tuple(json.loads((ROOT / "data/labels.json").read_text()))
FOODS = tuple(name.lower().replace(" ", "_") for name in LABELS)
MODEL_NAMES = {
    "foodvision": "FoodVision · trained on 34 dishes",
    "clip": "CLIP ViT-B/32",
    "vgg16": "VGG16",
    "resnet": "ResNet50",
    "custom_cnn": "Custom CNN",
}
SPACE = "https://huggingface.co/spaces/karthik-vana1/FoodVision-AI/resolve/8e089d000aec376a053c80a9ff03e2f0fa8988f2/"
CLIP = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
# SHA-256 pins identify reviewed artifacts, independent of configurable storage.
ARTIFACTS = {
    "custom_cnn": (
        "Custom_CNN/custom_cnn_model.h5",
        "b914ab21450f68df81c99309794f274843bb91dc752dea75d9ec14a418bca76c",
    ),
    "resnet": (
        "ResNet/resnet_model.h5",
        "7ec19d49bdc70dbf6946f73dfe303eda95130a7deb8f12f92e309d24833665a9",
    ),
    "vgg16": (
        "VGG16/vgg16_model.h5",
        "f52e4a0f44bd6a0ea4ce0b33a535652c229415e744b2a25d255de3a7d0d740ce",
    ),
    "clip": (
        "models/vision.onnx",
        "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    ),
}


class Config:
    MAX_IMAGE_MB = 4 if os.getenv("VERCEL") == "1" else 10
    MAX_IMAGE_BYTES = MAX_IMAGE_MB * 1024 * 1024
    MAX_CONTENT_LENGTH = MAX_IMAGE_BYTES + 64 * 1024
    MAX_FORM_PARTS = 2
    MAX_FORM_MEMORY_SIZE = 256 * 1024
    MODEL = os.getenv("FOOD_MODEL", "foodvision")
    ENABLED_MODELS = tuple(filter(None, os.getenv("ENABLED_MODELS", "").split(",")))
    REDIS_URL = os.getenv("REDIS_URL")
    CACHE_KEY = os.getenv("CACHE_KEY")
    METRICS_TOKEN = os.getenv("METRICS_TOKEN")
    RATE_PER_MINUTE = int(os.getenv("RATE_PER_MINUTE", "30"))
    TRUSTED_PROXY_HOPS = int(os.getenv("TRUSTED_PROXY_HOPS", "0"))
    SEND_FILE_MAX_AGE_DEFAULT = 3600
