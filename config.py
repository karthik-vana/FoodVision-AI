import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = tuple(json.loads((ROOT / "data/labels.json").read_text()))
FOODS = tuple(name.lower().replace(" ", "_") for name in LABELS)
MODEL_NAMES = {
    "plus": "FoodVision Plus",
    "foodvision": "FoodVision · CLIP classifier",
    "clip": "CLIP ViT-B/32",
    "resnet_refit": "ResNet50 · retrained",
    "vgg16_refit": "VGG16 · retrained",
    "vgg16": "VGG16",
    "resnet": "ResNet50",
    "custom_cnn": "Custom CNN",
}
REFITS = {
    "vgg16_refit": (
        "vgg16",
        512,
        "5518b8ff540a27ee92b7b7c59867261e6ecfd49269fc4a52cab902353b068d96",
    ),
    "resnet_refit": (
        "resnet",
        2048,
        "389f51a2756b8e11e8c75efcc30e35ce2721997486952e02fa24afc6a18e610e",
    ),
}
CNN_DIGESTS = {
    "vgg16": "02354eeee380329e4f7fc3a2d3b13452490a3ab5689bef2a369cc01b0fab8d7c",
    "resnet": "94902177e2d4d8096343fad27364d0c60bdff421e55332493ea27838c0dc64d8",
    "custom_cnn": "abba9f6b34207775b95875c775e066b0063f1f6a44fa119ab5c0ba0f9264c611",
}
SIGLIP = "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/"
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


SIGLIP_VISION = (
    "models/siglip.onnx",
    "0dd31785a2713f1113ef2272472165c69d580473dae38d7b47568ac587795e70",
)


class Config:
    MAX_IMAGE_MB = 4 if os.getenv("VERCEL") == "1" else 10
    MAX_IMAGE_BYTES = MAX_IMAGE_MB * 1024 * 1024
    MAX_CONTENT_LENGTH = MAX_IMAGE_BYTES + 64 * 1024
    MAX_FORM_PARTS = 2
    MAX_FORM_MEMORY_SIZE = 256 * 1024
    MODEL = os.getenv("FOOD_MODEL", "plus")
    ENABLED_MODELS = tuple(
        filter(None, os.getenv("ENABLED_MODELS", ",".join(MODEL_NAMES)).split(","))
    )
    REDIS_URL = os.getenv("REDIS_URL")
    CACHE_KEY = os.getenv("CACHE_KEY")
    METRICS_TOKEN = os.getenv("METRICS_TOKEN")
    RATE_PER_MINUTE = int(os.getenv("RATE_PER_MINUTE", "30"))
    TRUSTED_PROXY_HOPS = int(os.getenv("TRUSTED_PROXY_HOPS", "0"))
    SEND_FILE_MAX_AGE_DEFAULT = 3600
