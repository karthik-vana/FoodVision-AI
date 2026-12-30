"""Validate before pixel allocation. The same transforms are used in evaluation and serving."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

TYPES = {"JPEG": ("jpg", "jpeg"), "PNG": ("png",), "WEBP": ("webp",), "BMP": ("bmp",)}
MAX_PIXELS = 16_000_000


class InvalidImage(ValueError):
    pass


def decode(data, filename, mime):
    try:
        with Image.open(BytesIO(data), formats=list(TYPES)) as img:
            ext = filename.lower().rpartition(".")[2]
            if ext not in TYPES[img.format] or mime != Image.MIME[img.format]:
                raise InvalidImage(
                    "File type and image contents disagree. Export a fresh JPEG or PNG."
                )
            if min(img.size) < 64 or max(img.size) > 8192 or img.width * img.height > MAX_PIXELS:
                raise InvalidImage("Use a photo at least 64 px per side and up to 16 megapixels.")
            if getattr(img, "is_animated", False):
                raise InvalidImage("Choose one still image instead of an animation.")
            img.verify()
        with Image.open(BytesIO(data), formats=list(TYPES)) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    except InvalidImage:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, OverflowError) as exc:
        raise InvalidImage("Cannot read this photo. Try a JPEG, PNG, WebP or BMP.") from exc


def preprocess(image, key):
    if key == "siglip":
        # SigLIP 2 uses the whole frame, RGB scaled to [-1, 1].
        resized = image.resize((224, 224), Image.Resampling.BILINEAR)
        x = np.asarray(resized, dtype=np.float32) / 127.5 - 1
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    if key == "clip":
        # CLIP: bicubic short-edge resize, center crop and channel normalization.
        crop = ImageOps.fit(image, (224, 224), Image.Resampling.BICUBIC)
        x = np.asarray(crop, dtype=np.float32) / 255
        x -= np.float32([0.48145466, 0.4578275, 0.40821073])
        x /= np.float32([0.26862954, 0.26130258, 0.27577711])
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    # flow_from_directory used nearest-neighbor resizing in all three trainers.
    x = np.asarray(image.resize((256, 256), Image.Resampling.NEAREST), dtype=np.float32)[None]
    if key == "resnet":
        return x[..., ::-1] - np.float32([103.939, 116.779, 123.68])
    if key in ("vgg16", "custom_cnn"):
        return x / 255
    raise ValueError("Unknown model")
