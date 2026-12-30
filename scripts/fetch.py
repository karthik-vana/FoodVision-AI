"""Download only pinned model artifacts. No network access during inference."""

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from config import ARTIFACTS, CLIP, ROOT, SIGLIP, SIGLIP_VISION, SPACE


def verify(path, sha):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"Integrity check failed for {path.name}")


def download(url, destination, sha):
    if destination.exists():
        verify(destination, sha)
        return
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as out:
        tmp = Path(out.name)
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                shutil.copyfileobj(response, out)
            out.close()
            verify(tmp, sha)
            os.replace(tmp, destination)
        finally:
            tmp.unlink(missing_ok=True)


def fetch(key):
    if key == "siglip":
        name, digest = SIGLIP_VISION
        url = SIGLIP + "onnx/vision_model_int8.onnx"
    else:
        name, digest = ARTIFACTS[key]
        url = CLIP + "onnx/vision_model_quantized.onnx" if key == "clip" else SPACE + name
    download(url, ROOT / name, digest)
    print("Verified", key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=[*ARTIFACTS, "siglip"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, dict.fromkeys(parser.parse_args().models)))
