"""Download only pinned model artifacts. No network access during inference."""

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from config import ARTIFACTS, CLIP, ROOT, SPACE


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=list(ARTIFACTS))
    for key in parser.parse_args().models:
        name, digest = ARTIFACTS[key]
        url = CLIP + "onnx/vision_model_quantized.onnx" if key == "clip" else SPACE + name
        download(url, ROOT / name, digest)
        print("Verified", key)
