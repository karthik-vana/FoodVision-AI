"""Update ONLY the existing free Space, guard its head, then smoke-test the new revision."""

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

SPACE = "karthik-vana1/FoodVision-AI"
API = "https://huggingface.co/api/spaces/" + SPACE
HOST = "https://karthik-vana1-foodvision-ai.hf.space"
ROOT = Path(__file__).resolve().parents[1]


def status():
    with urllib.request.urlopen(API, timeout=30) as res:
        state = json.load(res)
    hardware = state["runtime"]["hardware"]
    if (
        state["sdk"] != "docker"
        or hardware.get("current") != "cpu-basic"
        or hardware.get("requested") not in [None, "cpu-basic"]
    ):
        raise SystemExit("Deployment requires the existing CPU Basic Docker Space")
    return state


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def files():
    tracked = git(
        "ls-files",
        "--",
        ".dockerignore",
        "Dockerfile",
        "README.md",
        "app.py",
        "config.py",
        "requirements.lock",
        "requirements.txt",
        "scripts/fetch.py",
        "static",
        "templates",
        "data",
        "utils",
    ).splitlines()
    return [name for name in tracked if name != "static/images/karthik_vana.png"]


def smoke(host):
    for route in ["/health", "/ready", "/api/foods"]:
        with urllib.request.urlopen(host + route, timeout=30) as res:
            data = json.load(res)
            if route == "/ready" and data["status"] != "ready":
                raise ValueError("Not ready")
            if route == "/ready" and not {
                "plus",
                "foodvision",
                "clip",
                "vgg16",
                "resnet",
                "resnet_refit",
                "vgg16_refit",
                "custom_cnn",
            } <= set(data["models_available"]):
                raise ValueError("Missing recognition models")
            if route == "/api/foods":
                foods = data["foods"]
                if len(foods) != 34 or foods["pizza"]["per_100g"]["calories_kcal"] != 266:
                    raise ValueError("Incomplete or unexpected nutrition catalog")
    with urllib.request.urlopen(host + "/static/gallery/pizza/index.json", timeout=30) as res:
        if len(json.load(res)) != 10:
            raise ValueError("Missing gallery credits")
    with urllib.request.urlopen(host + "/static/gallery/pizza/1.webp", timeout=30) as res:
        if res.read(12)[8:] != b"WEBP":
            raise ValueError("Missing gallery photo")
    from scripts.load_test import BODY

    request = urllib.request.Request(
        host + "/predict",
        data=BODY,
        headers={"Content-Type": "multipart/form-data; boundary=FVboundary"},
    )
    with urllib.request.urlopen(request, timeout=60) as res:
        result = json.load(res)
        if (
            result["model"] != "plus"
            or result["decision"] != "match"
            or result["alternatives"][0]["food"] != "pizza"
        ):
            raise ValueError("Unexpected inference result")
    print("Health, models, gallery, catalog and multipart pizza check passed", host)


def deploy(expected):
    from huggingface_hub import CommitOperationAdd, HfApi

    if git("status", "--porcelain"):
        raise SystemExit("Use a clean checkout of the tested revision")
    if not os.getenv("HF_TOKEN"):
        raise SystemExit("Missing HF_TOKEN. No changes made.")
    if expected != status()["sha"]:
        raise SystemExit("Space changed. Review the diff before deploying.")
    commit = HfApi(token=os.environ["HF_TOKEN"]).create_commit(
        repo_id=SPACE,
        repo_type="space",
        parent_commit=expected,
        operations=[
            CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(ROOT / f)) for f in files()
        ],
        commit_message="Deploy FoodVision " + git("rev-parse", "HEAD"),
    )
    print(commit.commit_url, "previous revision", expected, flush=True)
    for _ in range(60):
        time.sleep(15)
        runtime = status()["runtime"]
        if runtime.get("sha") != commit.oid:
            continue
        if runtime["stage"] == "RUNNING":
            smoke(HOST)
            return
        if runtime["stage"] in ("BUILD_ERROR", "RUNTIME_ERROR"):
            raise SystemExit("Space failed to start. Check logs and follow rollback procedure.")
    raise SystemExit("New revision not verified. Inspect the Space before retrying.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--deploy", metavar="EXPECTED_SPACE_SHA")
    group.add_argument("--smoke-local", type=int, metavar="PORT")
    args = parser.parse_args()
    if args.smoke_local:
        smoke("http://127.0.0.1:" + str(args.smoke_local))
    elif args.deploy:
        deploy(args.deploy)
    else:
        print(
            "Read-only check, expected Space revision",
            status()["sha"],
            "files to publish",
            len(files()),
        )
