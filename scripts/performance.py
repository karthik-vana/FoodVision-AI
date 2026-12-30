"""Time the same input against a checkout in the working directory."""

import argparse
import io
import os
import resource
import statistics
import sys
from pathlib import Path
from time import perf_counter


def measure(model, image):
    os.environ.update(
        TF_NUM_INTRAOP_THREADS="2",
        TF_NUM_INTEROP_THREADS="1",
        TF_ENABLE_ONEDNN_OPTS="0",
        OMP_NUM_THREADS="2",
    )
    sys.path.insert(0, os.getcwd())
    photo = Path(image).read_bytes()
    start = perf_counter()
    from app import app

    client = app.test_client()
    print("Import and initialization (seconds)", round(perf_counter() - start, 3))
    for endpoint in ["/home", "/predict"]:
        timings = []
        for _ in range(11):
            start = perf_counter()
            if endpoint == "/home":
                response = client.get(endpoint)
            else:
                response = client.post(
                    endpoint, data={"model": model, "image": (io.BytesIO(photo), "meal.jpg")}
                )
            timings.append((perf_counter() - start) * 1000)
            if response.status_code != 200:
                raise RuntimeError(f"{endpoint} returned {response.status_code}")
        print(
            endpoint,
            "bytes",
            len(response.data),
            "first_ms",
            round(timings[0], 1),
            "warm_median_ms",
            round(statistics.median(timings[1:]), 2),
            "peak_MiB",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--image", default="static/images/classes/pizza.jpg")
    args = parser.parse_args()
    measure(args.model, args.image)
