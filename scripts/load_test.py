"""Short bounded concurrency smoke test. Targets only a local instance."""

import argparse
import http.client
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

PHOTO = (Path(__file__).resolve().parents[1] / "static/images/classes/pizza.jpg").read_bytes()
BODY = (
    b'--FVboundary\r\nContent-Disposition: form-data; name="image"; filename="meal.jpg"\r\n'
    b"Content-Type: image/jpeg\r\n\r\n" + PHOTO + b"\r\n--FVboundary--\r\n"
)


def predict(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        start = time.perf_counter()
        conn.request(
            "POST", "/predict", BODY, {"Content-Type": "multipart/form-data; boundary=FVboundary"}
        )
        res = conn.getresponse()
        payload = json.loads(res.read())
        if res.status == 200:
            assert payload["alternatives"][0]["food"] == "pizza"
        elif res.status != 503 or not res.getheader("Retry-After"):
            raise RuntimeError(f"Unexpected status {res.status}")
        return res.status, round((time.perf_counter() - start) * 1000)
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=7860, type=int)
    port = parser.parse_args().port
    for workers in [2, 6]:
        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(predict, [port] * 12))
        times = [ms for code, ms in results if code == 200]
        assert len(times) == 12, f"Failed to serve the full burst: {results}"
        print(
            workers,
            "clients",
            dict(Counter(code for code, ms in results)),
            "success median ms",
            median(times),
        )
