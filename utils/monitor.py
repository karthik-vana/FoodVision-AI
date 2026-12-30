"""Process-local, bounded metrics and throttling. No labels, images or request bodies."""

import hashlib
import math
import os
from collections import Counter, deque
from threading import Lock
from time import monotonic

import psutil


class Monitor:
    def __init__(self):
        self.lock = Lock()
        self.counts = Counter()
        self.latencies = deque(maxlen=1024)
        self.process = psutil.Process()
        self.process.cpu_percent()
        self.clients = {}
        self.salt = os.urandom(16)
        self.minute = None

    def allow(self, address, limit):
        now = int(monotonic() // 60)
        key = hashlib.blake2s(address.encode(), key=self.salt).digest()
        with self.lock:
            if self.minute != now:
                self.clients.clear()
                self.minute = now
            if key not in self.clients and len(self.clients) >= 10000:
                return False
            self.clients[key] = self.clients.get(key, 0) + 1
            return self.clients[key] <= limit

    def record(self, status, elapsed, decision, cached):
        with self.lock:
            self.latencies.append(elapsed)
            self.counts[f"http_{status}"] += 1
            if decision:
                self.counts[decision] += 1
            if cached:
                self.counts["cache_hits"] += 1

    def snapshot(self):
        with self.lock:
            latencies = sorted(self.latencies)
            return {
                "counts": dict(self.counts),
                "latency_ms": {
                    f"p{p}": round(latencies[math.ceil(len(latencies) * p / 100) - 1], 1)
                    for p in [50, 95, 99]
                }
                if latencies
                else {},
                "rss_bytes": self.process.memory_info().rss,
                "cpu_percent": self.process.cpu_percent(),
            }
