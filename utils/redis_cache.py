"""Optional Redis. No images, filenames, user identifiers or unkeyed hashes."""

import hmac
import json
import time

from redis.exceptions import RedisError

from config import ARTIFACTS, CNN_DIGESTS, REFITS, SIGLIP_VISION
from utils.model_loader import PROMPTS_SHA
from utils.transfer import HEAD_SHA, PLUS_SHA, SIG_TEXT_SHA


class RedisCache:
    def __init__(self, url, secret):
        self.client = None
        self.retry_at = 0
        if url and secret and len(secret) >= 32:
            try:
                import redis
                from redis.backoff import NoBackoff
                from redis.retry import Retry

                self.secret = secret.encode()
                self.client = redis.Redis.from_url(
                    url,
                    socket_timeout=0.1,
                    socket_connect_timeout=0.1,
                    retry=Retry(NoBackoff(), 0),
                    max_connections=4,
                )
            except (ImportError, ValueError):
                self.client = None

    @property
    def state(self):
        if self.client is None:
            return "disabled"
        return "backoff" if self.retry_at > time.monotonic() else "enabled"

    def key(self, image, model, mime):
        if self.state != "enabled":
            return None
        if model == "plus":
            digest_id = f"{PLUS_SHA}:{SIG_TEXT_SHA}:{SIGLIP_VISION[1]}"
        elif model in REFITS:
            key, _, head = REFITS[model]
            digest_id = f"{head}:{CNN_DIGESTS[key]}"
        elif model == "foodvision":
            digest_id = HEAD_SHA
        else:
            digest_id = CNN_DIGESTS.get(model, ARTIFACTS[model][1])
        version = f"v7:{mime}:{model}:{digest_id}:{ARTIFACTS['clip'][1]}:{PROMPTS_SHA}"
        digest = hmac.new(self.secret, version.encode(), "sha256")
        digest.update(image)
        return "fv:" + digest.hexdigest()

    def get(self, key):
        if key and self.state == "enabled":
            try:
                data = self.client.get(key)
                if data and len(data) <= 1024:
                    tag, payload = data[:32], data[32:]
                    if hmac.compare_digest(
                        tag, hmac.digest(self.secret, key.encode() + payload, "sha256")
                    ):
                        return json.loads(payload)
            except (RedisError, OSError, ValueError, TypeError):
                self.retry_at = time.monotonic() + 30
        return None

    def put(self, key, result):
        if key and self.state == "enabled":
            try:
                payload = json.dumps(
                    {
                        "decision": result["decision"],
                        "alternatives": [
                            {"food": item["food"], "confidence": item["confidence"]}
                            for item in result["alternatives"]
                        ],
                    }
                ).encode()
                tag = hmac.digest(self.secret, key.encode() + payload, "sha256")
                self.client.setex(key, 300, tag + payload)
            except (RedisError, OSError, ValueError, TypeError):
                self.retry_at = time.monotonic() + 30
