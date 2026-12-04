"""Per-API-key token-bucket rate limiter and a small TTL cache (Redis when REDIS_URL is set)."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

log = logging.getLogger(__name__)


class TokenBucketLimiter:
    def __init__(self, rate_per_s: float = 10.0, burst: int = 20):
        self.rate, self.burst = rate_per_s, burst
        self._state: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._state.get(key, (float(self.burst), now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens < 1:
                self._state[key] = (tokens, now)
                return False
            self._state[key] = (tokens - 1, now)
            return True

    def retry_after(self, key: str) -> int:
        """Whole seconds until `key` has one token again (for the Retry-After header)."""
        with self._lock:
            tokens, _ = self._state.get(key, (float(self.burst), 0.0))
        return max(1, int(-(-(1 - tokens) // self.rate)))


class TTLCache:
    def __init__(self, ttl_s: float = 60.0, redis_url: str | None = None):
        self.ttl = ttl_s
        self._mem: dict[str, tuple[float, Any]] = {}
        self._redis = None
        if redis_url:
            try:
                import redis

                self._redis = redis.Redis.from_url(redis_url)
            except ImportError:
                self._redis = None

    def get(self, key: str) -> Any | None:
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception as exc:  # Redis down: degrade to the in-process cache, don't fail the request
                log.warning("redis get failed (%s); using in-memory cache", exc)
        hit = self._mem.get(key)
        if hit and hit[0] > time.monotonic():
            return hit[1]
        return None

    def set(self, key: str, value: Any) -> None:
        if self._redis is not None:
            try:
                self._redis.setex(key, int(self.ttl), json.dumps(value, default=str))
                return
            except Exception as exc:
                log.warning("redis set failed (%s); using in-memory cache", exc)
        self._mem[key] = (time.monotonic() + self.ttl, value)
