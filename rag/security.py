"""Small protections for a public deployment: optional access code and a
per-IP rate limit. The limiter lives in memory, so it is per server instance
(best effort, but enough to stop casual abuse of your Gemini quota)."""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque


def check_access_code(expected: str, provided: str | None) -> bool:
    if not expected:
        return True
    return hmac.compare_digest(expected.encode("utf-8"), (provided or "").encode("utf-8"))


class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.time() if now is None else now
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            if len(self._hits) > 10_000:  # keep memory bounded
                for stale in [k for k, v in self._hits.items() if not v or now - v[-1] > 60]:
                    del self._hits[stale]
            return True


def client_ip(headers, fallback: str = "unknown") -> str:
    forwarded = headers.get("x-forwarded-for") or headers.get("x-real-ip") or ""
    return forwarded.split(",")[0].strip() or fallback
