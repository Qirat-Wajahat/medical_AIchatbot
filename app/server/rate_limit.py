"""A small per-client request limit, kept in memory (each worker process counts separately)."""

from __future__ import annotations

import threading
import time
from collections import deque


class RateLimiter:
    def __init__(self, per_minute: int, max_clients: int = 10_000):
        self.per_minute, self.max_clients = per_minute, max_clients
        self._seen: dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, client: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            times = self._seen.setdefault(client, deque())
            while times and now - times[0] >= 60:
                times.popleft()
            allowed = len(times) < self.per_minute
            if allowed:
                times.append(now)
            if len(self._seen) > self.max_clients:
                self._seen = {c: t for c, t in self._seen.items() if t and now - t[-1] < 60}
            return allowed
