from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

_GLOBAL_AUTH_FAIL_KEY = "global:auth_fail"
_IDLE_EVICT_SECONDS = 120.0
_LOOPBACK_PEERS = frozenset({"127.0.0.1", "::1"})


def _trusted_client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if peer in _LOOPBACK_PEERS:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                return parts[-1]
    return peer


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window rate limit keyed by client IP."""

    def __init__(self, app: Callable, *, max_per_minute: int) -> None:
        super().__init__(app)
        self.max_per_minute = max(1, max_per_minute)
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def _trim_window(self, window: deque[float], now: float) -> None:
        while window and now - window[0] > 60.0:
            window.popleft()

    def _evict_idle_keys(self, now: float) -> None:
        for key in list(self._hits.keys()):
            window = self._hits[key]
            self._trim_window(window, now)
            if key == _GLOBAL_AUTH_FAIL_KEY and window:
                continue
            if not window or now - window[-1] > _IDLE_EVICT_SECONDS:
                del self._hits[key]

    def _would_exceed(self, key: str, now: float) -> bool:
        window = self._hits[key]
        self._trim_window(window, now)
        return len(window) >= self.max_per_minute

    def _record_hit(self, key: str, now: float) -> None:
        window = self._hits[key]
        self._trim_window(window, now)
        window.append(now)
        self._evict_idle_keys(now)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        now = time.monotonic()
        key = _trusted_client_ip(request)
        if self._would_exceed(key, now):
            return JSONResponse({"error": "rate limit exceeded"}, status_code=429)
        self._record_hit(key, now)
        response = await call_next(request)
        if response.status_code in (401, 403):
            if self._would_exceed(_GLOBAL_AUTH_FAIL_KEY, now):
                return JSONResponse({"error": "rate limit exceeded"}, status_code=429)
            self._record_hit(_GLOBAL_AUTH_FAIL_KEY, now)
        return response