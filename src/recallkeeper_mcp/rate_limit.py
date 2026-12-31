from __future__ import annotations

import ipaddress
import time
from collections import defaultdict, deque
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

_GLOBAL_AUTH_FAIL_KEY = "global:auth_fail"
_IDLE_EVICT_SECONDS = 120.0
_EVICT_INTERVAL_SECONDS = 5.0
_MAX_TRACKED_KEYS = 4096
_LOOPBACK_PEERS = frozenset({"127.0.0.1", "::1"})


def _trusted_client_ip(request: Request, *, trust_proxy: bool = False) -> str:
    peer = request.client.host if request.client else "unknown"
    if trust_proxy and peer in _LOOPBACK_PEERS:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                candidate = parts[-1]
                try:
                    return str(ipaddress.ip_address(candidate))
                except ValueError:
                    return peer
    return peer


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window rate limit keyed by client IP."""

    def __init__(
        self,
        app: Callable,
        *,
        max_per_minute: int,
        trust_proxy: bool = False,
        max_keys: int = _MAX_TRACKED_KEYS,
        on_rate_limited: Callable[[], None] | None = None,
        on_auth_failure: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(app)
        self.max_per_minute = max(1, max_per_minute)
        self.trust_proxy = bool(trust_proxy)
        self.max_keys = max(1, max_keys)
        self._on_rate_limited = on_rate_limited
        self._on_auth_failure = on_auth_failure
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._next_evict = 0.0

    def _limited_response(self) -> JSONResponse:
        if self._on_rate_limited is not None:
            self._on_rate_limited()
        return JSONResponse({"error": "rate limit exceeded"}, status_code=429)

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
        self._next_evict = now + _EVICT_INTERVAL_SECONDS

    def _would_exceed(self, key: str, now: float) -> bool:
        window = self._hits.get(key)
        if not window:
            return False
        self._trim_window(window, now)
        return len(window) >= self.max_per_minute

    def _record_hit(self, key: str, now: float, *, evict: bool = True) -> None:
        window = self._hits[key]
        self._trim_window(window, now)
        window.append(now)
        if evict and now >= self._next_evict:
            self._evict_idle_keys(now)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        now = time.monotonic()
        # Namespace client keys so no peer or forwarded value can collide with _GLOBAL_AUTH_FAIL_KEY.
        key = f"ip:{_trusted_client_ip(request, trust_proxy=self.trust_proxy)}"
        if key not in self._hits and len(self._hits) >= self.max_keys:
            self._evict_idle_keys(now)
            if len(self._hits) >= self.max_keys:
                return self._limited_response()
        if self._would_exceed(key, now):
            return self._limited_response()
        self._record_hit(key, now)
        response = await call_next(request)
        if response.status_code in (401, 403):
            if (
                response.status_code == 401
                and self._on_auth_failure is not None
                and request.url.path != "/metrics"
            ):
                self._on_auth_failure()
            if self._would_exceed(_GLOBAL_AUTH_FAIL_KEY, now):
                return self._limited_response()
            self._record_hit(_GLOBAL_AUTH_FAIL_KEY, now)
        return response