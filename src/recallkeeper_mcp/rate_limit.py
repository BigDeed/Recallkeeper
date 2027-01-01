from __future__ import annotations

import ipaddress
import logging
import threading
import time
import urllib.parse
from collections import defaultdict, deque
from typing import Any, Callable

import anyio.to_thread
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

logger = logging.getLogger(__name__)

_GLOBAL_AUTH_FAIL_KEY = "global:auth_fail"
_IDLE_EVICT_SECONDS = 120.0
_EVICT_INTERVAL_SECONDS = 5.0
_MAX_TRACKED_KEYS = 4096
_LOOPBACK_PEERS = frozenset({"127.0.0.1", "::1"})
_DB_RETRY_BACKOFF_SECONDS = 5.0


def _is_postgres_dsn(raw_url: str) -> bool:
    text = (raw_url or "").strip()
    if not text:
        return False
    return urllib.parse.urlsplit(text).scheme.lower() in ("postgresql", "postgres")


def _first_col(row: Any) -> Any:
    if row is None:
        return None
    if isinstance(row, dict):
        return next(iter(row.values()), None)
    return row[0]


class PostgresRateLimitBackend:
    """Shared multi-replica sliding-window rate-limit backend stored in Postgres."""

    def __init__(
        self,
        dsn: str,
        *,
        connect_fn: Callable[[str], Any] | None = None,
        window_seconds: float = 60.0,
        cleanup_interval_seconds: float = 30.0,
    ) -> None:
        cleaned = (dsn or "").strip()
        if not cleaned or not _is_postgres_dsn(cleaned):
            raise ValueError("PostgresRateLimitBackend requires a postgresql:// or postgres:// URL")
        self._dsn = cleaned
        self._connect_fn = connect_fn
        self.window_seconds = max(1.0, float(window_seconds))
        self.cleanup_interval_seconds = max(1.0, float(cleanup_interval_seconds))
        self._lock = threading.Lock()
        self._conn: Any = None
        self._schema_ready = False
        self._next_cleanup = 0.0
        self._retry_after = 0.0

    def __repr__(self) -> str:
        return f"PostgresRateLimitBackend(window_seconds={self.window_seconds})"

    def _open_conn(self) -> Any:
        if self._conn is not None:
            return self._conn
        if self._connect_fn is not None:
            conn = self._connect_fn(self._dsn)
        else:
            import psycopg

            conn = psycopg.connect(self._dsn, connect_timeout=5)
        self._conn = conn
        return conn

    def _drop_conn(self) -> None:
        self._schema_ready = False
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _ensure_schema(self, conn: Any) -> None:
        if self._schema_ready:
            return
        cur = conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS rate_limit_hits ("
            "bucket_key TEXT NOT NULL, "
            "hit_ts DOUBLE PRECISION NOT NULL"
            ")"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_rate_limit_bucket_ts "
            "ON rate_limit_hits (bucket_key, hit_ts)"
        )
        conn.commit()
        self._schema_ready = True

    def check_and_record(self, key: str, *, limit: int, now: float | None = None) -> bool:
        """Atomically check sliding window and record one hit; return False when limited."""
        ts = time.time() if now is None else float(now)
        mono = time.monotonic()
        with self._lock:
            if mono < self._retry_after:
                raise RuntimeError("Rate limit backend temporarily unavailable")
            for attempt in range(2):
                was_cached = self._conn is not None
                try:
                    conn = self._open_conn()
                    self._ensure_schema(conn)
                    cur = conn.cursor()
                    cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))
                    cutoff = ts - self.window_seconds
                    cur.execute(
                        "SELECT COUNT(*) FROM rate_limit_hits WHERE bucket_key = %s AND hit_ts > %s",
                        (key, cutoff),
                    )
                    count = int(_first_col(cur.fetchone()) or 0)
                    if count >= max(1, limit):
                        conn.commit()
                        return False
                    cur.execute(
                        "INSERT INTO rate_limit_hits (bucket_key, hit_ts) VALUES (%s, %s)",
                        (key, ts),
                    )
                    if ts >= self._next_cleanup:
                        stale_cutoff = ts - max(120.0, self.window_seconds * 2.0)
                        cur.execute(
                            "DELETE FROM rate_limit_hits WHERE hit_ts <= %s",
                            (stale_cutoff,),
                        )
                        self._next_cleanup = ts + self.cleanup_interval_seconds
                    conn.commit()
                    return True
                except Exception:
                    try:
                        if self._conn is not None:
                            self._conn.rollback()
                    except Exception:
                        pass
                    self._drop_conn()
                    if attempt == 0 and was_cached:
                        continue
                    self._retry_after = mono + _DB_RETRY_BACKOFF_SECONDS
                    logger.warning("Postgres rate-limit backend error; falling back to local memory")
                    raise RuntimeError("Rate limit backend error") from None
            raise RuntimeError("Rate limit backend error")

    def close(self) -> None:
        with self._lock:
            self._drop_conn()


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
        backend: PostgresRateLimitBackend | None = None,
        on_rate_limited: Callable[[], None] | None = None,
        on_auth_failure: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(app)
        self.max_per_minute = max(1, max_per_minute)
        self.trust_proxy = bool(trust_proxy)
        self.max_keys = max(1, max_keys)
        self._backend = backend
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

    async def _allow_hit(self, key: str, now: float) -> bool:
        if self._backend is not None:
            try:
                return await anyio.to_thread.run_sync(
                    lambda: self._backend.check_and_record(key, limit=self.max_per_minute)
                    if self._backend is not None
                    else True
                )
            except Exception:
                pass
        if key not in self._hits and len(self._hits) >= self.max_keys:
            self._evict_idle_keys(now)
            if len(self._hits) >= self.max_keys:
                return False
        if self._would_exceed(key, now):
            return False
        self._record_hit(key, now)
        return True

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.url.path in ("/livez", "/readyz"):
            return await call_next(request)
        now = time.monotonic()
        # Namespace client keys so no peer or forwarded value can collide with _GLOBAL_AUTH_FAIL_KEY.
        key = f"ip:{_trusted_client_ip(request, trust_proxy=self.trust_proxy)}"
        if not await self._allow_hit(key, now):
            return self._limited_response()
        response = await call_next(request)
        if response.status_code in (401, 403):
            if (
                response.status_code == 401
                and self._on_auth_failure is not None
                and request.url.path != "/metrics"
            ):
                self._on_auth_failure()
            if not await self._allow_hit(_GLOBAL_AUTH_FAIL_KEY, now):
                return self._limited_response()
        return response