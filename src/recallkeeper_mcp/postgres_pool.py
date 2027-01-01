"""Thread-safe bounded connection pool for the optional Postgres + pgvector backend.

Uses lazy dynamic import of ``psycopg`` (no mandatory dependency) or an injected
``connect_fn``. Never logs or leaks DSN passwords or sensitive query parameters.
"""

from __future__ import annotations

import importlib
import logging
import math
import re
import threading
import time
import urllib.parse
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

log = logging.getLogger(__name__)

SENSITIVE_DSN_PARAMS = frozenset({"password", "sslpassword", "passfile"})


def redact_dsn(dsn: str) -> str:
    """Format a Postgres DSN without credentials or query parameters for logs/errors/repr."""
    try:
        parts = urllib.parse.urlsplit(dsn)
    except ValueError:
        return "<invalid-dsn>"
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    if parts.username or parts.password:
        netloc = f"<redacted>@{netloc}"
    return f"{parts.scheme}://{netloc}{parts.path}"


def scrub_dsn(message: str, dsn: str) -> str:
    out = message.replace(dsn, redact_dsn(dsn))
    secrets: list[str] = []
    # Scrub URL userinfo passwords including unencoded '@' characters.
    pw_match = re.search(r"(?i)postgres(?:ql)?://[^:/?\s#]*:([^/?#\s]+)@[^/?#\s]+", dsn)
    if pw_match:
        raw_pw = pw_match.group(1)
        secrets.extend([raw_pw, urllib.parse.unquote(raw_pw)])
        if "@" in raw_pw:
            secrets.extend(seg for seg in raw_pw.split("@") if len(seg) >= 4)
    out = re.sub(
        r"(?i)(postgres(?:ql)?://[^:/?\s#]*:)([^/?#\s]+)(@[^/?#\s]+)",
        r"\1<redacted>\3",
        out,
    )
    # Scrub quoted or unquoted key=value sensitive DSN parameters (including spaces).
    for key in SENSITIVE_DSN_PARAMS:
        out = re.sub(
            rf"(?i)(\b{re.escape(key)}\s*=\s*)('(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\"|[^&\s'\"]+)",
            r"\1<redacted>",
            out,
        )
    try:
        parts = urllib.parse.urlsplit(dsn)
        if parts.password:
            secrets.extend([parts.password, urllib.parse.unquote(parts.password)])
        for key, val in urllib.parse.parse_qsl(parts.query, keep_blank_values=True):
            if key.lower() in SENSITIVE_DSN_PARAMS and val:
                secrets.extend(
                    [val, urllib.parse.unquote(val), urllib.parse.quote(val, safe="")]
                )
    except ValueError:
        pass
    for key in SENSITIVE_DSN_PARAMS:
        for m in re.finditer(
            rf"(?i)\b{re.escape(key)}\s*=\s*('(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\"|[^&\s'\"]+)",
            dsn,
        ):
            raw_val = m.group(1).strip("'\"")
            if raw_val:
                secrets.extend([raw_val, urllib.parse.unquote(raw_val)])
    for secret in sorted(set(secrets), key=len, reverse=True):
        if len(secret) >= 4:
            out = out.replace(secret, "<redacted>")
    return out


def validate_postgres_dsn(dsn: str) -> str:
    cleaned = (dsn or "").strip()
    if not cleaned:
        raise ValueError("Postgres DSN must not be empty")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ValueError("Invalid Postgres DSN: must not contain whitespace or control chars")
    try:
        parts = urllib.parse.urlsplit(cleaned)
        _ = parts.port
    except ValueError:
        raise ValueError("Invalid Postgres DSN") from None
    scheme = parts.scheme.lower()
    if scheme not in ("postgresql", "postgres"):
        raise ValueError(
            f"Invalid Postgres DSN scheme {scheme!r}: expected postgresql or postgres"
        )
    if not parts.hostname:
        raise ValueError(f"Invalid Postgres DSN {redact_dsn(cleaned)}: missing hostname")
    return cleaned


def is_connection_error(exc: BaseException) -> bool:
    if isinstance(exc, (OSError, BrokenPipeError, ConnectionError, TimeoutError)):
        return True
    name = type(exc).__name__.lower()
    return any(
        tok in name
        for tok in ("operationalerror", "interfaceerror", "connection", "brokenpipe", "poolerror")
    )


def _conn_is_dead(conn: Any) -> bool:
    return bool(getattr(conn, "closed", False) or getattr(conn, "broken", False))


def _conn_in_transaction(conn: Any) -> bool:
    info = getattr(conn, "info", None)
    status = getattr(info, "transaction_status", None) if info is not None else None
    if isinstance(status, int):
        # In libpq/psycopg3, PQTRANS_IDLE == 0.
        return status != 0
    return False


def _close_quietly(conn: Any) -> None:
    try:
        conn.close()
    except Exception:  # noqa: BLE001 - best-effort close
        log.debug("Postgres pooled connection close failed", exc_info=True)


def _rollback_ok(conn: Any) -> bool:
    try:
        conn.rollback()
        return True
    except Exception:  # noqa: BLE001 - treat failed rollback as broken connection
        log.debug("Postgres pooled connection rollback failed", exc_info=True)
        return False


class PostgresConnectionPool:
    """Bounded thread-safe Postgres connection pool with rollback-on-return and eviction."""

    def __init__(
        self,
        dsn: str,
        *,
        connect_fn: Callable[[str], Any] | None = None,
        max_size: int = 10,
        timeout_s: float = 30.0,
    ) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1:
            raise ValueError(f"pool max_size must be a positive integer, got {max_size!r}")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
        ):
            raise ValueError(f"pool timeout_s must be a positive finite number, got {timeout_s!r}")

        validated = validate_postgres_dsn(dsn)
        self._dsn = validated
        self._safe_dsn = redact_dsn(validated)
        self._max_size = max_size
        self._timeout_s = float(timeout_s)
        if connect_fn is None:
            try:
                psycopg = importlib.import_module("psycopg")
            except ModuleNotFoundError:
                raise RuntimeError(
                    "Postgres backend requires optional package 'psycopg' "
                    "(pip install 'psycopg[binary]')"
                ) from None
            self._connector: Callable[[str], Any] = psycopg.connect
        else:
            self._connector = connect_fn

        self._cond = threading.Condition()
        self._idle: deque[Any] = deque()
        self._in_use = 0
        self._closed = False

    def __repr__(self) -> str:
        with self._cond:
            idle = len(self._idle)
            in_use = self._in_use
            closed = self._closed
        return (
            f"PostgresConnectionPool(dsn={self._safe_dsn!r}, "
            f"max_size={self._max_size}, idle={idle}, in_use={in_use}, closed={closed})"
        )

    @property
    def max_size(self) -> int:
        return self._max_size

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def idle_count(self) -> int:
        with self._cond:
            return len(self._idle)

    @property
    def in_use_count(self) -> int:
        with self._cond:
            return self._in_use

    @property
    def total_count(self) -> int:
        with self._cond:
            return len(self._idle) + self._in_use

    def _open_new(self) -> Any:
        try:
            return self._connector(self._dsn)
        except Exception as exc:  # noqa: BLE001 - never leak DSN password on connect failure
            msg = scrub_dsn(f"{type(exc).__name__}: {exc}", self._dsn)
            raise RuntimeError(f"Could not connect to Postgres {self._safe_dsn} ({msg})") from None

    def acquire(self, timeout: float | None = None) -> Any:
        if timeout is None:
            wait_s = self._timeout_s
        elif (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(float(timeout))
            or float(timeout) <= 0.0
        ):
            raise ValueError(f"pool timeout must be a positive finite number, got {timeout!r}")
        else:
            wait_s = float(timeout)
        deadline = time.monotonic() + wait_s
        while True:
            need_create = False
            with self._cond:
                if self._closed:
                    raise RuntimeError("PostgresConnectionPool is closed")
                while self._idle:
                    conn = self._idle.popleft()
                    if _conn_is_dead(conn):
                        _close_quietly(conn)
                        continue
                    self._in_use += 1
                    return conn
                if self._in_use < self._max_size:
                    # Reserve a slot before releasing the condition lock so connect I/O never blocks peers.
                    self._in_use += 1
                    need_create = True
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError(
                            f"Timed out waiting for Postgres connection from pool {self._safe_dsn}"
                        )
                    self._cond.wait(timeout=remaining)
            if need_create:
                try:
                    conn = self._open_new()
                except BaseException:
                    with self._cond:
                        self._in_use -= 1
                        self._cond.notify()
                    raise
                with self._cond:
                    if self._closed:
                        self._in_use -= 1
                        self._cond.notify_all()
                        _close_quietly(conn)
                        raise RuntimeError("PostgresConnectionPool is closed")
                return conn

    def release(self, conn: Any, *, broken: bool = False) -> None:
        discard = broken or _conn_is_dead(conn)
        if not discard and _conn_in_transaction(conn):
            if not _rollback_ok(conn):
                discard = True
        should_close = False
        with self._cond:
            self._in_use = max(0, self._in_use - 1)
            if self._closed or discard:
                should_close = True
            else:
                self._idle.append(conn)
            self._cond.notify()
        if should_close:
            _close_quietly(conn)

    @contextmanager
    def connection(self, timeout: float | None = None) -> Iterator[Any]:
        conn = self.acquire(timeout=timeout)
        broken = False
        try:
            yield conn
        except BaseException as exc:
            if is_connection_error(exc) or _conn_is_dead(conn):
                broken = True
            elif not _rollback_ok(conn):
                broken = True
            raise
        else:
            if _conn_is_dead(conn):
                broken = True
            elif _conn_in_transaction(conn) and not _rollback_ok(conn):
                broken = True
        finally:
            self.release(conn, broken=broken)

    def close(self) -> None:
        to_close: list[Any] = []
        with self._cond:
            if self._closed:
                return
            self._closed = True
            while self._idle:
                to_close.append(self._idle.popleft())
            self._cond.notify_all()
        for conn in to_close:
            _close_quietly(conn)
