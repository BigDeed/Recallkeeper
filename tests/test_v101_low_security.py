"""Regression tests for v1.0.1 Wave 3 low-severity security fixes (L01, L03, L04)."""

from __future__ import annotations

from typing import Any

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from recallkeeper_mcp import server, site_profile
from recallkeeper_mcp.rate_limit import PostgresRateLimitBackend, RateLimitMiddleware


def test_l01_rate_limit_exempts_probes_and_uses_hashtextextended() -> None:
    seen_sql: list[str] = []

    class _Cur:
        def execute(self, sql: str, _params: tuple[Any, ...] = ()) -> None:
            seen_sql.append(" ".join(sql.split()))

        def fetchone(self) -> tuple[Any, ...]:
            return (0,)

    class _Conn:
        def cursor(self) -> _Cur:
            return _Cur()

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

        def close(self) -> None:
            return None

    backend = PostgresRateLimitBackend(
        "postgresql://svc:pw@db.example.test/rk", connect_fn=lambda _u: _Conn()
    )
    assert backend.check_and_record("ip:1.2.3.4", limit=5, now=1000.0) is True
    assert any("pg_advisory_xact_lock(hashtextextended(%s, 0))" in q for q in seen_sql)

    app = Starlette(
        routes=[
            Route("/livez", lambda _r: JSONResponse({"ok": True}), methods=["GET"]),
            Route("/readyz", lambda _r: JSONResponse({"ok": True}), methods=["GET"]),
            Route("/mcp", lambda _r: JSONResponse({"ok": True}), methods=["GET"]),
        ]
    )
    app.add_middleware(RateLimitMiddleware, max_per_minute=1)
    with TestClient(app) as client:
        for _ in range(5):
            assert client.get("/livez").status_code == 200
            assert client.get("/readyz").status_code == 200
        assert client.get("/mcp").status_code == 200
        assert client.get("/mcp").status_code == 429
        # Probes remain unthrottled even after /mcp hits 429.
        assert client.get("/livez").status_code == 200
        assert client.get("/readyz").status_code == 200


def test_l03_regex_safety_blocks_bounded_exponential_and_chained_unbounded() -> None:
    for bad in (
        r"(?:a?){22}a{22}",
        r"(?:a|a){20}b",
        r"(?:a|ab){10}",
        r"a*a*a*a*a*a*a*b",
        r"(?:a+)+$",
    ):
        with pytest.raises(site_profile.ProfileError):
            site_profile._check_regex_safety(bad, "dlp.patterns[0]")

    for good in (
        r"ACME-\d{4}-\d{4}",
        r"code [0-9a-f]{4}(?:-[0-9a-f]{4}){3}",
        r"\b[A-Z]{2,4}-[0-9]{4,8}\b",
        r"(?:foo|bar)+\d+",
        r"(?:foo|bar){20}",
        r"(?:[a-z]{2,4}-){3}",
        r"\w+-\w+-\w+-\w+",
    ):
        site_profile._check_regex_safety(good, "dlp.patterns[0]")


def test_l04_run_server_exits_2_on_value_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def bad_build() -> Any:
        raise ValueError("Unsupported RECALLKEEPER_DATABASE_URL scheme 'ftp'")

    monkeypatch.setattr(server, "build_app", bad_build)
    with pytest.raises(SystemExit) as exc:
        server.run_server()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Unsupported RECALLKEEPER_DATABASE_URL scheme" in err
