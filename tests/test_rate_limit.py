from __future__ import annotations

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route
from starlette.testclient import TestClient


from recallkeeper_mcp.rate_limit import (
    RateLimitMiddleware,
    _GLOBAL_AUTH_FAIL_KEY,
    _trusted_client_ip,
)


async def ok(_: Request) -> Response:
    return Response("ok", status_code=200)


async def unauthorized(_: Request) -> Response:
    return Response("nope", status_code=401)


def _app(handler, *, trust_proxy: bool = False) -> Starlette:
    app = Starlette(routes=[Route("/", handler)])
    app.add_middleware(RateLimitMiddleware, max_per_minute=3, trust_proxy=trust_proxy)
    return app


def test_rotating_bearer_tokens_share_ip_bucket() -> None:
    app = _app(ok)
    client = TestClient(app)
    tokens = [
        "aaaa-token-value-00000000000001",
        "bbbb-token-value-00000000000002",
        "cccc-token-value-00000000000003",
        "dddd-token-value-00000000000004",
    ]
    for tok in tokens[:3]:
        r = client.get("/", headers={"Authorization": f"Bearer {tok}"})
        assert r.status_code == 200
    r = client.get("/", headers={"Authorization": f"Bearer {tokens[3]}"})
    assert r.status_code == 429


def test_global_auth_fail_bucket() -> None:
    app = _app(unauthorized)
    client = TestClient(app)
    for _ in range(3):
        assert client.get("/").status_code == 401
    assert client.get("/").status_code == 429


def _request(client_host: str, xff: str | None) -> Request:
    headers: list[tuple[bytes, bytes]] = []
    if xff is not None:
        headers.append((b"x-forwarded-for", xff.encode()))
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": headers,
        "client": (client_host, 50000),
    }
    return Request(scope)


def test_trusted_proxy_uses_rightmost_xff() -> None:
    req = _request("127.0.0.1", "spoof-a, spoof-b, 203.0.113.9")
    assert _trusted_client_ip(req, trust_proxy=True) == "203.0.113.9"


def test_non_loopback_peer_ignores_xff() -> None:
    req = _request("198.51.100.2", "attacker-fake, 203.0.113.9")
    assert _trusted_client_ip(req) == "198.51.100.2"


def test_rotating_spoofed_leftmost_xff_share_one_bucket() -> None:
    app = _app(ok, trust_proxy=True)
    client = TestClient(app, client=("127.0.0.1", 50000))
    real = "203.0.113.55"
    spoofs = ["rotate-1", "rotate-2", "rotate-3", "rotate-4"]
    for spoof in spoofs[:3]:
        r = client.get("/", headers={"X-Forwarded-For": f"{spoof}, {real}"})
        assert r.status_code == 200
    r = client.get("/", headers={"X-Forwarded-For": f"{spoofs[3]}, {real}"})
    assert r.status_code == 429


def test_non_loopback_ignores_rotating_xff() -> None:
    app = _app(ok)
    peer = "198.51.100.77"
    client = TestClient(app, client=(peer, 50000))
    for n in range(3):
        r = client.get(
            "/",
            headers={"X-Forwarded-For": f"fake-{n}, other-fake-{n}"},
        )
        assert r.status_code == 200
    assert client.get("/", headers={"X-Forwarded-For": "fake-3, other-fake-3"}).status_code == 429


def test_global_auth_fail_not_evicted_mid_window() -> None:
    import time

    app = _app(unauthorized)
    middleware = RateLimitMiddleware(app, max_per_minute=5)
    now = time.monotonic()
    middleware._record_hit(_GLOBAL_AUTH_FAIL_KEY, now)
    middleware._record_hit(_GLOBAL_AUTH_FAIL_KEY, now)
    middleware._evict_idle_keys(now)
    assert _GLOBAL_AUTH_FAIL_KEY in middleware._hits
    assert len(middleware._hits[_GLOBAL_AUTH_FAIL_KEY]) == 2