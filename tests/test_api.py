from __future__ import annotations

import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from recallkeeper_mcp import __version__
from recallkeeper_mcp.auth import generate_token, read_token_file
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.server import build_app


def _mcp_initialize_payload() -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }


def _start_server(settings: Settings):
    mcp, _ = build_app(settings)
    app = mcp.streamable_http_app()
    config = uvicorn.Config(app, host=settings.host, port=settings.port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(50):
        try:
            httpx.get(f"http://{settings.host}:{settings.port}/health", timeout=0.5)
            break
        except Exception:
            time.sleep(0.1)
    else:
        pytest.fail("server did not start")
    return server, thread


@pytest.fixture
def live_server(tmp_data: Path):
    token = read_token_file(tmp_data / "token")
    settings = Settings(
        data_dir=tmp_data,
        token_file=tmp_data / "token",
        host="127.0.0.1",
        port=47999,
        max_content_bytes=65536,
        rate_limit_per_minute=1000,
    )
    server, thread = _start_server(settings)
    yield f"http://{settings.host}:{settings.port}", token
    server.should_exit = True
    thread.join(timeout=5)


def test_health_no_auth(live_server) -> None:
    """/health needs no token, so it says only that the server is up: no counts at all."""
    base, _ = live_server
    resp = httpx.get(f"{base}/health")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"ok", "version", "embeddings_enabled", "database_present"}
    assert body["ok"] is True
    assert body["version"] == __version__
    assert isinstance(body["embeddings_enabled"], bool)


def test_health_with_bearer_adds_scoped_stats(live_server) -> None:
    base, token = live_server
    bad = httpx.get(f"{base}/health", headers={"Authorization": "Bearer wrong"}).json()
    assert set(bad) == {"ok", "version", "embeddings_enabled", "database_present"}
    body = httpx.get(f"{base}/health", headers={"Authorization": f"Bearer {token}"}).json()
    assert body["ok"] is True and body["version"] == __version__
    assert len(body) > 4 and body["database_present"] is True


def test_mcp_auth_rejection(live_server) -> None:
    base, token = live_server
    payload = _mcp_initialize_payload()
    no_auth = httpx.post(f"{base}/mcp", json=payload)
    assert no_auth.status_code == 401
    www = no_auth.headers.get("www-authenticate", "")
    assert www.startswith("Bearer")
    assert "resource_metadata" not in www.lower()
    bad = httpx.post(
        f"{base}/mcp",
        json=payload,
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert bad.status_code == 401
    assert "resource_metadata" not in bad.headers.get("www-authenticate", "").lower()
    meta = httpx.get(f"{base}/.well-known/oauth-protected-resource/mcp")
    assert meta.status_code == 404
    ok = httpx.post(
        f"{base}/mcp",
        json=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/event-stream",
        },
    )
    assert ok.status_code not in (401, 403)


def test_mcp_auth_accepts_extra_token(tmp_data: Path) -> None:
    extra = generate_token()
    tokens_dir = tmp_data / "tokens"
    tokens_dir.mkdir(mode=0o700)
    tokens_dir.chmod(0o700)
    extra_file = tokens_dir / "claude-code"
    extra_file.write_text(extra + "\n", encoding="utf-8")
    extra_file.chmod(0o600)

    settings = Settings(
        data_dir=tmp_data,
        token_file=tmp_data / "token",
        tokens_dir=tokens_dir,
        host="127.0.0.1",
        port=47998,
        max_content_bytes=65536,
        rate_limit_per_minute=1000,
    )
    server, thread = _start_server(settings)
    try:
        payload = _mcp_initialize_payload()
        headers = {
            "Authorization": f"Bearer {extra}",
            "Accept": "application/json, text/event-stream",
        }
        ok = httpx.post(
            f"http://{settings.host}:{settings.port}/mcp", json=payload, headers=headers
        )
        assert ok.status_code not in (401, 403)
        primary = read_token_file(tmp_data / "token")
        headers["Authorization"] = f"Bearer {primary}"
        ok_primary = httpx.post(
            f"http://{settings.host}:{settings.port}/mcp", json=payload, headers=headers
        )
        assert ok_primary.status_code not in (401, 403)
    finally:
        server.should_exit = True
        thread.join(timeout=5)
