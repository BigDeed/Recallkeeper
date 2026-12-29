"""Regression tests for v0.4.2 Wave 1 server-security fixes (SS-1, SS-2, SS-3)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route
from starlette.testclient import TestClient

from recallkeeper_mcp.auth import generate_token
from recallkeeper_mcp.config import Settings, load_settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.oauth_store import MAX_GRANTS, OAuthStore
from recallkeeper_mcp.rate_limit import (
    _GLOBAL_AUTH_FAIL_KEY,
    RateLimitMiddleware,
    _trusted_client_ip,
)
from recallkeeper_mcp.server import build_http_app, create_mcp_server
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.token_admin import issue_token


def _disabled_embeddings() -> EmbeddingService:
    return EmbeddingService(model_name="disabled", enabled=False, _model=None)


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    os.chmod(path, 0o600)


def _pkce() -> tuple[str, str]:
    verifier = "v" * 43
    digest = hashlib.sha256(verifier.encode("utf-8")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return verifier, challenge


def _hidden(page: str, name: str) -> str:
    match = re.search(rf'name="{name}" value="([^"]+)"', page)
    assert match is not None
    return match.group(1)


def _req(host: str, xff: str | None) -> Request:
    headers = [(b"x-forwarded-for", xff.encode())] if xff is not None else []
    return Request({"type": "http", "method": "GET", "path": "/", "headers": headers, "client": (host, 50000)})


def test_ss1_health_respects_per_token_and_server_toolsets(tmp_path: Path) -> None:
    tok_file = tmp_path / "token"
    fleet_tok = generate_token()
    _write_token(tok_file, fleet_tok)
    tokens_dir = tmp_path / "tokens"
    issue_token("juno-bubbles", tokens_dir=tokens_dir, bots=["juno"], toolsets=["bubbles"])
    juno_tok = (tokens_dir / "juno-bubbles").read_text(encoding="utf-8").strip()
    issue_token("juno-admin", tokens_dir=tokens_dir, bots=["juno"], toolsets=["admin"])
    admin_tok = (tokens_dir / "juno-admin").read_text(encoding="utf-8").strip()

    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    try:
        store.remember("Visible fact", "fact", "juno", client_id="fleet")

        # Server registers all tools: bubbles token lacks stats; admin token has stats.
        cfg_all = Settings(
            data_dir=tmp_path,
            token_file=tok_file,
            tokens_dir=tokens_dir,
            host="127.0.0.1",
            port=47991,
            max_content_bytes=65536,
            rate_limit_per_minute=100,
            toolsets="all",
        )
        app_all = build_http_app(create_mcp_server(cfg_all, store), cfg_all, store)
        with TestClient(app_all, base_url="http://127.0.0.1:47991") as client:
            r_bub = client.get("/health", headers={"Authorization": f"Bearer {juno_tok}"})
            assert r_bub.status_code == 200
            assert "by_bot" not in r_bub.json()
            assert r_bub.json()["ok"] is True

            r_adm = client.get("/health", headers={"Authorization": f"Bearer {admin_tok}"})
            assert r_adm.status_code == 200
            assert r_adm.json()["by_bot"] == {"juno": 1}

            r_fleet = client.get("/health", headers={"Authorization": f"Bearer {fleet_tok}"})
            assert r_fleet.status_code == 200
            assert r_fleet.json()["by_bot"] == {"juno": 1}

        # Server registers core only: even fleet token gets liveness only on /health.
        # Use a fresh MemoryStore because exiting TestClient above closed the first store.
        store2 = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
        try:
            cfg_core = Settings(
                data_dir=tmp_path,
                token_file=tok_file,
                tokens_dir=tokens_dir,
                host="127.0.0.1",
                port=47992,
                max_content_bytes=65536,
                rate_limit_per_minute=100,
                toolsets="core",
            )
            app_core = build_http_app(create_mcp_server(cfg_core, store2), cfg_core, store2)
            with TestClient(app_core, base_url="http://127.0.0.1:47992") as client:
                r_core = client.get("/health", headers={"Authorization": f"Bearer {fleet_tok}"})
                assert r_core.status_code == 200
                assert "by_bot" not in r_core.json()
                assert r_core.json()["ok"] is True
        finally:
            store2.close()
    finally:
        store.close()


def test_ss1_health_respects_oauth_token_toolsets(tmp_path: Path) -> None:
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    tokens_dir = tmp_path / "tokens"
    issue_token("juno-core", tokens_dir=tokens_dir, bots=["juno"], toolsets=["core"])
    juno_tok = (tokens_dir / "juno-core").read_text(encoding="utf-8").strip()

    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    try:
        store.remember("Fact", "fact", "juno", client_id="fleet")
        cfg = Settings(
            data_dir=tmp_path,
            token_file=tok_file,
            tokens_dir=tokens_dir,
            host="127.0.0.1",
            port=47993,
            max_content_bytes=65536,
            rate_limit_per_minute=100,
            oauth_enabled=True,
            oauth_issuer="http://127.0.0.1:47993",
            oauth_resource="http://127.0.0.1:47993",
            toolsets="all",
        )
        app = build_http_app(create_mcp_server(cfg, store), cfg, store)
        with TestClient(app, base_url="http://127.0.0.1:47993") as client:
            cid = client.post("/register", json={"redirect_uris": ["http://localhost:8080/cb"]}).json()["client_id"]
            verifier, challenge = _pkce()
            page = client.get(
                "/authorize",
                params={
                    "client_id": cid,
                    "redirect_uri": "http://localhost:8080/cb",
                    "response_type": "code",
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                    "resource": "http://127.0.0.1:47993",
                },
            ).text
            txn_id = _hidden(page, "txn")
            csrf = _hidden(page, "csrf")
            redir = client.post(
                "/authorize",
                data={"txn": txn_id, "csrf": csrf, "bot": "juno-core", "proof": juno_tok},
                follow_redirects=False,
            )
            code_match = re.search(r"code=([^&]+)", redir.headers["location"])
            assert code_match is not None
            code = code_match.group(1)
            access = client.post(
                "/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": cid,
                    "code": code,
                    "redirect_uri": "http://localhost:8080/cb",
                    "code_verifier": verifier,
                    "resource": "http://127.0.0.1:47993",
                },
            ).json()["access_token"]
            resp = client.get("/health", headers={"Authorization": f"Bearer {access}"})
            assert resp.status_code == 200
            assert "by_bot" not in resp.json()
            assert resp.json()["ok"] is True
    finally:
        store.close()


def test_ss2_purge_removes_revoked_expired_and_abandoned_grants(tmp_path: Path) -> None:
    store = OAuthStore(tmp_path, access_ttl=10, code_ttl=10, refresh_ttl=10)
    client = store.register_client(
        {"redirect_uris": ["http://localhost:8080/cb"], "grant_types": ["authorization_code", "refresh_token"]}
    )
    verifier, challenge = _pkce()

    # Seed MAX_GRANTS stale grants (mix of revoked, expired tokens_valid_until, and abandoned).
    data = store._read()
    assert data is not None
    now = time.time()
    for i in range(MAX_GRANTS):
        gid = f"stale-{i}"
        if i % 3 == 0:
            data["grants"][gid] = {
                "id": gid,
                "oauth_client_id": client["client_id"],
                "bot_client_id": "juno",
                "redirect_uri": "http://localhost:8080/cb",
                "resource": "https://example.com",
                "created_at": int(now - 100),
                "revoked": True,
                "revoked_at": int(now - 11),
            }
        elif i % 3 == 1:
            data["grants"][gid] = {
                "id": gid,
                "oauth_client_id": client["client_id"],
                "bot_client_id": "juno",
                "redirect_uri": "http://localhost:8080/cb",
                "resource": "https://example.com",
                "created_at": int(now - 100),
                "revoked": False,
                "tokens_valid_until": int(now - 1),
            }
        else:
            data["grants"][gid] = {
                "id": gid,
                "oauth_client_id": client["client_id"],
                "bot_client_id": "juno",
                "redirect_uri": "http://localhost:8080/cb",
                "resource": "https://example.com",
                "created_at": int(now - 11),
                "revoked": False,
            }
    store._write(data)

    # A new sign-in succeeds because _purge clears all stale grants.
    txn = store.create_transaction(
        {
            "client_id": client["client_id"],
            "redirect_uri": "http://localhost:8080/cb",
            "code_challenge": challenge,
            "state": "s",
            "resource": "https://example.com",
        }
    )
    code = store.issue_code(txn["id"], "juno")
    assert code is not None
    ex = store.exchange_code(
        client_id=client["client_id"],
        code=code,
        redirect_uri="http://localhost:8080/cb",
        code_verifier=verifier,
        resource="https://example.com",
        expected_resource="https://example.com",
    )
    assert ex["ok"] is True

    # Rotate once and ensure the grant and rotated tombstone are kept while live.
    rot = store.exchange_refresh(
        client_id=client["client_id"],
        refresh_token=ex["refresh_token"],
        resource="https://example.com",
        expected_resource="https://example.com",
    )
    assert rot["ok"] is True
    raw = json.loads(store.path.read_text(encoding="utf-8"))
    assert len(raw["grants"]) == 1

    # Replay revokes the grant; tokens drop immediately, revoked grant stays visible during retention,
    # and is purged once refresh_ttl elapses.
    replay = store.exchange_refresh(
        client_id=client["client_id"],
        refresh_token=ex["refresh_token"],
        resource="https://example.com",
        expected_resource="https://example.com",
    )
    assert replay["ok"] is False
    assert store.verify_access(rot["access_token"]) is None
    raw_after = json.loads(store.path.read_text(encoding="utf-8"))
    assert raw_after["tokens"] == {}
    assert len(raw_after["grants"]) == 1
    assert next(iter(raw_after["grants"].values()))["revoked"] is True
    with patch("recallkeeper_mcp.oauth_store._now", return_value=time.time() + 100):
        store.verify_access("missing")
    assert json.loads(store.path.read_text(encoding="utf-8"))["grants"] == {}

    # Also verify an unused live code retains its grant until code_ttl expires.
    txn2 = store.create_transaction(
        {
            "client_id": client["client_id"],
            "redirect_uri": "http://localhost:8080/cb",
            "code_challenge": challenge,
            "state": "s2",
            "resource": "https://example.com",
        }
    )
    assert store.issue_code(txn2["id"], "juno") is not None
    assert len(json.loads(store.path.read_text(encoding="utf-8"))["grants"]) == 1
    with patch("recallkeeper_mcp.oauth_store._now", return_value=time.time() + 100):
        store.verify_access("missing")
    assert json.loads(store.path.read_text(encoding="utf-8"))["grants"] == {}


def test_ss3_trust_proxy_setting_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECALLKEEPER_TRUST_PROXY", raising=False)
    monkeypatch.delenv("NEURALINK_TRUST_PROXY", raising=False)
    assert load_settings().trust_proxy is False

    monkeypatch.setenv("RECALLKEEPER_TRUST_PROXY", "1")
    assert load_settings().trust_proxy is True

    # Default trust_proxy=False ignores XFF even from loopback.
    assert _trusted_client_ip(_req("127.0.0.1", "203.0.113.9")) == "127.0.0.1"
    # With trust_proxy=True, invalid XFF falls back to peer; valid IPv4/IPv6 accepted.
    assert _trusted_client_ip(_req("127.0.0.1", "global:auth_fail"), trust_proxy=True) == "127.0.0.1"
    assert _trusted_client_ip(_req("127.0.0.1", "not-an-ip"), trust_proxy=True) == "127.0.0.1"
    assert _trusted_client_ip(_req("127.0.0.1", "1.2.3.4, 2001:0db8::1"), trust_proxy=True) == "2001:db8::1"
    # Non-loopback peer still ignores XFF even with trust_proxy=True.
    assert _trusted_client_ip(_req("198.51.100.2", "203.0.113.9"), trust_proxy=True) == "198.51.100.2"


def test_ss3_no_global_auth_fail_collision_and_max_keys_cap() -> None:
    async def ok(_: Request) -> Response:
        return Response("ok", status_code=200)

    async def unauth(_: Request) -> Response:
        return Response("nope", status_code=401)

    app = Starlette(routes=[Route("/ok", ok), Route("/auth", unauth)])
    app.add_middleware(RateLimitMiddleware, max_per_minute=2, trust_proxy=True, max_keys=10)
    with TestClient(app, client=("127.0.0.1", 55555)) as client:
        # Spoofed global:auth_fail falls back to loopback peer and never touches _GLOBAL_AUTH_FAIL_KEY.
        assert client.get("/ok", headers={"X-Forwarded-For": _GLOBAL_AUTH_FAIL_KEY}).status_code == 200
        assert client.get("/ok", headers={"X-Forwarded-For": _GLOBAL_AUTH_FAIL_KEY}).status_code == 200
        assert client.get("/auth", headers={"X-Forwarded-For": "203.0.113.1"}).status_code == 401
        assert client.get("/auth", headers={"X-Forwarded-For": "203.0.113.2"}).status_code == 401
        # Third 401 triggers the real global auth-fail limit.
        assert client.get("/auth", headers={"X-Forwarded-For": "203.0.113.3"}).status_code == 429

    # Even if client.host itself equals _GLOBAL_AUTH_FAIL_KEY, dispatch namespaces it.
    app2 = Starlette(routes=[Route("/ok", ok), Route("/auth", unauth)])
    app2.add_middleware(RateLimitMiddleware, max_per_minute=2, trust_proxy=False, max_keys=5)
    with TestClient(app2, client=(_GLOBAL_AUTH_FAIL_KEY, 55555)) as client2:
        assert client2.get("/ok").status_code == 200
        assert client2.get("/ok").status_code == 200
        assert client2.get("/ok").status_code == 429

    # max_keys caps distinct tracked client buckets in memory.
    app3 = Starlette(routes=[Route("/ok", ok)])
    app3.add_middleware(RateLimitMiddleware, max_per_minute=5, trust_proxy=True, max_keys=2)
    with TestClient(app3, client=("127.0.0.1", 55555)) as client3:
        assert client3.get("/ok", headers={"X-Forwarded-For": "203.0.113.10"}).status_code == 200
        assert client3.get("/ok", headers={"X-Forwarded-For": "203.0.113.11"}).status_code == 200
        assert client3.get("/ok", headers={"X-Forwarded-For": "203.0.113.12"}).status_code == 429


def test_ss3_oauth_service_respects_trust_proxy(tmp_path: Path) -> None:
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    try:
        cfg = Settings(
            data_dir=tmp_path,
            token_file=tok_file,
            tokens_dir=tmp_path / "tokens",
            host="127.0.0.1",
            port=47994,
            max_content_bytes=65536,
            rate_limit_per_minute=100,
            oauth_enabled=True,
            oauth_issuer="http://127.0.0.1:47994",
            oauth_resource="http://127.0.0.1:47994",
            oauth_failure_limit=2,
            trust_proxy=False,
        )
        app = build_http_app(create_mcp_server(cfg, store), cfg, store)
        with TestClient(app, base_url="http://127.0.0.1:47994", client=("127.0.0.1", 55555)) as client:
            cid = client.post("/register", json={"redirect_uris": ["http://localhost:8080/cb"]}).json()["client_id"]
            _, challenge = _pkce()
            page = client.get(
                "/authorize",
                params={
                    "client_id": cid,
                    "redirect_uri": "http://localhost:8080/cb",
                    "response_type": "code",
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                    "resource": "http://127.0.0.1:47994",
                },
            ).text
            txn_id = _hidden(page, "txn")
            csrf = _hidden(page, "csrf")
            r1 = client.post(
                "/authorize",
                data={"txn": txn_id, "csrf": csrf, "bot": "juno", "proof": "bad-proof"},
                headers={"X-Forwarded-For": "203.0.113.1"},
            )
            assert r1.status_code == 403
            csrf2 = _hidden(r1.text, "csrf")
            r2 = client.post(
                "/authorize",
                data={"txn": txn_id, "csrf": csrf2, "bot": "juno", "proof": "bad-proof"},
                headers={"X-Forwarded-For": "203.0.113.2"},
            )
            # Same loopback peer despite varying XFF -> hits oauth_failure_limit=2.
            assert r2.status_code == 429
    finally:
        store.close()
