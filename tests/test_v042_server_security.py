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
from recallkeeper_mcp.client_policy import get_policy, install_policies, pin_policy
from recallkeeper_mcp.config import Settings, load_settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.oauth_config import OAuthConfigError, normalize_public_url, redirect_allowed
from recallkeeper_mcp.oauth_flow import AttemptLimiter
from recallkeeper_mcp.oauth_store import MAX_GRANTS, MAX_TRANSACTIONS, OAuthLimit, OAuthStore
from recallkeeper_mcp.ingest import ingest_inbox
from recallkeeper_mcp.secrets_guard import find_secret
from recallkeeper_mcp.rate_limit import (
    _GLOBAL_AUTH_FAIL_KEY,
    RateLimitMiddleware,
    _trusted_client_ip,
)
from recallkeeper_mcp.server import _open_store, build_http_app, create_mcp_server, stdio_policies
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.token_admin import issue_token, revoke_token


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
    # verify_access is read-only (SS-5); next _mutate purges the revoked grant's tokens.
    store._mutate(lambda _data: None)
    raw_after = json.loads(store.path.read_text(encoding="utf-8"))
    assert raw_after["tokens"] == {}
    assert len(raw_after["grants"]) == 1
    assert next(iter(raw_after["grants"].values()))["revoked"] is True
    with patch("recallkeeper_mcp.oauth_store._now", return_value=time.time() + 100):
        # verify_access is read-only (SS-5); trigger _purge via _mutate.
        store._mutate(lambda _data: None)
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
        store._mutate(lambda _data: None)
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


def test_ss4_attempt_limiter_prunes_sweeps_and_caps_keys() -> None:
    lim = AttemptLimiter(limit=5, window=0.02, max_keys=10, sweep_interval=0.02)
    for i in range(10):
        assert lim.reached(f"10.0.0.{i}") is False
    assert lim._hits == {}

    for i in range(10):
        lim.add(f"10.0.0.{i}")
    assert len(lim._hits) == 10
    # At max_keys, an unknown key fails closed rather than expanding _hits.
    assert lim.reached("10.0.0.99") is True
    lim.add("10.0.0.99")
    assert len(lim._hits) == 10

    time.sleep(0.03)
    assert lim.reached("10.0.0.99") is False
    assert lim._hits == {}


def test_ss5_oauth_store_reads_non_mutating_and_fail_closed(tmp_path: Path) -> None:
    store = OAuthStore(tmp_path, access_ttl=3600, code_ttl=60, refresh_ttl=3600)
    client = store.register_client(
        {"redirect_uris": ["http://localhost:8080/cb"], "grant_types": ["authorization_code", "refresh_token"]}
    )
    os.chmod(store.directory, 0o500)
    try:
        before_mode = store.directory.stat().st_mode & 0o777
        before_ino = store.path.stat().st_ino
        with patch.object(store, "_write", side_effect=AssertionError("read path wrote state.json")):
            assert store.get_client(client["client_id"]) is not None
            assert store.get_transaction("missing") is None
            assert store.verify_access("missing") is None
            assert store.list_grants() == []
        assert (store.directory.stat().st_mode & 0o777) == before_mode
        assert store.path.stat().st_ino == before_ino
    finally:
        os.chmod(store.directory, 0o700)

    # Corrupt non-dict top-level key fails closed instead of wiping state.json.
    raw = json.loads(store.path.read_text(encoding="utf-8"))
    raw["grants"] = "CORRUPT"
    store.path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        store.verify_access("anything")
    with pytest.raises(ValueError, match="unreadable"):
        store.list_grants()
    with pytest.raises(ValueError, match="unreadable"):
        store.register_client(
            {"redirect_uris": ["http://localhost:8080/cb"], "grant_types": ["authorization_code", "refresh_token"]}
        )
    assert json.loads(store.path.read_text(encoding="utf-8"))["grants"] == "CORRUPT"


def test_ss6_chunked_oauth_bodies_rejected_with_413(tmp_path: Path) -> None:
    import asyncio
    import httpx

    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    try:
        cfg = Settings(
            data_dir=tmp_path,
            token_file=tok_file,
            tokens_dir=tmp_path / "tokens",
            host="127.0.0.1",
            port=47995,
            max_content_bytes=65536,
            rate_limit_per_minute=100,
            oauth_enabled=True,
            oauth_issuer="http://127.0.0.1:47995",
            oauth_resource="http://127.0.0.1:47995",
        )
        app = build_http_app(create_mcp_server(cfg, store), cfg, store)

        async def run() -> None:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:47995") as c:
                big_json = json.dumps({"redirect_uris": ["http://localhost:8080/cb"], "pad": "x" * 20000}).encode()
                big_form = ("grant_type=refresh_token&client_id=x&pad=" + "y" * 20000).encode()

                async def chunks(payload: bytes):
                    for i in range(0, len(payload), 4096):
                        yield payload[i : i + 4096]

                r_reg = await c.post("/register", content=chunks(big_json), headers={"Content-Type": "application/json"})
                assert r_reg.status_code == 413
                r_tok = await c.post(
                    "/token",
                    content=chunks(big_form),
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                assert r_tok.status_code == 413
                r_auth = await c.post(
                    "/authorize",
                    content=chunks(big_form),
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                assert r_auth.status_code == 413

        asyncio.run(run())
    finally:
        store.close()


def test_ss7_refresh_checks_client_policy_and_revokes(tmp_path: Path) -> None:
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    tokens_dir = tmp_path / "tokens"
    issue_token("juno-ref", tokens_dir=tokens_dir, bots=["juno"], toolsets=["core"])
    juno_tok = (tokens_dir / "juno-ref").read_text(encoding="utf-8").strip()

    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    try:
        cfg = Settings(
            data_dir=tmp_path,
            token_file=tok_file,
            tokens_dir=tokens_dir,
            host="127.0.0.1",
            port=47996,
            max_content_bytes=65536,
            rate_limit_per_minute=100,
            oauth_enabled=True,
            oauth_issuer="http://127.0.0.1:47996",
            oauth_resource="http://127.0.0.1:47996",
        )
        app = build_http_app(create_mcp_server(cfg, store), cfg, store)
        with TestClient(app, base_url="http://127.0.0.1:47996") as client:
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
                    "resource": "http://127.0.0.1:47996",
                },
            ).text
            redir = client.post(
                "/authorize",
                data={"txn": _hidden(page, "txn"), "csrf": _hidden(page, "csrf"), "bot": "juno-ref", "proof": juno_tok},
                follow_redirects=False,
            )
            code_match = re.search(r"code=([^&]+)", redir.headers["location"])
            assert code_match is not None
            toks = client.post(
                "/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": cid,
                    "code": code_match.group(1),
                    "redirect_uri": "http://localhost:8080/cb",
                    "code_verifier": verifier,
                    "resource": "http://127.0.0.1:47996",
                },
            ).json()

            (tokens_dir / "juno-ref.policy.json").write_text("{bad json", encoding="utf-8")
            (tokens_dir / "juno-ref").unlink()
            with patch("recallkeeper_mcp.auth._now", return_value=time.monotonic() + 100):
                r_ref = client.post(
                    "/token",
                    data={
                        "grant_type": "refresh_token",
                        "client_id": cid,
                        "refresh_token": toks["refresh_token"],
                        "resource": "http://127.0.0.1:47996",
                    },
                )
            assert r_ref.status_code == 400
            assert "access_token" not in r_ref.json()
            grants = OAuthStore(tmp_path, create=False).list_grants()
            assert grants and grants[0]["revoked"] is True
    finally:
        store.close()


@pytest.mark.parametrize(
    "sample",
    [
        "-----BEGIN PGP PRIVATE KEY BLOCK-----\nVersion: GnuPG",
        "creds: " + "AS" + "IA1234567890ABCDEF",
        "stripe key " + "sk_" + "live_51H8abcd1234567890efghijkl",
        "rk_" + "live_51H8abcd1234567890efghijkl",
        "token " + "gl" + "pat-abcdefghijklmnopqrst",
        "hf" + "_abcdefghijklmnopqrstuvwxyz12345678",
        "xa" + "pp-1-A0123456789-1234567890123-abcdef0123456789",
        "xox" + "e-1-abcd1234567890efgh",
        '{"password": "MySecretPassword1!"}',
        '{"api_key": "abc123def456ghi789"}',
        '{"client_secret": "s3cr3tValue123456789"}',
        "password:\nMySecretPassword1!",
        "password: correcthorsebatterystaple",
        "passphrase: my-secret-passphrase-123!",
        "pw=MySecret123!",
        "my number is 123 45 6789",
        "123.45.6789",
        "4111.1111.1111.1111",
    ],
)
def test_ss8_secrets_guard_catches_bypasses(sample: str) -> None:
    assert find_secret(sample) is not None


@pytest.mark.parametrize(
    "safe",
    [
        "the Wi-Fi password is in the password manager",
        "the password is forgotten",
        "the password is stored in 1Password",
        "UUID 550e8400-e29b-41d4-a716-446655440000",
        "call 478-319-7579 tomorrow",
        "date 2026-12-29",
        "order 1234567890123 shipped",
    ],
)
def test_ss8_secrets_guard_no_false_positives(safe: str) -> None:
    assert find_secret(safe) is None


def test_ss8_source_ref_cards_and_ingest_redaction(tmp_path: Path) -> None:
    assert find_secret("chat:4111111111111111", cards=False) is None
    assert find_secret("visa 4111-1111-1111-1111", cards=False) == "card number"
    assert find_secret("card 4111111111111111", cards=False) == "card number"
    assert find_secret("4111.1111.1111.1111", cards=False) == "card number"

    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    try:
        from recallkeeper_mcp.secrets_guard import SecretFound

        with pytest.raises(SecretFound):
            store.remember_detailed("paid bill", "fact", "juno", source_ref="visa 4111-1111-1111-1111")
        with pytest.raises(SecretFound):
            store.remember_detailed('{"password": "MySecretPassword1!"}', "fact", "juno")
        with pytest.raises(SecretFound):
            store.add_entity("Svc", "thing", description='{"api_key": "abc123def456ghi789"}')

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        (inbox / "juno__notes.jsonl").write_text(
            '{"content": "password: SuperSecret123!", "source_ref": "note-1", "source_bot": "juno"}\n',
            encoding="utf-8",
        )
        ingest_inbox(store, inbox)
        rej = list((inbox / "rejected").glob("*.items.jsonl"))
        assert rej
        text = rej[0].read_text(encoding="utf-8")
        assert "SuperSecret123!" not in text
        rec = json.loads(text.splitlines()[0])
        assert rec["item"] == {"redacted": True}
    finally:
        store.close()


def test_ss9_register_rejects_unhashable_grant_and_response_types(tmp_path: Path) -> None:
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    try:
        cfg = Settings(
            data_dir=tmp_path,
            token_file=tok_file,
            tokens_dir=tmp_path / "tokens",
            host="127.0.0.1",
            port=47997,
            max_content_bytes=65536,
            rate_limit_per_minute=100,
            oauth_enabled=True,
            oauth_issuer="http://127.0.0.1:47997",
            oauth_resource="http://127.0.0.1:47997",
        )
        app = build_http_app(create_mcp_server(cfg, store), cfg, store)
        with TestClient(app, base_url="http://127.0.0.1:47997") as client:
            r1 = client.post(
                "/register",
                json={"redirect_uris": ["http://localhost:8080/cb"], "grant_types": [{}]},
            )
            assert r1.status_code == 400
            r2 = client.post(
                "/register",
                json={"redirect_uris": ["http://localhost:8080/cb"], "response_types": [{}]},
            )
            assert r2.status_code == 400
    finally:
        store.close()


def test_ss10_create_transaction_refuses_to_evict_live_pending(tmp_path: Path) -> None:
    store = OAuthStore(tmp_path, access_ttl=3600, code_ttl=60, refresh_ttl=3600)
    cl = store.register_client(
        {"redirect_uris": ["http://localhost:8080/cb"], "grant_types": ["authorization_code", "refresh_token"]}
    )
    _, challenge = _pkce()
    record = {
        "client_id": cl["client_id"],
        "redirect_uri": "http://localhost:8080/cb",
        "code_challenge": challenge,
        "state": "victim",
        "resource": "https://example.com",
    }
    victim = store.create_transaction(record)
    for _ in range(MAX_TRANSACTIONS - 1):
        store.create_transaction(record)
    with pytest.raises(OAuthLimit, match="transactions"):
        store.create_transaction(record)
    assert store.get_transaction(victim["id"]) is not None


def test_ss11_oauth_config_port_and_control_char_validation() -> None:
    with pytest.raises(OAuthConfigError):
        normalize_public_url("https://example.com:99999", what="ISSUER")
    with pytest.raises(OAuthConfigError):
        normalize_public_url("https://example.com:abc", what="ISSUER")
    patterns = ("http://localhost:*",)
    assert redirect_allowed("http://localhost:abc/cb", patterns) is False
    assert redirect_allowed("http://localhost:99999/cb", patterns) is False
    assert redirect_allowed("http://localhost:8080/cb\x7f", patterns) is False
    assert redirect_allowed("http://localhost:8080/cb\x0b", patterns) is False
    assert redirect_allowed("http://localhost:8080/cb", patterns) is True


def test_ss12_revoke_same_second_and_issue_private_staging(tmp_path: Path) -> None:
    tokens = tmp_path / "tokens"
    issue_token("juno", tokens_dir=tokens, bots=["juno"])
    first = revoke_token("juno", tokens_dir=tokens)["moved_to"]
    issue_token("juno", tokens_dir=tokens, bots=["juno"])
    second = revoke_token("juno", tokens_dir=tokens)["moved_to"]
    assert first != second
    assert first.is_dir() and second.is_dir()

    modes: list[int] = []
    real_open = os.open

    def spy_open(path, flags, mode=0o777, *args, **kwargs):
        if ".tmp." in str(path):
            modes.append(mode & 0o777)
        return real_open(path, flags, mode, *args, **kwargs)

    with patch("recallkeeper_mcp.token_admin.os.open", side_effect=spy_open):
        issue_token("juno", tokens_dir=tokens, bots=["juno"])
    assert modes and all(m == 0o600 for m in modes)


def test_ss13_pin_policy_survives_registry_removal(tmp_path: Path) -> None:
    from recallkeeper_mcp.auth import FileTokenVerifier

    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    tokens_dir = tmp_path / "tokens"
    issue_token("juno", tokens_dir=tokens_dir, bots=["juno"])
    verifier = FileTokenVerifier(tok_file, tokens_dir)
    install_policies(verifier.policies)
    pinned = get_policy("juno")

    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    try:
        (tokens_dir / "juno").unlink()
        verifier.refresh(force=True)
        with pytest.raises(RuntimeError, match="No policy installed"):
            get_policy("juno")
        with pin_policy(pinned):
            assert get_policy("juno") is pinned
            assert store.recall("hi", viewer="juno", client_id="juno") == []
            assert store.ask("hi", viewer="juno", client_id="juno")["status"] == "ok"
        with pytest.raises(RuntimeError, match="No policy installed"):
            get_policy("juno")
    finally:
        store.close()


def test_vs1_open_store_preserves_full_recall_floor(tmp_path: Path) -> None:
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    cfg = Settings(
        data_dir=tmp_path,
        token_file=tok_file,
        tokens_dir=tmp_path / "tokens",
        host="127.0.0.1",
        port=47998,
        max_content_bytes=65536,
        rate_limit_per_minute=100,
        recall_min_cosine=0.77,
        recall_soft_cosine=0.71,
        recall_min_z=4.2,
        recall_hub_z=3.7,
    )
    store = MemoryStore(cfg.db_path, _disabled_embeddings(), allow_create=True)
    store.close()
    with patch("recallkeeper_mcp.server.EmbeddingService.create", return_value=_disabled_embeddings()):
        opened = _open_store(cfg)
    try:
        assert (
            opened.recall_floor.hard,
            opened.recall_floor.soft,
            opened.recall_floor.min_z,
            opened.recall_floor.hub_z,
        ) == (0.77, 0.71, 4.2, 3.7)
    finally:
        opened.close()


def test_vs2_stdio_policies_rejects_traversal_and_symlink_escape(tmp_path: Path) -> None:
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir(mode=0o700)
    has_symlink = True
    try:
        (tokens_dir / "escape").symlink_to(tok_file)
    except OSError:
        has_symlink = False
    cfg = Settings(
        data_dir=tmp_path,
        token_file=tok_file,
        tokens_dir=tokens_dir,
        host="127.0.0.1",
        port=47999,
        max_content_bytes=65536,
        rate_limit_per_minute=100,
    )
    bad_names = ["../token", "..\\token", "sub/bot", "..", ".", "/etc/passwd"]
    if has_symlink:
        bad_names.append("escape")
    for bad in bad_names:
        with pytest.raises(ValueError):
            stdio_policies(cfg, client_id=bad)
