"""Optional OAuth 2.1 sign-in. Off by default; static bearer tokens stay valid either way.

Tokens in this file are generated in the test and never come from a real install.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from starlette.testclient import TestClient

from recallkeeper_mcp.auth import FileTokenVerifier, generate_token
from recallkeeper_mcp.cli import main
from recallkeeper_mcp.config import Settings, load_settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.oauth_config import (
    OAuthConfigError,
    discovery_paths,
    mount_prefixes,
    normalize_public_url,
    redirect_allowed,
)
from recallkeeper_mcp.oauth_store import OAuthStore
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.token_admin import revoke_token

ISSUER = "http://127.0.0.1:8765/mcp"
RESOURCE = ISSUER
CALLBACK = "https://claude.ai/api/mcp/auth_callback"
PLAIN_401 = 'Bearer error="invalid_token", error_description="Authentication required"'
METADATA = ISSUER + "/.well-known/oauth-protected-resource"
ACCEPT = "application/json, text/event-stream"
PROXY_PATHS = (
    "/mcp",
    "/mcp/authorize",
    "/mcp/token",
    "/mcp/register",
    "/mcp/.well-known/oauth-protected-resource",
    "/mcp/.well-known/oauth-authorization-server",
    "/mcp/.well-known/openid-configuration",
    "/.well-known/oauth-protected-resource",
    "/.well-known/oauth-protected-resource/mcp",
    "/.well-known/oauth-authorization-server",
    "/.well-known/oauth-authorization-server/mcp",
    "/.well-known/openid-configuration",
)


def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("utf-8")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return verifier, challenge


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(0o600)


def _parse_rpc(resp: Any) -> dict[str, Any]:
    ctype = resp.headers.get("content-type", "")
    if "text/event-stream" in ctype:
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                return json.loads(line[5:].strip())
        raise AssertionError(resp.text)
    return resp.json()


def _hidden(page: str, name: str) -> str:
    match = re.search(rf'name="{name}" value="([^"]+)"', page)
    assert match, page
    return match.group(1)


@dataclass
class World:
    data: Path
    http: TestClient
    tokens: dict[str, str]
    store: MemoryStore


@contextmanager
def world(tmp_path: Path, **overrides: Any) -> Iterator[World]:
    data = tmp_path / "oauthdata"
    data.mkdir()
    tokens_dir = data / "tokens"
    tokens_dir.mkdir()
    tokens_dir.chmod(0o700)
    values = {"fleet": generate_token(), "ro": generate_token()}
    primary = data / "token"
    _write_token(primary, values["fleet"])
    _write_token(tokens_dir / "ro", values["ro"])
    (tokens_dir / "ro.policy.json").write_text(
        json.dumps({"allowed_bots": ["claude-code"], "write": False}),
        encoding="utf-8",
    )
    fields: dict[str, Any] = dict(
        data_dir=data,
        token_file=primary,
        tokens_dir=tokens_dir,
        host="127.0.0.1",
        port=47911,
        max_content_bytes=65536,
        rate_limit_per_minute=1000,
        oauth_enabled=True,
        oauth_issuer=ISSUER,
        oauth_base_path="/mcp",
        oauth_failure_limit=8,
    )
    fields.update(overrides)
    settings = Settings(**fields)
    memory = MemoryStore(
        data / "recallkeeper.db",
        EmbeddingService(model_name="disabled", enabled=False, _model=None),
    )
    verifier = FileTokenVerifier(primary, tokens_dir)
    try:
        mcp = create_mcp_server(settings, memory, verifier=verifier)
        app = mcp.streamable_http_app()
        with TestClient(app, base_url="http://127.0.0.1") as http:
            yield World(data=data, http=http, tokens=values, store=memory)
    finally:
        memory.close()


def _register(http: TestClient, redirect: str = CALLBACK, **extra: Any) -> Any:
    body = {
        "redirect_uris": [redirect] if isinstance(redirect, str) else redirect,
        "token_endpoint_auth_method": "none",
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "client_name": "Example client",
    }
    body.update(extra)
    return http.post("/mcp/register", json=body)


def _authorize(
    http: TestClient,
    client_id: str,
    *,
    redirect: str = CALLBACK,
    resource: str = RESOURCE,
    state: str = "state-1",
    challenge: str | None = None,
    **extra: Any,
) -> tuple[Any, str]:
    verifier, made = _pkce()
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect,
        "code_challenge": challenge or made,
        "code_challenge_method": "S256",
        "resource": resource,
        "state": state,
    }
    params.update(extra)
    return http.get("/mcp/authorize", params=params, follow_redirects=False), verifier


def _submit(http: TestClient, page: str, bot: str, proof: str, **extra: Any) -> Any:
    data = {
        "txn": _hidden(page, "txn"),
        "csrf": _hidden(page, "csrf"),
        "bot": bot,
        "proof": proof,
    }
    data.update(extra)
    return http.post("/mcp/authorize", data=data, follow_redirects=False)


def _redeem(
    http: TestClient,
    client_id: str,
    code: str,
    verifier: str,
    *,
    redirect: str = CALLBACK,
    resource: str = RESOURCE,
    grant_type: str = "authorization_code",
) -> Any:
    data = {
        "grant_type": grant_type,
        "client_id": client_id,
        "redirect_uri": redirect,
        "resource": resource,
    }
    if grant_type == "refresh_token":
        data["refresh_token"] = code
    else:
        data["code"] = code
        data["code_verifier"] = verifier
    return http.post("/mcp/token", data=data)


def _code_from(location: str) -> tuple[str, dict[str, list[str]]]:
    parts = urlsplit(location)
    query = parse_qs(parts.query)
    return query["code"][0], query


def _init(http: TestClient, token: str | None, **headers: str) -> Any:
    extra = {"Accept": ACCEPT, "Content-Type": "application/json"}
    extra.update(headers)
    if token is not None:
        extra["Authorization"] = f"Bearer {token}"
    return http.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
        headers=extra,
    )


def _tool(http: TestClient, token: str, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
    assert _init(http, token).status_code == 200
    resp = http.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
        headers={
            "Accept": ACCEPT,
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    assert resp.status_code == 200, resp.text
    result = _parse_rpc(resp)["result"]
    text = " ".join(part.get("text", "") for part in result.get("content", []))
    return bool(result.get("isError")), text


def _sign_in(box: World, bot: str, proof: str, *, state: str = "state-1") -> dict[str, Any]:
    client_id = _register(box.http).json()["client_id"]
    page, verifier = _authorize(box.http, client_id, state=state)
    assert page.status_code == 200, page.text
    consent = _submit(
        box.http,
        page.text,
        bot,
        proof,
        redirect_uri="https://evil.example/steal",
    )
    assert consent.status_code == 302, consent.text
    assert consent.headers["location"].startswith(CALLBACK)
    assert "evil.example" not in consent.headers["location"]
    code, query = _code_from(consent.headers["location"])
    assert query["state"] == [state]
    token = _redeem(box.http, client_id, code, verifier)
    assert token.status_code == 200, token.text
    body = token.json()
    body["client_id"] = client_id
    body["code_verifier"] = verifier
    return body


def test_redirect_allowlist_rejects_lookalikes() -> None:
    patterns = (
        "https://claude.ai/api/mcp/auth_callback",
        "https://claude.com/api/mcp/auth_callback",
        "http://localhost:*",
        "http://127.0.0.1:*",
    )
    assert redirect_allowed("https://claude.ai/api/mcp/auth_callback", patterns)
    assert redirect_allowed("https://claude.com/api/mcp/auth_callback", patterns)
    assert redirect_allowed("http://127.0.0.1:9876/callback", patterns)
    assert redirect_allowed("http://localhost:3000/oauth/callback", patterns)
    assert not redirect_allowed("https://evil.example/callback", patterns)
    assert not redirect_allowed("https://claude.ai.evil.example/api/mcp/auth_callback", patterns)
    assert not redirect_allowed("http://evil.example/callback", patterns)
    assert not redirect_allowed("https://claude.ai/api/mcp/auth_callback#fragment", patterns)
    assert not redirect_allowed("https://user@claude.ai/api/mcp/auth_callback", patterns)
    assert not redirect_allowed("javascript:https://claude.ai/api/mcp/auth_callback", patterns)


def test_public_url_is_not_taken_from_a_host_header() -> None:
    assert normalize_public_url("https://example.com/mcp/", what="RECALLKEEPER_OAUTH_ISSUER") == (
        "https://example.com/mcp"
    )
    with pytest.raises(OAuthConfigError):
        normalize_public_url("http://example.com/mcp", what="RECALLKEEPER_OAUTH_ISSUER")


def test_oauth_disabled_by_default_keeps_the_plain_bearer_challenge(tmp_path: Path) -> None:
    with world(tmp_path, oauth_enabled=False) as box:
        assert not (box.data / "oauth").exists()
        no_auth = _init(box.http, None)
        assert no_auth.status_code == 401
        assert no_auth.headers.get("www-authenticate") == PLAIN_401
        wrong = _init(box.http, "wrong-token")
        assert wrong.status_code == 401
        assert wrong.headers.get("www-authenticate") == PLAIN_401
        for path in (
            "/.well-known/oauth-protected-resource",
            "/.well-known/oauth-protected-resource/mcp",
            "/mcp/.well-known/openid-configuration",
            "/mcp/authorize",
        ):
            assert box.http.get(path).status_code == 404, path
        origin = _init(box.http, box.tokens["fleet"], Origin="https://claude.ai")
        assert origin.status_code == 403
        assert "Invalid Origin" in origin.text
        assert _init(box.http, box.tokens["fleet"]).status_code == 200


def test_load_settings_leaves_oauth_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("RECALLKEEPER_OAUTH", raising=False)
    monkeypatch.delenv("NEURALINK_OAUTH", raising=False)
    monkeypatch.delenv("RECALLKEEPER_ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("NEURALINK_ALLOWED_ORIGINS", raising=False)
    settings = load_settings()
    assert settings.oauth_enabled is False
    assert settings.allowed_origins == ()
    monkeypatch.setenv("RECALLKEEPER_OAUTH", "1")
    monkeypatch.setenv("RECALLKEEPER_OAUTH_ISSUER", "https://example.com/mcp")
    monkeypatch.setenv("RECALLKEEPER_ALLOWED_ORIGINS", "https://claude.ai,https://claude.com")
    monkeypatch.setenv("RECALLKEEPER_OAUTH_OWNER_PASSPHRASE", "correct-horse-example")
    enabled = load_settings()
    assert enabled.oauth_enabled is True
    assert enabled.oauth_issuer == "https://example.com/mcp"
    assert enabled.allowed_origins == ("https://claude.ai", "https://claude.com")
    shown = repr(enabled)
    assert "correct-horse-example" not in shown
    assert "oauth_owner_passphrase='<set>'" in shown


def test_oauth_requires_a_configured_issuer(tmp_path: Path) -> None:
    with pytest.raises(OAuthConfigError):
        with world(tmp_path, oauth_issuer=None):
            pass


def test_discovery_documents_and_protected_resource_challenge(tmp_path: Path) -> None:
    with world(tmp_path) as box:
        prefixes = mount_prefixes(ISSUER, "/mcp")
        for path in discovery_paths(prefixes):
            resp = box.http.get(path)
            assert resp.status_code == 200, path
            assert "frame-ancestors 'none'" in resp.headers["content-security-policy"]
        protected = box.http.get("/.well-known/oauth-protected-resource/mcp").json()
        assert protected["resource"] == RESOURCE
        assert protected["authorization_servers"] == [ISSUER]
        assert protected["bearer_methods_supported"] == ["header"]
        fallback = box.http.get("/mcp/.well-known/openid-configuration").json()
        assert fallback["issuer"] == ISSUER
        assert fallback["authorization_endpoint"] == ISSUER + "/authorize"
        assert fallback["token_endpoint"] == ISSUER + "/token"
        assert fallback["registration_endpoint"] == ISSUER + "/register"
        assert fallback["code_challenge_methods_supported"] == ["S256"]
        document = box.http.get(
            "/.well-known/oauth-authorization-server",
            headers={"Host": "localhost"},
        )
        assert document.status_code == 200
        assert document.json()["issuer"] == ISSUER
        assert "localhost" not in document.text
        assert box.http.get("/authorize").status_code == 404
        challenge = _init(box.http, None)
        assert challenge.status_code == 401
        www = challenge.headers["www-authenticate"]
        assert www.startswith("Bearer")
        assert 'error="invalid_token"' in www
        assert f'resource_metadata="{METADATA}"' in www
        assert _init(box.http, box.tokens["fleet"]).status_code == 200


def test_dynamic_registration_allowlist(tmp_path: Path) -> None:
    with world(tmp_path) as box:
        ok = _register(box.http)
        assert ok.status_code == 201
        body = ok.json()
        assert body["token_endpoint_auth_method"] == "none"
        assert "client_secret" not in body
        local = _register(box.http, "http://127.0.0.1:9898/callback")
        assert local.status_code == 201
        rejected = _register(box.http, "https://evil.example/callback")
        assert rejected.status_code == 400
        assert rejected.json()["error"] == "invalid_client_metadata"
        assert "location" not in {key.lower() for key in rejected.headers}
        secret = _register(box.http, token_endpoint_auth_method="client_secret_basic")
        assert secret.status_code == 400
        state = (box.data / "oauth" / "state.json").read_text(encoding="utf-8")
        assert "client_secret" not in state
        if os.name != "nt":
            assert (box.data / "oauth").stat().st_mode & 0o777 == 0o700
            assert (box.data / "oauth" / "state.json").stat().st_mode & 0o777 == 0o600


def test_pkce_resource_redirect_and_reuse(tmp_path: Path) -> None:
    with world(tmp_path) as box:
        client_id = _register(box.http).json()["client_id"]
        bad_redirect, _verifier = _authorize(
            box.http, client_id, redirect="https://evil.example/steal"
        )
        assert bad_redirect.status_code == 400
        assert "location" not in {key.lower() for key in bad_redirect.headers}

        bad_resource, _verifier = _authorize(box.http, client_id, resource="https://evil.example/mcp")
        assert bad_resource.status_code == 302
        assert bad_resource.headers["location"].startswith(CALLBACK)
        assert "error=invalid_target" in bad_resource.headers["location"]
        assert "code=" not in bad_resource.headers["location"]

        page, verifier = _authorize(box.http, client_id, state="csrf-state")
        assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
        assert page.headers["x-frame-options"] == "DENY"
        stolen = page.text
        box.http.cookies.clear()
        no_cookie = _submit(box.http, stolen, "ro", box.tokens["ro"])
        assert no_cookie.status_code == 403
        assert "location" not in {key.lower() for key in no_cookie.headers}

        page, verifier = _authorize(box.http, client_id, state="line\nbreak")
        assert page.status_code == 400

        page, verifier = _authorize(box.http, client_id, state="keep-me")
        consent = _submit(box.http, page.text, "ro", box.tokens["ro"])
        code, query = _code_from(consent.headers["location"])
        assert query["state"] == ["keep-me"]

        wrong_verifier = _redeem(box.http, client_id, code, "a" * 50)
        assert wrong_verifier.status_code == 400
        assert wrong_verifier.json()["error"] == "invalid_grant"
        reused = _redeem(box.http, client_id, code, verifier)
        assert reused.status_code == 400
        assert reused.json()["error"] == "invalid_grant"

        page, verifier = _authorize(box.http, client_id)
        code, _query = _code_from(_submit(box.http, page.text, "ro", box.tokens["ro"]).headers["location"])
        mismatch = _redeem(box.http, client_id, code, verifier, redirect="https://claude.com/api/mcp/auth_callback")
        assert mismatch.status_code == 400
        assert mismatch.json()["error"] == "invalid_grant"

        page, verifier = _authorize(box.http, client_id)
        code, _query = _code_from(_submit(box.http, page.text, "ro", box.tokens["ro"]).headers["location"])
        wrong_resource = _redeem(box.http, client_id, code, verifier, resource="https://example.com/other")
        assert wrong_resource.status_code == 400
        assert wrong_resource.json()["error"] == "invalid_target"

        page, verifier = _authorize(box.http, client_id)
        code, _query = _code_from(_submit(box.http, page.text, "ro", box.tokens["ro"]).headers["location"])
        first = _redeem(box.http, client_id, code, verifier)
        assert first.status_code == 200, first.text
        access = first.json()["access_token"]
        assert _init(box.http, access).status_code == 200
        again = _redeem(box.http, client_id, code, verifier)
        assert again.status_code == 400
        assert _init(box.http, access).status_code == 401


def test_refresh_rotation_and_reuse(tmp_path: Path) -> None:
    with world(tmp_path) as box:
        issued = _sign_in(box, "ro", box.tokens["ro"])
        refreshed = _redeem(
            box.http,
            issued["client_id"],
            issued["refresh_token"],
            "",
            grant_type="refresh_token",
        )
        assert refreshed.status_code == 200, refreshed.text
        second = refreshed.json()
        assert second["access_token"] != issued["access_token"]
        assert second["refresh_token"] != issued["refresh_token"]
        assert _init(box.http, second["access_token"]).status_code == 200
        replay = _redeem(
            box.http,
            issued["client_id"],
            issued["refresh_token"],
            "",
            grant_type="refresh_token",
        )
        assert replay.status_code == 400
        assert replay.json()["error"] == "invalid_grant"
        follow = _redeem(
            box.http,
            issued["client_id"],
            second["refresh_token"],
            "",
            grant_type="refresh_token",
        )
        assert follow.status_code == 400
        assert _init(box.http, second["access_token"]).status_code == 401
        assert _init(box.http, box.tokens["ro"]).status_code == 200


def _age_row(path: Path, raw: str) -> None:
    """Move one stored code or token's expiry into the past, leaving the row in place."""
    data = json.loads(path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    record = data["codes"].get(digest) or data["tokens"].get(digest)
    assert record is not None
    record["expires_at"] = 0
    path.write_text(json.dumps(data), encoding="utf-8")


def test_replay_still_revokes_after_the_row_would_have_expired(tmp_path: Path) -> None:
    with world(tmp_path) as box:
        client_id = _register(box.http).json()["client_id"]
        page, verifier = _authorize(box.http, client_id, state="tombstone")
        code, _query = _code_from(_submit(box.http, page.text, "ro", box.tokens["ro"]).headers["location"])
        first = _redeem(box.http, client_id, code, verifier)
        assert first.status_code == 200, first.text
        access = first.json()["access_token"]
        refresh = first.json()["refresh_token"]
        state = box.data / "oauth" / "state.json"
        _age_row(state, code)
        replay = _redeem(box.http, client_id, code, verifier)
        assert replay.status_code == 400
        assert replay.json()["error"] == "invalid_grant"
        assert _init(box.http, access).status_code == 401

        issued = _sign_in(box, "ro", box.tokens["ro"], state="refresh-tombstone")
        rotated = _redeem(
            box.http,
            issued["client_id"],
            issued["refresh_token"],
            "",
            grant_type="refresh_token",
        )
        assert rotated.status_code == 200, rotated.text
        _age_row(state, issued["refresh_token"])
        again = _redeem(
            box.http,
            issued["client_id"],
            issued["refresh_token"],
            "",
            grant_type="refresh_token",
        )
        assert again.status_code == 400
        assert _init(box.http, rotated.json()["access_token"]).status_code == 401
        dead = _redeem(box.http, client_id, refresh, "", grant_type="refresh_token")
        assert dead.status_code == 400


def test_consent_rejects_a_bad_proof_and_rate_limits(tmp_path: Path) -> None:
    with world(tmp_path, oauth_failure_limit=3, oauth_owner_passphrase="correct-horse-example") as box:
        client_id = _register(box.http).json()["client_id"]
        page, _verifier = _authorize(box.http, client_id)
        wrong_bot = _submit(box.http, page.text, "fleet", box.tokens["ro"])
        assert wrong_bot.status_code == 403
        assert "not accepted" in wrong_bot.text.lower()
        statuses = []
        html = wrong_bot.text
        for _ in range(2):
            attempt = _submit(box.http, html, "ro", "not-the-token")
            statuses.append(attempt.status_code)
            html = attempt.text
        assert statuses == [403, 429]
        page, verifier = _authorize(box.http, client_id, state="phrase")
        # The failure window is still open, so a correct passphrase is not accepted yet.
        blocked = _submit(box.http, page.text, "ro", "correct-horse-example")
        assert blocked.status_code == 429
        assert verifier


def test_owner_passphrase_binds_the_named_client(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    passphrase = "correct-horse-example"
    with world(tmp_path, oauth_owner_passphrase=passphrase) as box:
        issued = _sign_in(box, "ro", passphrase, state="via-passphrase")
        is_error, text = _tool(
            box.http,
            issued["access_token"],
            "remember",
            {"content": "should not stick", "kind": "fact", "source_bot": "claude-code"},
        )
        assert is_error and "read-only" in text
        raw = (box.data / "oauth" / "state.json").read_text(encoding="utf-8")
        assert passphrase not in raw
        assert issued["access_token"] not in raw
        assert hashlib.sha256(issued["access_token"].encode("utf-8")).hexdigest() in raw
        assert passphrase not in caplog.text
        assert issued["access_token"] not in caplog.text


def test_policy_inheritance_and_static_tokens(tmp_path: Path) -> None:
    with world(tmp_path) as box:
        read_only = _sign_in(box, "ro", box.tokens["ro"])
        is_error, text = _tool(
            box.http,
            read_only["access_token"],
            "remember",
            {"content": "nope", "kind": "fact", "source_bot": "claude-code"},
        )
        assert is_error and "read-only" in text
        recall_error, _recall_text = _tool(
            box.http, read_only["access_token"], "recall", {"query": "anything"}
        )
        assert not recall_error
        fleet = _sign_in(box, "fleet", box.tokens["fleet"], state="fleet-grant")
        wrote, _wrote_text = _tool(
            box.http,
            fleet["access_token"],
            "remember",
            {"content": "kept via oauth", "kind": "fact", "source_bot": "juno"},
        )
        assert not wrote
        assert _init(box.http, box.tokens["fleet"]).status_code == 200
        assert _init(box.http, box.tokens["ro"]).status_code == 200
        origin = _init(box.http, box.tokens["fleet"], Origin="https://claude.ai")
        assert origin.status_code == 403


def test_allowed_origin_is_opt_in(tmp_path: Path) -> None:
    with world(tmp_path, allowed_origins=("https://claude.ai",)) as box:
        origin = _init(box.http, box.tokens["fleet"], Origin="https://claude.ai")
        assert origin.status_code == 200
        other = _init(box.http, box.tokens["fleet"], Origin="https://evil.example")
        assert other.status_code == 403


def test_end_to_end_sign_in(tmp_path: Path) -> None:
    with world(tmp_path) as box:
        issued = _sign_in(box, "ro", box.tokens["ro"], state="end-to-end")
        assert issued["token_type"] == "Bearer"
        assert issued["expires_in"] == 3600
        assert _init(box.http, issued["access_token"]).status_code == 200
        refreshed = _redeem(
            box.http,
            issued["client_id"],
            issued["refresh_token"],
            "",
            grant_type="refresh_token",
        )
        assert refreshed.status_code == 200
        assert _init(box.http, refreshed.json()["access_token"]).status_code == 200
        raw = (box.data / "oauth" / "state.json").read_text(encoding="utf-8")
        assert box.tokens["ro"] not in raw
        assert issued["refresh_token"] not in raw


def test_oauth_revoke_leaves_the_static_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    with world(tmp_path) as box:
        issued = _sign_in(box, "ro", box.tokens["ro"])
        monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(box.data))
        monkeypatch.setenv("RECALLKEEPER_TOKEN_FILE", str(box.data / "token"))
        monkeypatch.setenv("RECALLKEEPER_TOKENS_DIR", str(box.data / "tokens"))
        monkeypatch.setattr("sys.argv", ["recallkeeper", "oauth-list"])
        with pytest.raises(SystemExit) as listed:
            main()
        assert listed.value.code == 0
        output = capsys.readouterr().out
        assert "bot=ro" in output
        assert issued["access_token"] not in output
        assert box.tokens["ro"] not in output
        grant_id = output.split()[0]
        monkeypatch.setattr("sys.argv", ["recallkeeper", "oauth-revoke", grant_id])
        with pytest.raises(SystemExit) as revoked:
            main()
        assert revoked.value.code == 0
        assert _init(box.http, issued["access_token"]).status_code == 401
        assert _init(box.http, box.tokens["ro"]).status_code == 200


def test_token_revoke_invalidates_oauth_grants(tmp_path: Path) -> None:
    with world(tmp_path) as box:
        issued = _sign_in(box, "ro", box.tokens["ro"])
        revoke_token("ro", tokens_dir=box.data / "tokens", data_dir=box.data)
        assert _init(box.http, issued["access_token"]).status_code == 401
        rows = OAuthStore(box.data, create=False).list_grants()
        assert rows and all(row["revoked"] for row in rows if row["bot_client_id"] == "ro")
    fresh = tmp_path / "untouched"
    fresh.mkdir()
    tokens = fresh / "tokens"
    tokens.mkdir()
    tokens.chmod(0o700)
    _write_token(tokens / "juno", generate_token())
    (tokens / "juno.policy.json").write_text(
        json.dumps({"allowed_bots": ["juno"], "write": False}),
        encoding="utf-8",
    )
    revoke_token("juno", tokens_dir=tokens, data_dir=fresh)
    assert not (fresh / "oauth").exists()


def test_readme_lists_the_proxy_paths() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    for path in PROXY_PATHS:
        assert f"`{path}`" in readme, path
    assert "RECALLKEEPER_OAUTH_ISSUER" in readme
    assert "RECALLKEEPER_ALLOWED_ORIGINS" in readme
