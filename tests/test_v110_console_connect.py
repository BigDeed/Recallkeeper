"""Tests for v1.1.0 Track B: setup_wizard clients, /console/connect, and one-shot token minting."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from mcp.server.auth.provider import AccessToken
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.testclient import TestClient

from recallkeeper_mcp import setup_wizard
from recallkeeper_mcp.client_policy import ClientPolicy, install_policies
from recallkeeper_mcp.compliance import list_audit_events
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.sensitivity import RESTRICTED as _RESTRICTED_TUPLE
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.web_console import _CSP, CSRF_COOKIE, register_console_routes

RESTRICTED = frozenset(_RESTRICTED_TUPLE)
_PLACEHOLDER = "<YOUR_BEARER_TOKEN>"


def _make_settings(tmp_path: Path, *, with_tokens_dir: bool = True) -> Settings:
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    tok = data / "token"
    tok.write_text("fleet-owner-raw-token-999\n", encoding="utf-8")
    tdir = data / "tokens"
    if with_tokens_dir:
        tdir.mkdir(exist_ok=True)
    return Settings(
        data_dir=data,
        token_file=tok,
        tokens_dir=tdir if with_tokens_dir else None,
        host="127.0.0.1",
        port=47950,
        max_content_bytes=65_536,
        rate_limit_per_minute=1000,
        console_enabled=True,
    )


def _csrf_from_html(body: str) -> str:
    marker = 'name="csrf_token" value="'
    idx = body.index(marker) + len(marker)
    return body[idx : body.index('"', idx)]


def _login(client: TestClient, token: str) -> str:
    page = client.get("/console/login")
    r = client.post(
        "/console/login",
        data={"token": token, "csrf_token": _csrf_from_html(page.text)},
        follow_redirects=False,
    )
    assert r.status_code == 303
    csrf = client.cookies.get(CSRF_COOKIE)
    assert csrf is not None
    return csrf


class _ReloadVerifier:
    def __init__(self, tokens: dict[str, str]) -> None:
        self.tokens = tokens
        self.reload_calls = 0

    async def verify_token(self, token: str):
        cid = self.tokens.get(token)
        if cid is None:
            return None
        return AccessToken(token=token, client_id=cid, scopes=[])

    def request_reload(self) -> None:
        self.reload_calls += 1


def _build_app(settings: Settings, store: Any, verifier: Any):
    ts = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1", "127.0.0.1:*"],
        allowed_origins=["http://127.0.0.1:*"],
    )
    mcp = FastMCP("test", transport_security=ts)

    async def _run(fn, *a, **kw):
        return fn(*a, **kw)

    register_console_routes(
        mcp,
        settings,
        store,
        verifier,
        registered=frozenset({"stats", "review_cards", "answer_card", "receipts", "undo"}),
        db_read=_run,
        db_write=_run,
    )
    return mcp.streamable_http_app()


def test_setup_wizard_new_clients_and_public_url(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    assert len(setup_wizard.CLIENTS) == 11
    for key in ("claude-code", "gemini-cli", "vscode"):
        assert key in setup_wizard.CLIENTS
        assert key in setup_wizard.CLIENT_SPECS

    cc_http = json.loads(
        setup_wizard.client_config("claude-code", settings, "tok1", "http", public_url="https://rk.example.com/")
    )
    assert cc_http == {
        "mcpServers": {
            "recallkeeper": {
                "type": "http",
                "url": "https://rk.example.com/mcp",
                "headers": {"Authorization": "Bearer tok1"},
            }
        }
    }
    gem_http = json.loads(
        setup_wizard.client_config("gemini-cli", settings, "tok1", "http", public_url="https://rk.example.com/mcp")
    )
    assert gem_http == {
        "mcpServers": {
            "recallkeeper": {
                "httpUrl": "https://rk.example.com/mcp",
                "headers": {"Authorization": "Bearer tok1"},
            }
        }
    }
    vs_http = json.loads(
        setup_wizard.client_config("vscode", settings, "tok1", "http", public_url="https://rk.example.com/mcp/")
    )
    assert vs_http == {
        "servers": {
            "recallkeeper": {
                "type": "http",
                "url": "https://rk.example.com/mcp",
                "headers": {"Authorization": "Bearer tok1"},
            }
        }
    }

    vs_stdio = json.loads(setup_wizard.client_config("vscode", settings, "tok1", "stdio"))
    assert vs_stdio["servers"]["recallkeeper"]["type"] == "stdio"
    assert "args" in vs_stdio["servers"]["recallkeeper"]

    assert setup_wizard._mcp_url(settings, public_url="https://a.example") == "https://a.example/mcp"
    assert setup_wizard._mcp_url(settings, public_url="https://a.example/mcp") == "https://a.example/mcp"
    assert setup_wizard._mcp_url(settings) == "http://127.0.0.1:47950/mcp"


def test_console_connect_renders_all_clients_and_enforces_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECALLKEEPER_PUBLIC_URL", "https://mem.example.com/")
    settings = _make_settings(tmp_path)
    s = MemoryStore(settings.db_path, EmbeddingService("unused", enabled=False), allow_create=True)
    try:
        install_policies(
            {
                "fleet": ClientPolicy(
                    client_id="fleet",
                    allowed_bots=frozenset({"robin", "abacus"}),
                    owner_words=True,
                    sensitivity_read=RESTRICTED,
                    write=True,
                    tools_denied=frozenset(),
                    principal="owner-p",
                    role="admin",
                ),
                "restricted": ClientPolicy(
                    client_id="restricted",
                    allowed_bots=frozenset({"abacus"}),
                    owner_words=False,
                    sensitivity_read=frozenset(),
                    write=False,
                    tools_denied=frozenset(),
                    projects=frozenset({"proj-a"}),
                    role="member",
                ),
                "toolset-admin": ClientPolicy(
                    client_id="toolset-admin",
                    allowed_bots=frozenset({"robin", "abacus"}),
                    owner_words=True,
                    sensitivity_read=RESTRICTED,
                    write=True,
                    tools_denied=frozenset(),
                    toolsets=frozenset({"core"}),
                    role="admin",
                ),
                "denied-admin": ClientPolicy(
                    client_id="denied-admin",
                    allowed_bots=frozenset({"robin", "abacus"}),
                    owner_words=True,
                    sensitivity_read=RESTRICTED,
                    write=True,
                    tools_denied=frozenset({"forget"}),
                    role="admin",
                ),
            }
        )
        verifier = _ReloadVerifier(
            {
                "tok-fleet": "fleet",
                "tok-res": "restricted",
                "tok-ts": "toolset-admin",
                "tok-dn": "denied-admin",
            }
        )
        app = _build_app(settings, s, verifier)
        with TestClient(app, base_url="https://127.0.0.1:47950") as c:
            assert c.get("/console/connect", follow_redirects=False).status_code == 303
            assert c.get("/console/connect", headers={"host": "evil.example"}).status_code == 421

            _login(c, "tok-fleet")
            home = c.get("/console")
            assert 'href="/console/connect"' in home.text
            assert "Client setup" in home.text

            for key in setup_wizard.CLIENTS:
                for tr in ("http", "stdio"):
                    r = c.get(f"/console/connect?client={key}&transport={tr}")
                    assert r.status_code == 200
                    assert r.headers["content-security-policy"] == _CSP
                    assert r.headers["cache-control"] == "no-store"
                    assert "<script" not in r.text.lower()
                    assert "fleet-owner-raw-token-999" not in r.text
                    if tr == "http":
                        assert "&lt;YOUR_BEARER_TOKEN&gt;" in r.text
                        assert "https://mem.example.com/mcp" in r.text
                    if key == "claude-code" and tr == "http":
                        assert "claude mcp add" in r.text
                    if key == "gemini-cli" and tr == "http":
                        assert "gemini mcp add" in r.text

            # Query param XSS is escaped safely.
            xss = "<script>alert(1)</script>"
            r_xss = c.get(f"/console/connect?client={xss}&transport={xss}")
            assert r_xss.status_code == 200
            assert xss not in r_xss.text
            assert "&lt;script&gt;alert(1)&lt;/script&gt;" in r_xss.text

            # Restricted token sees Connect snippet without mint form and gets 403 on POST.
            c.cookies.clear()
            csrf_res = _login(c, "tok-res")
            r_res = c.get("/console/connect")
            assert r_res.status_code == 200
            assert "Mint Scoped Bearer Token" not in r_res.text
            assert "/console/connect/issue" not in r_res.text
            assert c.post(
                "/console/connect/issue",
                data={"csrf_token": csrf_res, "name": "evil", "client": "claude-code", "bots": "abacus"},
            ).status_code == 403
            # Unscoped admins with restricted toolsets or tools_denied cannot mint tokens.
            for tok in ("tok-ts", "tok-dn"):
                c.cookies.clear()
                csrf_adm = _login(c, tok)
                r_adm = c.get("/console/connect")
                assert r_adm.status_code == 200
                assert "Mint Scoped Bearer Token" not in r_adm.text
                assert c.post(
                    "/console/connect/issue",
                    data={"csrf_token": csrf_adm, "name": "escalate", "client": "claude-code", "bots": "abacus"},
                ).status_code == 403
            assert list_audit_events(s, action="token_issue") == []
    finally:
        install_policies({})
        s.close()


def test_console_connect_issue_mints_once_reloads_and_audits_without_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECALLKEEPER_PUBLIC_URL", "https://mem.example.com/mcp")
    settings = _make_settings(tmp_path)
    s = MemoryStore(settings.db_path, EmbeddingService("unused", enabled=False), allow_create=True)
    try:
        install_policies(
            {
                "fleet": ClientPolicy(
                    client_id="fleet",
                    allowed_bots=frozenset({"robin", "abacus"}),
                    owner_words=True,
                    sensitivity_read=RESTRICTED,
                    write=True,
                    tools_denied=frozenset(),
                    principal="owner-p",
                    role="admin",
                )
            }
        )
        verifier = _ReloadVerifier({"tok-fleet": "fleet"})
        app = _build_app(settings, s, verifier)
        with TestClient(app, base_url="https://127.0.0.1:47950") as c:
            csrf = _login(c, "tok-fleet")

            # Bad CSRF -> 403.
            assert c.post(
                "/console/connect/issue",
                data={"csrf_token": "wrong", "name": "demo", "client": "claude-code", "bots": "abacus"},
            ).status_code == 403

            # Invalid name or disallowed bot -> 400 with no audit row.
            r_bad_name = c.post(
                "/console/connect/issue",
                data={"csrf_token": csrf, "name": "BAD NAME!", "client": "claude-code", "bots": "abacus"},
            )
            assert r_bad_name.status_code == 400
            r_bad_bot = c.post(
                "/console/connect/issue",
                data={"csrf_token": csrf, "name": "ok-tok", "client": "claude-code", "bots": "juno"},
            )
            assert r_bad_bot.status_code == 400
            assert list_audit_events(s, action="token_issue") == []

            # Valid mint displays token ONCE, triggers reload, and audits without token value.
            r_ok = c.post(
                "/console/connect/issue",
                data={
                    "csrf_token": csrf,
                    "name": "cc-proj",
                    "client": "claude-code",
                    "bots": "abacus",
                    "project": "proj-a",
                    "toolsets": "core",
                    "read_only": "1",
                    "owner_quotes": "1",
                },
            )
            assert r_ok.status_code == 200
            assert r_ok.headers["cache-control"] == "no-store"
            assert r_ok.headers["content-security-policy"] == _CSP
            assert "<script" not in r_ok.text.lower()
            assert "One-time token for cc-proj" in r_ok.text
            assert verifier.reload_calls == 1

            assert settings.tokens_dir is not None
            tok_file = settings.tokens_dir / "cc-proj"
            raw_token = tok_file.read_text(encoding="utf-8").strip()
            assert raw_token and raw_token in r_ok.text
            if os.name != "nt":
                assert stat.S_IMODE(tok_file.stat().st_mode) == 0o600

            pol_json = json.loads((settings.tokens_dir / "cc-proj.policy.json").read_text(encoding="utf-8"))
            assert pol_json["write"] is False
            assert pol_json["owner_quotes"] is True
            assert pol_json["projects"] == ["proj-a"]
            assert pol_json["toolsets"] == ["core"]

            events = list_audit_events(s, action="token_issue")
            assert len(events) == 1
            ev = events[0]
            assert ev["tool"] == "console"
            assert ev["client_id"] == "fleet"
            assert ev["principal"] == "owner-p"
            assert ev["actor_bot"] == "robin"
            assert ev["target_ids"] == ["cc-proj"]
            assert ev["detail"] == "client=claude-code read_only=True"
            assert raw_token not in json.dumps(ev)

            # Subsequent GET never shows the minted token.
            r_after = c.get("/console/connect?client=claude-code&transport=http")
            assert r_after.status_code == 200
            assert raw_token not in r_after.text
            assert "&lt;YOUR_BEARER_TOKEN&gt;" in r_after.text
    finally:
        install_policies({})
        s.close()


def test_console_connect_issue_works_on_non_sqlite_store(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)

    class _FakePg:
        db_path: Path | None = None

        def __init__(self) -> None:
            self.events: list[dict[str, Any]] = []

        def record_audit_event(self, **kwargs: Any) -> dict[str, Any]:
            self.events.append(dict(kwargs))
            return {"seq": len(self.events), **kwargs}

    pg = _FakePg()
    install_policies(
        {
            "fleet": ClientPolicy(
                client_id="fleet",
                allowed_bots=frozenset({"robin", "abacus"}),
                owner_words=True,
                sensitivity_read=RESTRICTED,
                write=True,
                tools_denied=frozenset(),
                role="admin",
            )
        }
    )
    try:
        verifier = _ReloadVerifier({"tok-fleet": "fleet"})
        app = _build_app(settings, pg, verifier)
        with TestClient(app, base_url="https://127.0.0.1:47950") as c:
            csrf = _login(c, "tok-fleet")
            r = c.post(
                "/console/connect/issue",
                data={"csrf_token": csrf, "name": "pg-vs", "client": "vscode", "bots": "abacus"},
            )
            assert r.status_code == 200
            assert verifier.reload_calls == 1
            assert settings.tokens_dir is not None
            raw_token = (settings.tokens_dir / "pg-vs").read_text(encoding="utf-8").strip()
            assert raw_token in r.text
            assert len(pg.events) == 1
            assert pg.events[0]["action"] == "token_issue"
            assert raw_token not in json.dumps(pg.events[0])
    finally:
        install_policies({})
