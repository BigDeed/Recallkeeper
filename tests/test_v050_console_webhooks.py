"""Tests for v0.5.0 Wave 3 built-in web governance console and Slack/Teams webhooks."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from starlette.testclient import TestClient

from recallkeeper_mcp.auth import FileTokenVerifier
from recallkeeper_mcp.client_policy import install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.receipts import write_receipt
from recallkeeper_mcp.scheduler import Scheduler
from recallkeeper_mcp.server import build_http_app, create_mcp_server
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.token_admin import issue_token
from recallkeeper_mcp.webhooks import (
    detect_webhook_format,
    format_webhook_payload,
    send_review_card_webhook,
    validate_webhook_url,
)


class _ConstEmb(EmbeddingService):
    def __init__(self) -> None:
        super().__init__(model_name="const", enabled=True)

    def embed_one(self, text: str):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def embed(self, texts: list[str]):
        return [self.embed_one(t) for t in texts]


def _make_settings(tmp_path: Path, *, console_enabled: bool = False) -> Settings:
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    tok = data / "token"
    tok.write_text("fleet-secret-token-value-123456\n", encoding="utf-8")
    tdir = data / "tokens"
    tdir.mkdir(exist_ok=True)
    return Settings(
        data_dir=data,
        token_file=tok,
        tokens_dir=tdir,
        host="127.0.0.1",
        port=47890,
        max_content_bytes=65_536,
        rate_limit_per_minute=1000,
        toolsets="all",
        console_enabled=console_enabled,
    )


def _csrf_from_html(body: str) -> str:
    marker = 'name="csrf_token" value="'
    idx = body.index(marker) + len(marker)
    end = body.index('"', idx)
    return body[idx:end]


# ------------------------------------------------------------------ webhooks


def test_webhook_url_validation_and_formats(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECALLKEEPER_WEBHOOK_ALLOW_PRIVATE", raising=False)
    assert validate_webhook_url("https://hooks.slack.com/services/T0/B0/XX").startswith("https://")
    for loopback_http in (
        "http://127.0.0.1:9999/hook",
        "http://localhost:9999/hook",
        "http://[::1]:9999/hook",
    ):
        with pytest.raises(ValueError):
            validate_webhook_url(loopback_http)
    monkeypatch.setenv("RECALLKEEPER_WEBHOOK_ALLOW_PRIVATE", "1")
    assert validate_webhook_url("http://127.0.0.1:9999/hook") == "http://127.0.0.1:9999/hook"
    assert validate_webhook_url("http://localhost:9999/hook") == "http://localhost:9999/hook"
    assert validate_webhook_url("http://[::1]:9999/hook") == "http://[::1]:9999/hook"
    monkeypatch.delenv("RECALLKEEPER_WEBHOOK_ALLOW_PRIVATE", raising=False)
    for bad in (
        "",
        "http://example.com/hook",
        "ftp://hooks.slack.com/x",
        "https://user:pass@hooks.slack.com/services/a",
        "https://hooks.slack.com/services/a#frag",
        "https://hooks.slack.com:99999/services/a",
        "https://hooks.slack.com/services/a\nX-Inject: 1",
        "https://hooks.slack.com/services/a b",
        " https://hooks.slack.com/services/a",
        "https://hooks.slack.com/services/a\t",
    ):
        with pytest.raises(ValueError):
            validate_webhook_url(bad)

    assert detect_webhook_format("https://hooks.slack.com/services/T/B/X") == "slack"
    assert detect_webhook_format("https://org.webhook.office.com/webhookb2/x") == "teams"
    assert detect_webhook_format("https://prod-01.westus.logic.azure.com/workflows/x") == "teams"
    assert detect_webhook_format("https://alerts.example.com/hook") == "generic"

    slack = format_webhook_payload(
        2, fmt="slack", console_url="https://rk.example.com/console/cards", severities={"high": 1}
    )
    assert set(slack) == {"text"} and "2 pending review questions" in slack["text"]
    assert "high: 1" in slack["text"] and "https://rk.example.com/console/cards" in slack["text"]

    teams = format_webhook_payload(1, fmt="teams", console_url="https://rk.example.com/console/cards")
    assert teams["@type"] == "MessageCard" and "1 pending review question." in teams["text"]

    generic = format_webhook_payload(3, fmt="generic", console_url="https://rk.example.com/console/cards")
    assert generic["event"] == "pending_review_cards" and generic["pending_cards"] == 3
    assert generic["console_url"] == "https://rk.example.com/console/cards"


def test_webhook_delivery_refuses_redirects_and_hides_url_secrets(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECALLKEEPER_WEBHOOK_ALLOW_PRIVATE", "1")
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path.startswith("/redir"):
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/secret-target")
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(length).decode("utf-8")))
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        secret_tok = "tok_" + "secretpathsegment999"
        ok = send_review_card_webhook(
            f"http://127.0.0.1:{port}/hook/{secret_tok}",
            2,
            console_url="https://rk.example.com/console/cards",
        )
        assert ok is True
        assert len(received) == 1
        assert received[0]["pending_cards"] == 2
        assert secret_tok not in json.dumps(received[0])

        caplog.clear()
        redir_ok = send_review_card_webhook(
            f"http://127.0.0.1:{port}/redir?token={secret_tok}",
            2,
        )
        assert redir_ok is False
        assert secret_tok not in caplog.text
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_scheduler_audit_triggers_webhook_counts_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = MemoryStore(tmp_path / "sched.db", _ConstEmb(), allow_create=True)
    try:
        s.remember(
            "Vendor alpha bill is $100", "fact", "abacus",
            subject="alpha", created_at="2026-01-01T10:00:00+00:00",
        )
        s.remember(
            "Vendor alpha bill is $200", "fact", "abacus",
            subject="alpha", created_at="2026-01-02T10:00:00+00:00",
        )
        monkeypatch.setenv("RECALLKEEPER_WEBHOOK_URL", "https://hooks.slack.com/services/T/B/X")
        monkeypatch.setenv("RECALLKEEPER_CONSOLE", "1")
        monkeypatch.setenv("RECALLKEEPER_PUBLIC_URL", "https://rk.example.com")
        sent: list[tuple] = []

        def _fake_send(*a, **kw) -> bool:
            sent.append((a, kw))
            return True

        with patch(
            "recallkeeper_mcp.webhooks.send_review_card_webhook",
            side_effect=_fake_send,
        ):
            sched = Scheduler(store=s, data_dir=tmp_path)
            sched._run_audit()
        assert len(sent) == 1
        args, kwargs = sent[0]
        assert args == ("https://hooks.slack.com/services/T/B/X", 1)
        assert kwargs["console_url"] == "https://rk.example.com/console/cards"
    finally:
        s.close()


# ------------------------------------------------------------------ console


def _login_post(client: TestClient, token: str):
    page = client.get("/console/login")
    return client.post(
        "/console/login",
        data={"token": token, "csrf_token": _csrf_from_html(page.text)},
        follow_redirects=False,
    )


def test_console_disabled_by_default_returns_404(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, console_enabled=False)
    s = MemoryStore(settings.db_path, EmbeddingService(model_name="unused", enabled=False), allow_create=True)
    try:
        verifier = FileTokenVerifier(settings.token_file, settings.tokens_dir)
        mcp = create_mcp_server(settings, s, verifier=verifier)
        app = build_http_app(mcp, settings, s)
        with TestClient(app, base_url="http://127.0.0.1:47890") as client:
            assert client.get("/console").status_code == 404
            assert client.get("/console/login").status_code == 404
    finally:
        s.close()


def test_console_auth_csrf_xss_scoping_cards_receipts_and_audit(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, console_enabled=True)
    issued = issue_token(
        "abacus",
        tokens_dir=settings.tokens_dir or (settings.data_dir / "tokens"),
        bots=["abacus"],
        toolsets=["all"],
    )
    abacus_token = Path(issued["token_file"]).read_text(encoding="utf-8").strip()
    fleet_token = settings.token_file.read_text(encoding="utf-8").strip()

    s = MemoryStore(settings.db_path, _ConstEmb(), allow_create=True)
    try:
        # Public conflicting facts including an XSS payload.
        xss = "<script>alert(1)</script>"
        s.remember(
            f"Club dues {xss} are $100", "fact", "abacus",
            subject="dues", created_at="2026-01-01T10:00:00+00:00",
        )
        s.remember(
            f"Club dues {xss} are $200", "fact", "abacus",
            subject="dues", created_at="2026-01-02T10:00:00+00:00",
        )
        # Medical conflicting facts hidden from restricted abacus token.
        s.remember(
            "Clinic dosage is 10% morning", "fact", "juno",
            subject="dosage", sensitivity="medical", created_at="2026-01-01T10:00:00+00:00",
        )
        s.remember(
            "Clinic dosage is 20% morning", "fact", "juno",
            subject="dosage", sensitivity="medical", created_at="2026-01-02T10:00:00+00:00",
        )
        # Seed a receipt for undo test.
        pub = s.remember("Porch lamp timer note", "fact", "abacus")
        cur = s._conn.execute(
            "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, "
            "status, resolution_note, created_at, last_seen_at) "
            "VALUES ('fp-pub', 'stale_dated', 'low', ?, 's', 'dismissed', 'auto_closed: test', 'x', 'x')",
            (json.dumps([pub]),),
        )
        fid = int(cur.lastrowid or 0)
        s._conn.commit()
        with s._write_transaction():
            rid = write_receipt(
                s,
                "card_auto_closed",
                f"Auto closed {xss}",
                memory_ids=[pub],
                ref={"flag_ids": [fid]},
            )
        s.run_audit()

        verifier = FileTokenVerifier(settings.token_file, settings.tokens_dir)
        install_policies(verifier.policies)
        mcp = create_mcp_server(settings, s, verifier=verifier)
        app = build_http_app(mcp, settings, s)

        # Restricted client checks, then clear cookies for fleet owner checks
        # (TestClient lifespan closes `store` when its context exits).
        with TestClient(app, base_url="http://127.0.0.1:47890") as c_res:
            r_unauth = c_res.get("/console", follow_redirects=False)
            assert r_unauth.status_code == 303
            assert r_unauth.headers["x-frame-options"] == "DENY"
            assert "default-src 'none'" in r_unauth.headers["content-security-policy"]

            r_bad = _login_post(c_res, "wrong-token")
            assert r_bad.status_code == 401

            r_ok = _login_post(c_res, abacus_token)
            assert r_ok.status_code == 303
            assert "httponly" in r_ok.headers["set-cookie"].lower()
            assert "samesite=strict" in r_ok.headers["set-cookie"].lower()

            cards = c_res.get("/console/cards")
            assert cards.status_code == 200
            assert "default-src 'none'" in cards.headers["content-security-policy"]
            assert cards.headers["x-content-type-options"] == "nosniff"
            assert cards.headers["referrer-policy"] == "no-referrer"
            assert cards.headers["cache-control"] == "no-store"
            # XSS escaped; medical card hidden.
            assert xss not in cards.text
            assert "&lt;script&gt;alert(1)&lt;/script&gt;" in cards.text
            assert "Clinic dosage" not in cards.text

            # Audit page forbidden for non-admin/non-fleet token.
            assert c_res.get("/console/audit").status_code == 403

            # Undo forbidden for non-owner token.
            csrf_res = _csrf_from_html(cards.text)
            assert c_res.post(
                f"/console/receipts/{rid}/undo",
                data={"csrf_token": csrf_res},
            ).status_code == 403

            # Bad CSRF rejected with 403.
            assert c_res.post(
                "/console/cards/does-not-matter/answer",
                data={"csrf_token": "wrong", "choice": "keep_all"},
            ).status_code == 403

            # Logout requires valid CSRF.
            assert c_res.post("/console/logout", data={"csrf_token": "bad"}).status_code == 403
            r_out = c_res.post("/console/logout", data={"csrf_token": csrf_res}, follow_redirects=False)
            assert r_out.status_code == 303

            c_res.cookies.clear()
            assert _login_post(c_res, fleet_token).status_code == 303
            home = c_res.get("/console")
            assert home.status_code == 200 and "Audit chain" in home.text

            cards_f = c_res.get("/console/cards")
            assert "Clinic dosage" in cards_f.text
            csrf_f = _csrf_from_html(cards_f.text)
            pub_card = [c for c in s.review_cards(viewer="robin")["cards"] if c["topic"] == "dues"][0]
            ans = c_res.post(
                f"/console/cards/{pub_card['card_id']}/answer",
                data={"csrf_token": csrf_f, "choice": "keep_all"},
            )
            assert ans.status_code == 200 and "Nothing changed" in ans.text

            recs = c_res.get("/console/receipts")
            assert recs.status_code == 200 and xss not in recs.text
            u = c_res.post(f"/console/receipts/{rid}/undo", data={"csrf_token": csrf_f})
            assert u.status_code == 200 and "open again" in u.text

            aud = c_res.get("/console/audit")
            assert aud.status_code == 200 and "Compliance Audit Log" in aud.text
            assert 'answer_card' in aud.text and 'console' in aud.text and 'undo' in aud.text
            from recallkeeper_mcp.compliance import list_audit_events

            console_events = [e for e in list_audit_events(s) if e["tool"] == "console"]
            assert {e["action"] for e in console_events} == {"answer_card", "undo"}
    finally:
        s.close()


def test_console_dynamic_profile_and_session_revalidation(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from mcp.server.auth.provider import AccessToken

    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
    from recallkeeper_mcp.web_console import _console_actor, _console_viewer

    # Dynamic current_profile() lookup (not frozen module-level PROFILE).
    fleet_pol = ClientPolicy(
        client_id="fleet",
        allowed_bots=frozenset({"robin", "newowner"}),
        owner_words=True,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
    )
    with patch(
        "recallkeeper_mcp.web_console.current_profile",
        return_value=SimpleNamespace(owner_id="newowner"),
    ):
        assert _console_viewer(fleet_pol) == "newowner"
        assert _console_actor(fleet_pol) == "newowner"

    settings = _make_settings(tmp_path, console_enabled=True)
    issued = issue_token(
        "abacus",
        tokens_dir=settings.tokens_dir or (settings.data_dir / "tokens"),
        bots=["abacus"],
        toolsets=["all"],
    )
    abacus_token = Path(issued["token_file"]).read_text(encoding="utf-8").strip()
    s = MemoryStore(settings.db_path, EmbeddingService(model_name="unused", enabled=False), allow_create=True)
    try:
        base_verifier = FileTokenVerifier(settings.token_file, settings.tokens_dir)
        oidc_pol = ClientPolicy(
            client_id="oidc:testsubj00000001",
            allowed_bots=frozenset({"abacus"}),
            owner_words=False,
            sensitivity_read=frozenset(),
            write=True,
            tools_denied=frozenset(),
            ephemeral=True,
        )

        class _HybridVerifier:
            healthy = True
            policies = base_verifier.policies

            async def verify_token(self, token: str):
                if token == "oidc-ephemeral-tok":
                    install_policies({**base_verifier.policies, oidc_pol.client_id: oidc_pol})
                    return AccessToken(
                        token=token,
                        client_id=oidc_pol.client_id,
                        scopes=[],
                        expires_at=None,
                    )
                return await base_verifier.verify_token(token)

        install_policies(base_verifier.policies)
        mcp = create_mcp_server(settings, s, verifier=_HybridVerifier())
        app = build_http_app(mcp, settings, s)

        with TestClient(app, base_url="http://127.0.0.1:47890") as client:
            # Static token session is invalidated as soon as its policy is revoked.
            assert _login_post(client, abacus_token).status_code == 303
            assert client.get("/console").status_code == 200
            install_policies({"fleet": FLEET_DEFAULT})
            revoked = client.get("/console", follow_redirects=False)
            assert revoked.status_code == 303 and revoked.headers["location"] == "/console/login"

            # Ephemeral OIDC session stays valid even after static registry reload.
            client.cookies.clear()
            assert _login_post(client, "oidc-ephemeral-tok").status_code == 303
            install_policies({"fleet": FLEET_DEFAULT})
            assert client.get("/console").status_code == 200
    finally:
        s.close()
