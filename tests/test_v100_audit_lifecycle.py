"""Regression tests for v1.0.0 GA Wave 1B lifecycle, compliance, console, webhook, and scheduler fixes."""

from __future__ import annotations

import json
import socket
import sqlite3
import ssl
import threading
import time
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from mcp.server.auth.provider import AccessToken
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.testclient import TestClient

from recallkeeper_mcp.cards import answer_card, review_cards
from recallkeeper_mcp.client_policy import ClientPolicy, install_policies
from recallkeeper_mcp.compliance import (
    _sanitize_detail,
    apply_retention_policy,
    list_audit_events,
    purge_subject,
    record_audit_event,
    set_legal_hold,
    verify_audit_chain,
)
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.receipts import write_receipt
from recallkeeper_mcp.scheduler import Scheduler
from recallkeeper_mcp.sensitivity import RESTRICTED as _RESTRICTED_TUPLE

RESTRICTED = frozenset(_RESTRICTED_TUPLE)
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.summaries import FOLD_MIN_OLD, run_summaries
from recallkeeper_mcp.web_console import (
    CSRF_COOKIE,
    SESSION_COOKIE,
    _ConsoleSessions,
    _https_cookie,
    register_console_routes,
)
from recallkeeper_mcp.webhooks import send_review_card_webhook, validate_webhook_url


class _ConstEmb(EmbeddingService):
    def __init__(self) -> None:
        super().__init__(model_name="const", enabled=True)

    def embed_one(self, text: str):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def embed(self, texts: list[str]):
        return [self.embed_one(t) for t in texts]


def _make_store(path: Path, emb: EmbeddingService | None = None) -> MemoryStore:
    return MemoryStore(path, emb or EmbeddingService(model_name="unused", enabled=False), allow_create=True)


def _csrf_from_html(body: str) -> str:
    marker = 'name="csrf_token" value="'
    idx = body.index(marker) + len(marker)
    end = body.index('"', idx)
    return body[idx:end]


def _login_post(client: TestClient, token: str):
    page = client.get("/console/login")
    return client.post(
        "/console/login",
        data={"token": token, "csrf_token": _csrf_from_html(page.text)},
        follow_redirects=False,
    )


def _seed_conflict(store: MemoryStore, entity_name: str, m1: str, m2: str, fp: str) -> None:
    eid = store._conn.execute("SELECT id FROM entities WHERE name = ?", (entity_name,)).fetchone()[0]
    with store._write_transaction():
        store._conn.execute(
            "INSERT INTO pending_review (fingerprint, flag_type, severity, entity_id, memory_ids, "
            "summary, detail, status, created_at, last_seen_at) "
            "VALUES (?, 'conflict', 'high', ?, ?, 'conflict', ?, 'pending', "
            "'2025-01-01T00:00:00+00:00', '2025-01-01T00:00:00+00:00')",
            (fp, eid, json.dumps(sorted([m1, m2])), json.dumps({"differs_on": ["money"]})),
        )


def _make_settings(tmp_path: Path, *, trust_proxy: bool = False) -> Settings:
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    tok = data / "token"
    tok.write_text("fleet-tok-val\n", encoding="utf-8")
    return Settings(
        data_dir=data,
        token_file=tok,
        host="127.0.0.1",
        port=47901,
        max_content_bytes=65_536,
        rate_limit_per_minute=1000,
        console_enabled=True,
        trust_proxy=trust_proxy,
    )


def _console_app(
    settings: Settings,
    store: MemoryStore,
    tokens: dict[str, tuple[str, int | None]],
    *,
    allowed_hosts: list[str] | None = None,
):
    class _FakeVerifier:
        async def verify_token(self, token: str):
            hit = tokens.get(token)
            if hit is None:
                return None
            cid, exp = hit
            return AccessToken(token=token, client_id=cid, scopes=[], expires_at=exp)

    ts = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts or ["127.0.0.1", "127.0.0.1:*", "localhost", "localhost:*"],
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*"],
    )
    mcp = FastMCP("test", transport_security=ts)
    registered = frozenset({"stats", "review_cards", "answer_card", "receipts", "undo"})

    async def db_read(fn, *a, **kw):
        return fn(*a, **kw)

    async def db_write(fn, *a, **kw):
        return fn(*a, **kw)

    register_console_routes(
        mcp, settings, store, _FakeVerifier(), registered=registered, db_read=db_read, db_write=db_write
    )
    return mcp.streamable_http_app()


# ------------------------------------------------------------------ AUD-H05: webhooks SSRF + pinning


def test_webhook_blocks_ssrf_ips_and_pins_resolved_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECALLKEEPER_WEBHOOK_ALLOW_PRIVATE", raising=False)
    for bad in (
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.1/hook",
        "https://172.16.0.5/hook",
        "https://192.168.1.1/hook",
        "https://127.0.0.1/hook",
        "https://[::1]/hook",
        "https://[::ffff:169.254.169.254]/hook",
        "https://[::ffff:127.0.0.1]/hook",
        "https://localhost/hook",
        "https://sub.localhost/hook",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://[fe80::1%25eth0]/hook",
        "http://127.0.0.1:8080/hook",
    ):
        with pytest.raises(ValueError):
            validate_webhook_url(bad)

    # DNS hostname resolving to a blocked IP is rejected at delivery time.
    def _private_gai(host, port, type=0):  # noqa: A002
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))]

    with patch("recallkeeper_mcp.webhooks.socket.getaddrinfo", side_effect=_private_gai):
        with pytest.raises(ValueError, match="blocked IP"):
            send_review_card_webhook("https://rebind.example/hook", 1)

    # Public hostname pins the resolved IP on connect while preserving SNI and Host header.
    seen: dict[str, object] = {}

    def _public_gai(host, port, type=0):  # noqa: A002
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    raw_sock = MagicMock()
    tls_sock = MagicMock()

    def _connect(addr):
        seen["connect_addr"] = addr

    def _wrap_socket(sock, server_hostname=None):
        seen["sni"] = server_hostname
        return tls_sock

    raw_sock.connect.side_effect = _connect
    mock_ctx = MagicMock()
    mock_ctx.wrap_socket.side_effect = _wrap_socket
    mock_resp = MagicMock(status=200)
    mock_resp.read.return_value = b""
    mock_http = MagicMock()
    mock_http.getresponse.return_value = mock_resp

    with (
        patch("recallkeeper_mcp.webhooks.socket.getaddrinfo", side_effect=_public_gai),
        patch("recallkeeper_mcp.webhooks.socket.socket", return_value=raw_sock),
        patch("recallkeeper_mcp.webhooks.ssl.create_default_context", return_value=mock_ctx),
        patch("recallkeeper_mcp.webhooks.http.client.HTTPConnection", return_value=mock_http),
    ):
        assert send_review_card_webhook("https://hooks.example.com/hook", 3, timeout_s=2) is True

    assert seen["connect_addr"] == ("93.184.216.34", 443)
    assert seen["sni"] == "hooks.example.com"
    host_headers = [c.args for c in mock_http.putheader.call_args_list if c.args[0] == "Host"]
    assert host_headers == [("Host", "hooks.example.com")]


def test_webhook_allow_private_opt_in_still_blocks_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hits: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            hits.append(self.path)
            if self.path.startswith("/r/"):
                code = int(self.path.split("/")[2])
                self.send_response(code)
                self.send_header("Location", "/target")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("RECALLKEEPER_WEBHOOK_ALLOW_PRIVATE", "1")
        for code in (301, 302, 303, 307, 308):
            hits.clear()
            assert send_review_card_webhook(f"http://127.0.0.1:{port}/r/{code}", 1, timeout_s=2) is False
            assert hits == [f"/r/{code}"]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)
    # Also ensure ssl module stays imported cleanly for mypy/ruff.
    assert ssl.PROTOCOL_TLS_CLIENT is not None


# ------------------------------------------------------------------ AUD-H07 + AUD-M09 + AUD-L07: compliance


def test_purge_subject_removes_summaries_relinks_chains_and_scrubs_aux(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "purge.db")
    try:
        s.add_entity("TripLog", "thing")
        ent_id = s.add_entity("TargetOrg", "org")["id"]
        for k in range(10):
            s.add_entity(f"Other{k}", "thing")
            s.remember(f"Other note {k}", "fact", "abacus", entities=[f"Other{k}"])
        ids: list[str] = []
        for i in range(FOLD_MIN_OLD + 1):
            is_alice = i == 0
            text = "Trip seat preference 9Z window" if is_alice else f"Trip seat preference {i}A window"
            mid = s.remember(text, "fact", "abacus", subject="seat", entities=["TripLog"])
            with s._write_transaction():
                s._conn.execute(
                    "UPDATE memories SET principal = ?, created_at = ? WHERE id = ?",
                    (
                        "alice" if is_alice else "bob",
                        f"2023-0{i + 1}-01T00:00:00+00:00" if i < FOLD_MIN_OLD else "2024-12-20T00:00:00+00:00",
                        mid,
                    ),
                )
            ids.append(mid)
        run_summaries(s, date(2025, 1, 1))
        summary_row = s._conn.execute(
            "SELECT id, content FROM memories WHERE source_bot = 'system' AND tags LIKE '%\"summary\"%'"
        ).fetchone()
        assert summary_row is not None and "9Z" in summary_row["content"]

        # Legal hold on the affected summary blocks the entire purge.
        set_legal_hold(s, summary_row["id"], hold=True, reason="summary hold")
        with pytest.raises(ValueError, match="legal hold"):
            purge_subject(s, principal="alice", dry_run=False)
        assert s._conn.execute("SELECT 1 FROM memories WHERE id = ?", (ids[0],)).fetchone() is not None
        set_legal_hold(s, summary_row["id"], hold=False, reason="release")

        # Aux residuals and supersede chain c1 -> c2 -> c3.
        me = s.remember("Alice works at TargetOrg", "fact", "abacus", entities=["TargetOrg"])
        with s._write_transaction():
            s._conn.execute("UPDATE memories SET principal = 'alice' WHERE id = ?", (me,))
            s._conn.execute(
                "INSERT INTO auto_changes (key, created_at, kind, description, memory_ids, ref, actor) "
                "VALUES ('ent:1', '2024-01-02T00:00:00+00:00', 'entity_added', 'Added TargetOrg', ?, ?, 'system')",
                (json.dumps([me]), ent_id),
            )
            s._conn.execute(
                "INSERT INTO summary_state (scope, signature, built_at, summary_id, disabled) "
                "VALUES (?, 'sig1', '2024-01-02T00:00:00+00:00', NULL, 0)",
                (f"series:{ent_id}",),
            )
            s._conn.execute(
                "INSERT INTO rejected_values (key, content_hash, subject_key, value_key, memory_id, "
                "reason, created_at, created_by, written_by) "
                "VALUES ('rk:1', 'h1', ?, 'text:alice', ?, 'wrong', '2024-01-02T00:00:00+00:00', 'robin', 'fleet')",
                (json.dumps({"entities": [ent_id]}), me),
            )
            s._conn.execute(
                "INSERT INTO feedback (created_at, rating, about, memory_id, note, written_by) "
                "VALUES ('2024-01-02T00:00:00+00:00', 'wrong', 'recall', ?, 'note', 'fleet')",
                (me,),
            )
            s._conn.execute(
                "INSERT INTO pending_review (fingerprint, flag_type, severity, entity_id, memory_ids, "
                "summary, detail, status, created_at, last_seen_at) "
                "VALUES ('fp:ent', 'stale_dated', 'low', ?, '[]', 'stale', '{}', 'pending', "
                "'2024-01-02T00:00:00+00:00', '2024-01-02T00:00:00+00:00')",
                (ent_id,),
            )
        c1 = s.remember("Chain v1 fact", "fact", "abacus")
        c2 = s.remember("Chain v2 fact", "fact", "abacus")
        c3 = s.remember("Chain v3 fact", "fact", "abacus")
        with s._write_transaction():
            s._conn.execute("UPDATE memories SET principal = 'alice' WHERE id = ?", (c2,))
            s._conn.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (c2, c1))
            s._conn.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (c3, c2))

        dry = purge_subject(s, entity="TargetOrg", principal="alice", dry_run=True)
        assert dry["dry_run"] is True and dry["summaries_affected"] == 1 and dry["purged"] == 0

        res = purge_subject(s, entity="TargetOrg", principal="alice", dry_run=False)
        assert res["summaries_purged"] == 1
        assert s._conn.execute("SELECT 1 FROM memories WHERE id = ?", (summary_row["id"],)).fetchone() is None
        assert s.recall("9Z", viewer="abacus", client_id="fleet") == []
        # Surviving sibling row folded into deleted summary is unfolded back.
        assert s._conn.execute("SELECT hidden_by FROM memories WHERE id = ?", (ids[1],)).fetchone()[0] is None
        # Supersede chain relinks c1 -> c3 instead of reviving c1.
        assert s._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (c1,)).fetchone()[0] == c3
        assert s._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (c3,)).fetchone()[0] is None
        # Aux tables scrubbed.
        assert s._conn.execute("SELECT COUNT(*) FROM auto_changes WHERE ref = ?", (ent_id,)).fetchone()[0] == 0
        assert s._conn.execute("SELECT COUNT(*) FROM summary_state WHERE scope = ?", (f"series:{ent_id}",)).fetchone()[0] == 0
        assert s._conn.execute("SELECT COUNT(*) FROM rejected_values WHERE memory_id = ?", (me,)).fetchone()[0] == 0
        assert s._conn.execute("SELECT COUNT(*) FROM feedback WHERE memory_id = ?", (me,)).fetchone()[0] == 0
        assert s._conn.execute("SELECT COUNT(*) FROM pending_review WHERE entity_id = ?", (ent_id,)).fetchone()[0] == 0
    finally:
        s.close()


def test_audit_sanitize_before_truncate_raw_conn_lock_and_rollback_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_val = "sk" + "-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
    # Space before the token so word-boundary regex matches; truncated at char 500 it loses length.
    straddling = ("x" * 484) + " " + secret_val
    redacted = _sanitize_detail(straddling)
    assert redacted.startswith("<redacted:")
    assert ("sk" + "-" + "A1b2C3") not in redacted

    db = tmp_path / "race.db"
    s = _make_store(db)
    s.close()
    c1 = sqlite3.connect(str(db), isolation_level=None, timeout=5)
    c2 = sqlite3.connect(str(db), isolation_level=None, timeout=5)
    try:
        record_audit_event(c1, action="seed", tool="t", client_id="fleet")
        # Interleaving on autocommit connections must not fork the chain (BEGIN IMMEDIATE serializes).
        real_compute = __import__(
            "recallkeeper_mcp.compliance", fromlist=["_compute_entry_hash"]
        )._compute_entry_hash
        state = {"fired": False, "c2_err": None}

        def _hook(**kw):
            if not state["fired"]:
                state["fired"] = True
                try:
                    c2.execute("PRAGMA busy_timeout = 50")
                    record_audit_event(c2, action="ev2", tool="t", client_id="fleet")
                except sqlite3.OperationalError as exc:
                    state["c2_err"] = str(exc)
            return real_compute(**kw)

        with patch("recallkeeper_mcp.compliance._compute_entry_hash", side_effect=_hook):
            record_audit_event(c1, action="ev1", tool="t", client_id="fleet")
        assert state["c2_err"] is not None
        assert verify_audit_chain(c1)["ok"] is True
    finally:
        c1.close()
        c2.close()

    sink = tmp_path / "audit.jsonl"
    monkeypatch.setenv("RECALLKEEPER_AUDIT_JSONL_PATH", str(sink))
    s2 = _make_store(tmp_path / "sink.db")
    try:
        with pytest.raises(RuntimeError):
            with s2._write_transaction():
                record_audit_event(s2, action="phantom", tool="t", client_id="fleet", detail="rb")
                raise RuntimeError("abort")
        assert list_audit_events(s2) == []
        assert not sink.exists()
    finally:
        s2.close()


def test_set_legal_hold_auth_and_retention_cards_governed_edges(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "lh_ret.db")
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
                    role="admin",
                ),
                "ro-member": ClientPolicy(
                    client_id="ro-member",
                    allowed_bots=frozenset({"abacus"}),
                    owner_words=False,
                    sensitivity_read=frozenset(),
                    write=False,
                    tools_denied=frozenset(),
                    role="member",
                ),
                "rw-admin": ClientPolicy(
                    client_id="rw-admin",
                    allowed_bots=frozenset({"abacus"}),
                    owner_words=False,
                    sensitivity_read=frozenset(),
                    write=True,
                    tools_denied=frozenset(),
                    role="admin",
                ),
                "rw-member": ClientPolicy(
                    client_id="rw-member",
                    allowed_bots=frozenset({"abacus", "robin"}),
                    owner_words=False,
                    sensitivity_read=frozenset(),
                    write=True,
                    tools_denied=frozenset(),
                    role="member",
                ),
                "rw-owner": ClientPolicy(
                    client_id="rw-owner",
                    allowed_bots=frozenset({"abacus", "robin"}),
                    owner_words=True,
                    sensitivity_read=frozenset(),
                    write=True,
                    tools_denied=frozenset(),
                    role="member",
                ),
            }
        )
        m = s.remember("Shared memo", "fact", "abacus")
        with pytest.raises(PermissionError):
            set_legal_hold(s, m, hold=True, client_id="ro-member", actor_bot="abacus")
        with pytest.raises(PermissionError):
            set_legal_hold(s, m, hold=True, client_id="rw-member", actor_bot="abacus")
        assert set_legal_hold(s, m, hold=True, client_id="rw-owner", actor_bot="abacus")["legal_hold"] is True
        assert set_legal_hold(s, m, hold=False, client_id="rw-owner", actor_bot="abacus")["legal_hold"] is False
        assert set_legal_hold(s, m, hold=True, client_id="rw-admin", actor_bot="abacus")["legal_hold"] is True
        assert set_legal_hold(s, m, hold=False, client_id="rw-admin", actor_bot="abacus")["legal_hold"] is False

        # Retention preserves note=1 owner_words rule with requested_kind=NULL and skips folded notes.
        today = date(2026, 6, 1)
        old_iso = (today - timedelta(days=120)).isoformat() + "T00:00:00+00:00"
        gov_null = s.remember("Owner rule null req", "rule", "robin", provenance="owner_words", created_at=old_iso)
        folded = s.remember("Folded note", "fact", "abacus", created_at=old_iso)
        with s._write_transaction():
            s._conn.execute("UPDATE memories SET note = 1, requested_kind = NULL WHERE id = ?", (gov_null,))
            s._conn.execute("UPDATE memories SET note = 1, hidden_by = 'sum-1' WHERE id = ?", (folded,))
        apply_retention_policy(s, note_max_days=30, dry_run=False, today=today)
        assert s._conn.execute("SELECT forgotten_at FROM memories WHERE id = ?", (gov_null,)).fetchone()[0] is None
        assert s._conn.execute("SELECT forgotten_at FROM memories WHERE id = ?", (folded,)).fetchone()[0] is None

        # cards._require_owner_for_retired blocks non-owner retiring note=1 owner_words rule.
        s.add_entity("PolicyItem", "thing")
        r1 = s.remember("Always keep backups", "rule", "robin", provenance="owner_words", entities=["PolicyItem"])
        r2 = s.remember("Never keep backups", "rule", "robin", provenance="owner_words", entities=["PolicyItem"])
        with s._write_transaction():
            s._conn.execute("UPDATE memories SET note = 1, requested_kind = 'rule' WHERE id = ?", (r1,))
        _seed_conflict(s, "PolicyItem", r1, r2, "fp:pol")
        card = next(c for c in review_cards(s, viewer="robin", client_id="rw-member")["cards"] if c["topic"] == "PolicyItem")
        retire_r1 = "pick_2" if card["answers"][0]["text"].startswith("Always") else "pick_1"
        with pytest.raises(ValueError):
            with s._write_transaction():
                answer_card(s, card["card_id"], retire_r1, "robin", client_id="rw-member")
    finally:
        install_policies({})
        s.close()


# ------------------------------------------------------------------ AUD-H04/H08 + AUD-M06/M07/M08 + AUD-L08: console & scheduler


def test_console_audit_scoping_session_caps_csrf_exp_and_host(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, trust_proxy=True)
    s = _make_store(settings.db_path, _ConstEmb())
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
                    role="admin",
                ),
                "scoped-approver": ClientPolicy(
                    client_id="scoped-approver",
                    allowed_bots=frozenset({"abacus"}),
                    owner_words=False,
                    sensitivity_read=frozenset(),
                    write=True,
                    tools_denied=frozenset(),
                    projects=frozenset({"proj-a"}),
                    role="approver",
                ),
                "scoped-admin": ClientPolicy(
                    client_id="scoped-admin",
                    allowed_bots=frozenset({"abacus"}),
                    owner_words=False,
                    sensitivity_read=RESTRICTED,
                    write=True,
                    tools_denied=frozenset(),
                    teams=frozenset({"team-a"}),
                    role="admin",
                ),
                "full-admin": ClientPolicy(
                    client_id="full-admin",
                    allowed_bots=frozenset({"abacus"}),
                    owner_words=False,
                    sensitivity_read=RESTRICTED,
                    write=True,
                    tools_denied=frozenset(),
                    role="admin",
                ),
                "oidc:spoof": ClientPolicy(
                    client_id="oidc:spoof",
                    allowed_bots=frozenset({"abacus"}),
                    owner_words=False,
                    sensitivity_read=frozenset(),
                    write=False,
                    tools_denied=frozenset(),
                    role="member",
                    ephemeral=False,
                ),
                "oidc:short": ClientPolicy(
                    client_id="oidc:short",
                    allowed_bots=frozenset({"abacus"}),
                    owner_words=False,
                    sensitivity_read=frozenset(),
                    write=False,
                    tools_denied=frozenset(),
                    role="member",
                    ephemeral=True,
                ),
            }
        )
        record_audit_event(
            s, action="read", tool="recall", client_id="fleet",
            principal="robin", scope="project", scope_key="secret-proj-b",
            sensitivity="medical", detail="secret-proj-b medical read",
        )
        app = _console_app(
            settings,
            s,
            {
                "tok-fleet": ("fleet", None),
                "tok-sa": ("scoped-approver", None),
                "tok-sadm": ("scoped-admin", None),
                "tok-fadm": ("full-admin", None),
                "tok-spoof": ("oidc:spoof", None),
                "tok-short": ("oidc:short", int(time.time()) + 60),
                "tok-expired": ("oidc:short", int(time.time()) - 10),
            },
        )
        with TestClient(app, base_url="http://127.0.0.1:47901") as c:
            # Invalid Host rejected with 421.
            assert c.get("/console/login", headers={"host": "evil.example"}).status_code == 421

            # Missing CSRF on login POST returns 403.
            assert c.post("/console/login", data={"token": "tok-fleet"}).status_code == 403

            # Scoped approver and scoped admin denied /console/audit and home chain summary.
            for tok in ("tok-sa", "tok-sadm"):
                c.cookies.clear()
                assert _login_post(c, tok).status_code == 303
                assert c.get("/console/audit").status_code == 403
                assert "Audit chain" not in c.get("/console").text

            # Unscoped full-sensitivity admin allowed.
            c.cookies.clear()
            assert _login_post(c, "tok-fadm").status_code == 303
            old_sid = c.cookies.get(SESSION_COOKIE)
            assert c.get("/console/audit").status_code == 200

            # Re-login deletes previous session cookie entry.
            assert _login_post(c, "tok-sa").status_code == 303
            c.cookies.set(SESSION_COOKIE, old_sid)
            assert c.get("/console/audit", follow_redirects=False).status_code == 303

            # Expired token rejected with 401; short-lived token caps cookie Max-Age.
            c.cookies.clear()
            assert _login_post(c, "tok-expired").status_code == 401
            r_short = _login_post(c, "tok-short")
            assert r_short.status_code == 303
            assert "max-age=28800" not in r_short.headers["set-cookie"].lower()

            # X-Forwarded-Proto honored only when trust_proxy=True.
            r_fwd = c.get("/console/login", headers={"x-forwarded-proto": "https"})
            assert "secure" in r_fwd.headers["set-cookie"].lower()

            # Static client named oidc:spoof with ephemeral=False is NOT ephemeral.
            c.cookies.clear()
            assert _login_post(c, "tok-spoof").status_code == 303
            install_policies({"fleet": ClientPolicy("fleet", frozenset({"robin"}), True, RESTRICTED, True, frozenset(), role="admin")})
            assert c.get("/console", follow_redirects=False).status_code == 303

        # _https_cookie ignores X-Forwarded-Proto when trust_proxy=False.
        untrusted = _make_settings(tmp_path, trust_proxy=False)
        req = SimpleNamespace(headers={"x-forwarded-proto": "https"}, url=SimpleNamespace(scheme="http"))
        assert _https_cookie(untrusted, req) is False

        # Session eviction protection: lowpriv cannot evict fleet/admin sessions.
        cs = _ConsoleSessions(ttl_seconds=3600, max_sessions=4, max_sessions_per_client=2)
        fleet_pol = ClientPolicy("fleet", frozenset({"robin"}), True, RESTRICTED, True, frozenset(), role="admin")
        low_pol = ClientPolicy("low", frozenset({"abacus"}), False, frozenset(), False, frozenset(), role="member")
        fleet_sid, _ = cs.create(fleet_pol)
        for _ in range(20):
            cs.create(low_pol)
        assert cs.get(fleet_sid) is not None
        # When all slots are privileged, non-privileged login raises RuntimeError.
        cs_full = _ConsoleSessions(ttl_seconds=3600, max_sessions=1, max_sessions_per_client=1)
        cs_full.create(fleet_pol)
        with pytest.raises(RuntimeError, match="limit"):
            cs_full.create(low_pol)
    finally:
        install_policies({})
        s.close()


def test_console_atomic_audit_rollback_and_scheduler_invalid_console_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sink = tmp_path / "console_audit.jsonl"
    monkeypatch.setenv("RECALLKEEPER_AUDIT_JSONL_PATH", str(sink))
    settings = _make_settings(tmp_path)
    s = _make_store(settings.db_path, _ConstEmb())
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
                    role="admin",
                )
            }
        )
        s.add_entity("TeamBeta", "org")
        m1 = s.remember("Team beta budget is $100", "fact", "abacus", entities=["TeamBeta"])
        m2 = s.remember("Team beta budget is $200", "fact", "abacus", entities=["TeamBeta"])
        _seed_conflict(s, "TeamBeta", m1, m2, "fp:tb")
        card = review_cards(s, viewer="robin", client_id="fleet")["cards"][0]

        pub = s.remember("Lamp timer note", "fact", "abacus")
        cur = s._conn.execute(
            "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, "
            "status, resolution_note, created_at, last_seen_at) "
            "VALUES ('fp-u', 'stale_dated', 'low', ?, 's', 'dismissed', 'auto_closed: test', 'x', 'x')",
            (json.dumps([pub]),),
        )
        fid = int(cur.lastrowid or 0)
        s._conn.commit()
        with s._write_transaction():
            rid = write_receipt(s, "card_auto_closed", "Auto closed", memory_ids=[pub], ref={"flag_ids": [fid]})

        app = _console_app(settings, s, {"tok-fleet": ("fleet", None)})
        from recallkeeper_mcp import web_console as wc

        with patch.object(wc, "record_audit_event", side_effect=OSError("audit down")):
            with TestClient(app, base_url="http://127.0.0.1:47901", raise_server_exceptions=False) as c:
                assert _login_post(c, "tok-fleet").status_code == 303
                csrf = c.cookies.get(CSRF_COOKIE)
                assert c.post(f"/console/cards/{card['card_id']}/answer", data={"csrf_token": csrf, "choice": "pick_1"}).status_code == 500
                assert c.post(f"/console/receipts/{rid}/undo", data={"csrf_token": csrf}).status_code == 500

        assert s._conn.execute("SELECT COUNT(*) FROM memories WHERE id IN (?, ?) AND superseded_by IS NOT NULL", (m1, m2)).fetchone()[0] == 0
        assert s._conn.execute("SELECT undone_at FROM auto_changes WHERE key = ?", (rid,)).fetchone()[0] is None
        assert list_audit_events(s) == []
        assert not sink.exists()

        # Scheduler omits invalid console_url instead of skipping webhook delivery.
        monkeypatch.setenv("RECALLKEEPER_WEBHOOK_URL", "https://hooks.slack.com/services/T/B/X")
        monkeypatch.setenv("RECALLKEEPER_CONSOLE", "1")
        monkeypatch.setenv("RECALLKEEPER_PUBLIC_URL", "http://rk.internal:8000")
        captured: list[tuple[tuple, dict]] = []
        def _fake_send(*a, **kw) -> bool:
            captured.append((a, kw))
            return True

        with (
            patch.object(s, "run_audit", return_value={}),
            patch("recallkeeper_mcp.webhooks.send_review_card_webhook", side_effect=_fake_send),
        ):
            Scheduler(store=s, data_dir=tmp_path)._run_audit()
        assert len(captured) == 1
        assert captured[0][1]["console_url"] is None
    finally:
        install_policies({})
        s.close()
