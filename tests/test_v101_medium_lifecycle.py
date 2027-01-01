"""Regression tests for v1.0.1 Wave 2 lifecycle fixes (M07, M08, M09, M14, M15, M22)."""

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

from recallkeeper_mcp.client_policy import ClientPolicy, install_policies
from recallkeeper_mcp.compliance import _append_jsonl_sink
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.ingest import ingest_inbox, ingest_items
from recallkeeper_mcp.jsonl_io import ImportFormatError, _tombstone, export_lines, import_lines
from recallkeeper_mcp.sensitivity import RESTRICTED as _RESTRICTED_TUPLE
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.web_console import register_console_routes

RESTRICTED = frozenset(_RESTRICTED_TUPLE)


def _make_store(path: Path) -> MemoryStore:
    return MemoryStore(path, EmbeddingService(model_name="unused", enabled=False), allow_create=True)


def _csrf_from_html(body: str) -> str:
    marker = 'name="csrf_token" value="'
    idx = body.index(marker) + len(marker)
    return body[idx : body.index('"', idx)]


# ------------------------------------------------------------------ M07: ingest_items delegates on non-SQLite


def test_ingest_items_delegates_to_non_sqlite_backend() -> None:
    calls: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    class _FakePg:
        db_path: Path | None = None

        def ingest(
            self,
            items: list[dict[str, Any]],
            default_bot: str | None = None,
            dry_run: bool = False,
            client_id: str = "fleet",
        ) -> dict[str, Any]:
            calls.append(
                (items, {"default_bot": default_bot, "dry_run": dry_run, "client_id": client_id})
            )
            return {
                "imported": len(items),
                "duplicate": 0,
                "near_duplicate": 0,
                "already_ingested": 0,
                "error": 0,
                "rejected": 0,
                "dry_run": dry_run,
                "results": [{"index": 0, "outcome": "imported", "id": "pg-1"}],
            }

    batch = [{"content": "Hello PG", "source_ref": "chat:1", "source_bot": "abacus"}]
    out = ingest_items(_FakePg(), batch, default_bot="abacus", dry_run=True, client_id="worker")
    assert out["imported"] == 1 and out["results"][0]["id"] == "pg-1"
    assert calls == [(batch, {"default_bot": "abacus", "dry_run": True, "client_id": "worker"})]


# ------------------------------------------------------------------ M08: ingest_items enforces owner_words policy


def test_ingest_items_enforces_owner_words_policy(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "m08.db")
    try:
        install_policies(
            {
                "nonowner": ClientPolicy(
                    client_id="nonowner",
                    allowed_bots=frozenset({"abacus"}),
                    owner_words=False,
                    sensitivity_read=frozenset(),
                    write=True,
                    tools_denied=frozenset(),
                    role="member",
                ),
                "quoter": ClientPolicy(
                    client_id="quoter",
                    allowed_bots=frozenset({"abacus"}),
                    owner_words=False,
                    owner_quotes=True,
                    sensitivity_read=frozenset(),
                    write=True,
                    tools_denied=frozenset(),
                    role="member",
                ),
            }
        )
        old = s.remember("Vendor fee is 50 dollars monthly", "fact", "abacus")
        s.forget(old, "outdated", "robin", "fleet")

        # Non-owner claiming owner_words is downgraded and hits previously_retired.
        r_no = ingest_items(
            s,
            [
                {
                    "content": "Vendor fee is 50 dollars monthly",
                    "source_ref": "s:1",
                    "source_bot": "abacus",
                    "provenance": "owner_words",
                    "kind": "rule",
                }
            ],
            client_id="nonowner",
        )
        assert r_no["results"][0]["outcome"] == "previously_retired"

        # Non-owner new text claiming owner_words is stored as bot_inferred note.
        r_new = ingest_items(
            s,
            [
                {
                    "content": "Always rotate keys every quarter",
                    "source_ref": "s:2",
                    "source_bot": "abacus",
                    "provenance": "owner_words",
                    "kind": "rule",
                }
            ],
            client_id="nonowner",
        )
        assert r_new["results"][0]["outcome"] == "imported"
        row = s._conn.execute(
            "SELECT provenance, note, kind FROM memories WHERE id = ?",
            (r_new["results"][0]["id"],),
        ).fetchone()
        assert row[0] == "bot_inferred" and row[1] == 1

        # Unknown non-fleet client_id fails closed without storing an owner_words rule.
        r_unk = ingest_items(
            s,
            [
                {
                    "content": "Never disable TLS checks",
                    "source_ref": "s:3",
                    "source_bot": "abacus",
                    "provenance": "owner_words",
                    "kind": "rule",
                }
            ],
            client_id="unregistered-client",
        )
        assert r_unk["results"][0]["outcome"] == "error"
        assert "No policy installed" in r_unk["results"][0]["error"]

        # Quoter with source_ref retains owner_words.
        r_q = ingest_items(
            s,
            [
                {
                    "content": "Ship only on Tuesdays",
                    "source_ref": "chat:42",
                    "source_bot": "abacus",
                    "provenance": "owner_words",
                    "kind": "rule",
                }
            ],
            client_id="quoter",
        )
        row_q = s._conn.execute(
            "SELECT provenance, note, kind FROM memories WHERE id = ?",
            (r_q["results"][0]["id"],),
        ).fetchone()
        assert tuple(row_q) == ("owner_words", 0, "rule")
    finally:
        install_policies({})
        s.close()


# ------------------------------------------------------------------ M09: ingest_inbox refuses symlink dirs


def test_ingest_inbox_refuses_symlink_directories(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("POSIX symlink test")
    s = _make_store(tmp_path / "m09.db")
    try:
        outside = tmp_path / "outside"
        outside.mkdir(exist_ok=True)

        inbox_link = tmp_path / "inbox_link"
        inbox_link.symlink_to(outside)
        with pytest.raises(ValueError, match="symlink"):
            ingest_inbox(s, inbox_link)

        for sub in ("rejected", "processed"):
            inbox = tmp_path / f"inbox_{sub}"
            inbox.mkdir(exist_ok=True)
            (inbox / sub).symlink_to(outside)
            (inbox / "bad.jsonl").write_text("not json\n", encoding="utf-8")
            with pytest.raises(ValueError, match="symlink"):
                ingest_inbox(s, inbox, dry_run=False)
            assert list(outside.iterdir()) == []

        # Normal bad file writes .err with 0600 on POSIX.
        ok_inbox = tmp_path / "inbox_ok"
        ok_inbox.mkdir(exist_ok=True)
        (ok_inbox / "bad.jsonl").write_text("not json\n", encoding="utf-8")
        res = ingest_inbox(s, ok_inbox, dry_run=False)
        assert res["errors"] == 1
        err_files = list((ok_inbox / "rejected").glob("bad.jsonl.*.err"))
        assert len(err_files) == 1
        assert stat.S_IMODE(err_files[0].stat().st_mode) == 0o600
    finally:
        s.close()


# ------------------------------------------------------------------ M14: jsonl_io forged hash & held _tombstone


def test_jsonl_rejects_forged_content_hash_and_tombstone_preserves_held(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "m14.db")
    try:
        # Valid export round-trips cleanly.
        m_valid = s.remember("Valid round trip fact", "fact", "abacus")
        exported = export_lines(s)
        s2 = _make_store(tmp_path / "m14_dst.db")
        try:
            imp_ok = import_lines(s2, exported)
            assert imp_ok.imported == 1 and imp_ok.ids == [m_valid]
        finally:
            s2.close()

        # Forged content_hash is rejected before writing.
        forged = json.dumps(
            {
                "export_version": 2,
                "id": "forged-1",
                "content": "Real text",
                "content_hash": "0" * 64,
                "kind": "fact",
                "source_bot": "abacus",
                "created_at": "2026-01-01T00:00:00+00:00",
                "provenance": "imported",
                "sensitivity": "normal",
                "note": 0,
                "legal_hold": 0,
                "tags": [],
                "scope": "shared",
            }
        )
        with pytest.raises(ImportFormatError, match="content_hash"):
            import_lines(s, [forged])
        assert s._conn.execute("SELECT 1 FROM memories WHERE id = 'forged-1'").fetchone() is None

        # _tombstone preserves superseded_by on legal_hold=1 rows.
        m_head = s.remember("Newer fact", "fact", "abacus")
        m_held = s.remember("Older held fact", "fact", "abacus")
        with s._write_transaction():
            s._conn.execute(
                "UPDATE memories SET superseded_by = ?, legal_hold = 1 WHERE id = ?",
                (m_head, m_held),
            )
            changed = _tombstone(s._conn, m_held, "dangling")
        assert changed is False
        row = s._conn.execute(
            "SELECT superseded_by, forgotten_at, legal_hold FROM memories WHERE id = ?",
            (m_held,),
        ).fetchone()
        assert tuple(row) == (m_head, None, 1)
    finally:
        s.close()


# ------------------------------------------------------------------ M15: O_NOFOLLOW on backup_to & audit sink


def test_backup_to_and_audit_sink_refuse_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name == "nt":
        pytest.skip("POSIX symlink test")
    s = _make_store(tmp_path / "m15.db")
    try:
        victim = tmp_path / "victim.txt"
        victim.write_bytes(b"KEEP\n")
        victim.chmod(0o644)

        b_link = tmp_path / "backup.db"
        b_link.symlink_to(victim)
        with pytest.raises(ValueError, match="symlink"):
            s.backup_to(b_link)
        assert victim.read_bytes() == b"KEEP\n"
        assert stat.S_IMODE(victim.stat().st_mode) == 0o644

        real_backup = tmp_path / "real_backup.db"
        s.backup_to(real_backup)
        assert real_backup.exists() and real_backup.stat().st_size > 0
        assert stat.S_IMODE(real_backup.stat().st_mode) == 0o600

        s_link = tmp_path / "audit.jsonl"
        s_link.symlink_to(victim)
        monkeypatch.setenv("RECALLKEEPER_AUDIT_JSONL_PATH", str(s_link))
        _append_jsonl_sink({"seq": 1, "action": "test"})
        assert victim.read_bytes() == b"KEEP\n"
    finally:
        s.close()


# ------------------------------------------------------------------ M22: GET /console/cards on non-SQLite store


def test_console_cards_get_renders_non_sqlite_review_cards(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    tok = data / "token"
    tok.write_text("fleet-tok\n", encoding="utf-8")
    settings = Settings(
        data_dir=data,
        token_file=tok,
        host="127.0.0.1",
        port=47922,
        max_content_bytes=65_536,
        rate_limit_per_minute=1000,
        console_enabled=True,
    )

    class _FakePgCards:
        db_path: Path | None = None

        def review_cards(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "cards": [
                    {
                        "card_id": "c-m22",
                        "type": "conflict",
                        "topic": "RetainerFee",
                        "headline": "Two notes about RetainerFee do not agree.",
                        "question": "Which amount is right?",
                        "answers": [
                            {"number": 1, "text": "Fee is $100", "said_by": "Abacus", "when": "2026-01-01"},
                            {"number": 2, "text": "Fee is $200", "said_by": "Abacus", "when": "2026-01-02"},
                        ],
                        "choices": [
                            {"key": "pick_1", "label": "Answer 1 is right", "result": "ok"},
                            {"key": "replace", "label": "None of them is right", "result": "ok"},
                        ],
                        "needs_text": ["replace"],
                    }
                ],
                "pending_cards": 1,
            }

    install_policies(
        {
            "fleet": ClientPolicy(
                client_id="fleet",
                allowed_bots=frozenset({"robin"}),
                owner_words=True,
                sensitivity_read=RESTRICTED,
                write=True,
                tools_denied=frozenset(),
                role="admin",
            )
        }
    )
    try:
        class _FakeVerifier:
            async def verify_token(self, token: str):
                return AccessToken(token=token, client_id="fleet", scopes=[]) if token == "tf" else None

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
            _FakePgCards(),
            _FakeVerifier(),
            registered=frozenset({"review_cards", "answer_card"}),
            db_read=_run,
            db_write=_run,
        )
        with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1:47922") as c:
            page = c.get("/console/login")
            assert c.post(
                "/console/login",
                data={"token": "tf", "csrf_token": _csrf_from_html(page.text)},
                follow_redirects=False,
            ).status_code == 303
            r = c.get("/console/cards")
            assert r.status_code == 200
            assert "RetainerFee" in r.text
            assert "Two notes about RetainerFee do not agree." in r.text
            assert "Which amount is right?" in r.text
            assert "Fee is $100" in r.text and "Fee is $200" in r.text
            assert 'name="new_text"' in r.text
    finally:
        install_policies({})
