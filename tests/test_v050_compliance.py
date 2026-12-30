"""Tests for v0.5.0 Wave 2 compliance module, retention, legal holds, and subject purge."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from recallkeeper_mcp.cards import review_cards
from recallkeeper_mcp.compliance import (
    GENESIS_HASH,
    apply_retention_policy,
    list_audit_events,
    purge_subject,
    record_audit_event,
    set_legal_hold,
    verify_audit_chain,
)
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.upkeep import run_upkeep


def _ensure_v11_schema(conn: sqlite3.Connection) -> None:
    """Install v11 columns/table when running before migration v11 lands; no-op once live."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)")}
    if "principal" not in cols:
        conn.execute("ALTER TABLE memories ADD COLUMN principal TEXT")
    if "legal_hold" not in cols:
        conn.execute("ALTER TABLE memories ADD COLUMN legal_hold INTEGER NOT NULL DEFAULT 0")
    if "legal_hold_reason" not in cols:
        conn.execute("ALTER TABLE memories ADD COLUMN legal_hold_reason TEXT")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS access_audit_log ("
        "seq INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, action TEXT NOT NULL, "
        "tool TEXT NOT NULL, client_id TEXT NOT NULL, principal TEXT, actor_bot TEXT, "
        "scope TEXT, scope_key TEXT, sensitivity TEXT, target_ids TEXT NOT NULL DEFAULT '[]', "
        "detail TEXT NOT NULL DEFAULT '', prev_hash TEXT NOT NULL, entry_hash TEXT NOT NULL)"
    )
    conn.commit()


def _make_store(path: Path, emb: EmbeddingService | None = None) -> MemoryStore:
    s = MemoryStore(path, emb or EmbeddingService(model_name="unused", enabled=False), allow_create=True)
    _ensure_v11_schema(s._conn)
    return s


def test_audit_chain_append_list_verify_and_tamper_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sink = tmp_path / "audit" / "events.jsonl"
    monkeypatch.setenv("RECALLKEEPER_AUDIT_JSONL_PATH", str(sink))
    s = _make_store(tmp_path / "audit.db")
    try:
        empty = verify_audit_chain(s)
        assert empty == {
            "ok": True,
            "entries": 0,
            "head_hash": GENESIS_HASH,
            "broken_at_seq": None,
            "reason": None,
        }
        e1 = record_audit_event(
            s,
            action="remember",
            tool="remember",
            client_id="fleet",
            principal="alice",
            actor_bot="abacus",
            scope="shared",
            sensitivity="normal",
            target_ids=["m1"],
            detail="created",
        )
        fake_secret = "sk-" + "1234567890abcdefghijklmnop1234567890"
        e2 = record_audit_event(
            s,
            action="remember",
            tool="remember",
            client_id="worker",
            actor_bot="abacus",
            target_ids=["m2"],
            detail=f"token {fake_secret}",
        )
        e3 = record_audit_event(
            s,
            action="forget",
            tool="forget",
            client_id="fleet",
            target_ids=["m1"],
            detail="cleanup",
        )
        assert e1["prev_hash"] == GENESIS_HASH
        assert e2["prev_hash"] == e1["entry_hash"]
        assert e3["prev_hash"] == e2["entry_hash"]
        assert "redacted" in e2["detail"]
        assert fake_secret not in e2["detail"]

        # Raw sqlite3.Connection path works too.
        ok = verify_audit_chain(s._conn)
        assert ok["ok"] is True and ok["entries"] == 3 and ok["head_hash"] == e3["entry_hash"]

        listed = list_audit_events(s, limit=2)
        assert [x["seq"] for x in listed] == [e3["seq"], e2["seq"]]
        assert [x["seq"] for x in list_audit_events(s, action="forget")] == [e3["seq"]]
        assert [x["seq"] for x in list_audit_events(s, client_id="worker")] == [e2["seq"]]

        # SIEM JSONL sink captured all 3 events with 0600 mode on POSIX.
        assert sink.exists()
        if os.name != "nt":
            assert stat.S_IMODE(sink.stat().st_mode) == 0o600
        sink_lines = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines()]
        assert len(sink_lines) == 3
        assert sink_lines[-1]["entry_hash"] == e3["entry_hash"]
        assert fake_secret not in sink.read_text(encoding="utf-8")

        # Tamper detection: modified column.
        s._conn.execute("UPDATE access_audit_log SET detail = 'tampered' WHERE seq = ?", (e2["seq"],))
        s._conn.commit()
        bad_mod = verify_audit_chain(s)
        assert bad_mod["ok"] is False and bad_mod["broken_at_seq"] == e2["seq"]

        # Restore detail and tamper entry_hash.
        s._conn.execute(
            "UPDATE access_audit_log SET detail = ?, entry_hash = ? WHERE seq = ?",
            (e2["detail"], "f" * 64, e2["seq"]),
        )
        s._conn.commit()
        bad_hash = verify_audit_chain(s)
        assert bad_hash["ok"] is False and bad_hash["broken_at_seq"] == e2["seq"]

        # Restore entry_hash and delete interior row.
        s._conn.execute(
            "UPDATE access_audit_log SET entry_hash = ? WHERE seq = ?",
            (e2["entry_hash"], e2["seq"]),
        )
        s._conn.execute("DELETE FROM access_audit_log WHERE seq = ?", (e2["seq"],))
        s._conn.commit()
        bad_del = verify_audit_chain(s)
        assert bad_del["ok"] is False and bad_del["broken_at_seq"] == e3["seq"]
    finally:
        s.close()


def test_legal_hold_api_and_card_protection(tmp_path: Path) -> None:
    class ConstEmb:
        model_name = "const"
        enabled = True

        def embed_one(self, text: str):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def embed(self, texts: list[str]):
            return [self.embed_one(t) for t in texts]

    s = _make_store(tmp_path / "hold.db", ConstEmb())
    try:
        m1 = s.remember(
            "Vendor invoice amount is $100", "fact", "abacus",
            subject="inv", created_at="2026-01-01T10:00:00+00:00",
        )
        m2 = s.remember(
            "Vendor invoice amount is $200", "fact", "abacus",
            subject="inv", created_at="2026-01-02T10:00:00+00:00",
        )
        with pytest.raises(ValueError, match="Memory not found"):
            set_legal_hold(s, "does-not-exist", hold=True)

        res_set = set_legal_hold(s, m1, hold=True, reason="litigation preservation")
        assert res_set == {"id": m1, "legal_hold": True, "reason": "litigation preservation"}
        assert s._conn.execute("SELECT legal_hold FROM memories WHERE id = ?", (m1,)).fetchone()[0] == 1

        s.run_audit()
        card = review_cards(s, viewer="robin", client_id="fleet")["cards"][0]
        cid = card["card_id"]

        # Retiring held m1 via pick_2 or replace is blocked.
        with pytest.raises(ValueError, match="legal hold"):
            s.answer_card(cid, "pick_2", "robin", client_id="fleet")
        with pytest.raises(ValueError, match="legal hold"):
            s.answer_card(cid, "replace", "robin", new_text="Vendor invoice amount is $300", client_id="fleet")

        # Keeping held m1 while retiring unheld m2 via pick_1 succeeds.
        ans = s.answer_card(cid, "pick_1", "robin", client_id="fleet")
        assert ans["memories_replaced"] == 1
        assert s._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (m2,)).fetchone()[0] == m1

        res_clr = set_legal_hold(s, m1, hold=False, reason="hold lifted")
        assert res_clr["legal_hold"] is False
        assert s._conn.execute("SELECT legal_hold FROM memories WHERE id = ?", (m1,)).fetchone()[0] == 0
        actions = [e["action"] for e in list_audit_events(s)]
        assert actions == ["legal_hold_cleared", "legal_hold_set"]
    finally:
        s.close()


def test_retention_policy_and_upkeep_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _make_store(tmp_path / "ret.db")
    try:
        today = date(2026, 6, 1)
        old_iso = (today - timedelta(days=120)).isoformat() + "T12:00:00+00:00"
        fresh_iso = (today - timedelta(days=5)).isoformat() + "T12:00:00+00:00"

        old_note = s.remember("Old scratch note", "note", "abacus", created_at=old_iso)
        held_note = s.remember("Old held note", "note", "abacus", created_at=old_iso)
        set_legal_hold(s, held_note, hold=True, reason="keep")
        fresh_note = s.remember("Fresh note", "note", "abacus", created_at=fresh_iso)
        owner_rule = s.remember(
            "Never turn off alarms", "rule", "robin",
            provenance="owner_words", source_ref="c1", created_at=old_iso,
        )
        old_event = s.remember(
            "Old conference", "event", "abacus",
            event_date=(today - timedelta(days=90)).isoformat(), created_at=old_iso,
        )
        fresh_event = s.remember(
            "Recent conference", "event", "abacus",
            event_date=(today - timedelta(days=10)).isoformat(), created_at=old_iso,
        )

        # Default upkeep leaves keys unchanged when retention env vars are unset.
        monkeypatch.delenv("RECALLKEEPER_RETENTION_NOTE_DAYS", raising=False)
        monkeypatch.delenv("RECALLKEEPER_RETENTION_EVENT_DAYS", raising=False)
        base_out = run_upkeep(s, today=today, dry_run=True)
        assert "retention" not in base_out

        # Dry run reports counts without mutating.
        dry = apply_retention_policy(s, note_max_days=30, event_max_days=30, dry_run=True, today=today)
        assert dry == {"dry_run": True, "notes_would_retire": 1, "events_would_retire": 1, "total": 2}
        assert s._conn.execute("SELECT forgotten_at FROM memories WHERE id = ?", (old_note,)).fetchone()[0] is None

        # Opt-in upkeep executes retention and logs retention_applied.
        monkeypatch.setenv("RECALLKEEPER_RETENTION_NOTE_DAYS", "30")
        monkeypatch.setenv("RECALLKEEPER_RETENTION_EVENT_DAYS", "30")
        live_out = run_upkeep(s, today=today, dry_run=False)
        assert live_out["retention"] == {"dry_run": False, "notes_retired": 1, "events_retired": 1, "total": 2}

        def _forgotten(mid: str) -> bool:
            return s._conn.execute("SELECT forgotten_at FROM memories WHERE id = ?", (mid,)).fetchone()[0] is not None

        assert _forgotten(old_note) is True
        assert _forgotten(old_event) is True
        assert _forgotten(held_note) is False
        assert _forgotten(fresh_note) is False
        assert _forgotten(owner_rule) is False
        assert _forgotten(fresh_event) is False
        assert any(e["action"] == "retention_applied" for e in list_audit_events(s))
    finally:
        s.close()


def test_purge_subject_respects_legal_hold_and_anonymizes_audit(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "purge.db")
    try:
        s.add_entity("AcmeSubject", "person", description="Subject profile")
        m_ent = s.remember("Note mentioning AcmeSubject", "fact", "abacus", entities=["acmesubject"])
        m_prin = s.remember("Note by principal subj-user", "fact", "abacus")
        s._conn.execute("UPDATE memories SET principal = 'subj-user' WHERE id = ?", (m_prin,))
        s._conn.commit()
        m_keep = s.remember("Unrelated note to keep", "fact", "abacus")

        with pytest.raises(ValueError, match="at least one"):
            purge_subject(s)

        # Legal hold blocks the entire purge without deleting anything.
        set_legal_hold(s, m_ent, hold=True, reason="audit freeze")
        with pytest.raises(ValueError, match="legal hold"):
            purge_subject(s, entity="acmesubject", principal="subj-user", dry_run=False)
        assert s._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 3

        # Clear hold: dry run makes zero writes.
        set_legal_hold(s, m_ent, hold=False, reason="released")
        dry = purge_subject(s, entity="acmesubject", principal="subj-user", dry_run=True)
        assert dry["dry_run"] is True and dry["matched"] == 2 and dry["purged"] == 0 and dry["entity_deleted"] is True
        assert s._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 3

        # Live purge removes both memories and the entity row; logs SHA-256 hash only.
        res = purge_subject(s, entity="acmesubject", principal="subj-user", dry_run=False)
        assert res["dry_run"] is False and res["purged"] == 2 and res["entity_deleted"] is True
        expected_hash = hashlib.sha256(
            json.dumps({"entity": "acmesubject", "principal": "subj-user"}, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        assert res["subject_hash"] == expected_hash

        remaining = [r[0] for r in s._conn.execute("SELECT id FROM memories").fetchall()]
        assert remaining == [m_keep]
        assert s._conn.execute("SELECT 1 FROM entities WHERE id = 'acmesubject'").fetchone() is None

        ev = list_audit_events(s, action="subject_purged")[0]
        assert expected_hash in ev["detail"]
        assert "acmesubject" not in json.dumps(ev).lower()
        assert "subj-user" not in json.dumps(ev).lower()
        assert ev["target_ids"] == []
        assert verify_audit_chain(s)["ok"] is True
    finally:
        s.close()


def test_audit_jsonl_sink_handles_partial_os_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sink = tmp_path / "audit_partial.jsonl"
    monkeypatch.setenv("RECALLKEEPER_AUDIT_JSONL_PATH", str(sink))
    real_write = os.write
    chunks: list[int] = []

    def short_write(fd: int, data: bytes | memoryview) -> int:
        raw = bytes(data)
        take = min(7, len(raw))
        chunks.append(take)
        return real_write(fd, raw[:take])

    s = _make_store(tmp_path / "partial.db")
    try:
        with monkeypatch.context() as mp:
            mp.setattr(os, "write", short_write)
            ev = record_audit_event(
                s,
                action="remember",
                tool="remember",
                client_id="fleet",
                target_ids=["m1"],
                detail="partial write check",
            )
        assert len(chunks) > 1
        loaded = json.loads(sink.read_text(encoding="utf-8").strip())
        assert loaded["entry_hash"] == ev["entry_hash"]
    finally:
        s.close()
