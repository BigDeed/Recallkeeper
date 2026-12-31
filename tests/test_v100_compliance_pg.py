"""Tests for Wave 2 compliance PG delegation, summary_state scrubbing, store health hooks, and scheduler."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from recallkeeper_mcp.compliance import (
    apply_retention_policy,
    list_audit_events,
    purge_subject,
    record_audit_event,
    set_legal_hold,
    verify_audit_chain,
)
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.scheduler import Scheduler
from recallkeeper_mcp.store import MemoryStore


class _FakePgBackend:
    """Minimal non-SQLite backend (`db_path = None`) recording delegated calls."""

    db_path: Path | None = None

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.sink_calls: list[dict[str, Any]] = []

    def record_audit_event(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("record_audit_event", (), kwargs))
        ev = {
            "seq": 1,
            "action": kwargs["action"],
            "tool": kwargs["tool"],
            "client_id": kwargs["client_id"],
            "entry_hash": "a" * 64,
        }
        if kwargs.get("emit_sink", True):
            self.sink_calls.append(ev)
        return ev

    def verify_audit_chain(self) -> dict[str, Any]:
        self.calls.append(("verify_audit_chain", (), {}))
        return {"ok": True, "entries": 1, "head_hash": "a" * 64, "broken_at_seq": None, "reason": None}

    def list_audit_events(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(("list_audit_events", (), kwargs))
        return [{"seq": 1, "action": "read"}]

    def set_legal_hold(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("set_legal_hold", args, kwargs))
        return {"id": args[0], "legal_hold": bool(args[1]), "reason": kwargs.get("reason", "")}

    def apply_retention_policy(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("apply_retention_policy", (), kwargs))
        return {"dry_run": bool(kwargs.get("dry_run")), "notes_retired": 0, "events_retired": 0, "total": 0}

    def purge_subject(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("purge_subject", (), kwargs))
        return {"dry_run": bool(kwargs.get("dry_run")), "matched": 0, "purged": 0, "entity_deleted": False, "subject_hash": "0" * 64}

    def run_audit(self, *, trigger: str = "timer") -> dict[str, Any]:
        self.calls.append(("run_audit", (), {"trigger": trigger}))
        return {"flags_added": 0}

    def review_cards(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("review_cards", (), kwargs))
        return {"cards": [], "pending_cards": 1, "last_run": None}

    def count_expired_due(self, now: str | None = None) -> int:
        self.calls.append(("count_expired_due", (now,), {}))
        return 2

    def expire_due(self, now: str | None = None) -> int:
        self.calls.append(("expire_due", (now,), {}))
        return 3

    def _hold_write_lock(self) -> Any:
        raise AssertionError("SQLite _hold_write_lock must not be called for non-SQLite backend")


def test_compliance_delegates_to_non_sqlite_backend_without_double_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sink = tmp_path / "pg_audit.jsonl"
    monkeypatch.setenv("RECALLKEEPER_AUDIT_JSONL_PATH", str(sink))
    pg = _FakePgBackend()

    ev = record_audit_event(
        pg,
        action="remember",
        tool="remember",
        client_id="fleet",
        target_ids=["m1"],
        detail="created",
        emit_sink=True,
    )
    assert ev["seq"] == 1
    assert len(pg.sink_calls) == 1
    # compliance.record_audit_event must not double-emit to the JSONL sink.
    assert not sink.exists()

    assert verify_audit_chain(pg)["ok"] is True
    assert list_audit_events(pg, limit=25, action="read", client_id="fleet") == [{"seq": 1, "action": "read"}]
    lh = set_legal_hold(pg, "m1", hold=True, reason="hold", client_id="fleet", actor_bot="system")
    assert lh == {"id": "m1", "legal_hold": True, "reason": "hold"}
    ref_day = date(2026, 6, 1)
    ret = apply_retention_policy(
        pg, note_max_days=30, event_max_days=60, dry_run=True, today=ref_day
    )
    assert ret["dry_run"] is True
    purged = purge_subject(pg, entity="acme", principal="u1", dry_run=False, client_id="fleet")
    assert purged["dry_run"] is False

    names = [name for name, _, _ in pg.calls]
    assert names == [
        "record_audit_event",
        "verify_audit_chain",
        "list_audit_events",
        "set_legal_hold",
        "apply_retention_policy",
        "purge_subject",
    ]
    ret_kwargs = pg.calls[4][2]
    assert ret_kwargs == {"note_days": 30, "event_days": 60, "dry_run": True, "today": ref_day}


def test_store_maintenance_health_and_metrics_hooks(tmp_path: Path) -> None:
    db = tmp_path / "hooks.db"
    s = MemoryStore(db, EmbeddingService(model_name="unused", enabled=False), allow_create=True)
    try:
        assert s.database_present() is True
        assert s.probe_ready() is True
        m1 = s.remember("Active note", "fact", "abacus")
        m2 = s.remember("Forgotten note", "fact", "abacus")
        s.forget(m2, "done", "abacus")
        total, missing = s.metrics_gauges()
        assert total == 1
        assert missing == 1
        assert m1 != m2
    finally:
        s.close()


def test_purge_subject_scrubs_project_series_and_entity_summary_state(tmp_path: Path) -> None:
    s = MemoryStore(tmp_path / "ss.db", EmbeddingService(model_name="unused", enabled=False), allow_create=True)
    try:
        ent_id = s.add_entity("Beta_Team", "org")["id"]
        other_id = s.add_entity("BetaXTeam", "org")["id"]
        m = s.remember("Fact about Beta_Team", "fact", "abacus", entities=["Beta_Team"])
        with s._write_transaction():
            for scope in (
                f"series:{ent_id}",
                f"series:{ent_id}:group1",
                f"project:alpha:series:{ent_id}",
                f"project:alpha:series:{ent_id}:group1",
                f"entity:{ent_id}",
                "entity:beta_team",
                f"project:alpha:series:{other_id}:group1",
            ):
                s._conn.execute(
                    "INSERT INTO summary_state (scope, signature, built_at, summary_id, disabled) "
                    "VALUES (?, 'sig', '2026-01-01T00:00:00+00:00', NULL, 0)",
                    (scope,),
                )
        res = purge_subject(s, entity="Beta_Team", dry_run=False)
        assert res["entity_deleted"] is True and res["purged"] == 1
        remaining = [r[0] for r in s._conn.execute("SELECT scope FROM summary_state").fetchall()]
        # LIKE escaping ensures Beta_Team does not delete BetaXTeam.
        assert remaining == [f"project:alpha:series:{other_id}:group1"]
        assert json.dumps(m)
    finally:
        s.close()


def test_scheduler_non_sqlite_skips_backup_and_write_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pg = _FakePgBackend()
    sched = Scheduler(store=pg, data_dir=tmp_path)
    assert sched._run_backup() is None
    assert not (tmp_path / "backups").exists()

    with patch("recallkeeper_mcp.upkeep.run_upkeep", return_value={"expired": {"forgotten": 0}}) as mock_upkeep:
        out = sched._run_upkeep()
    assert out == {"expired": {"forgotten": 0}}
    mock_upkeep.assert_called_once()

    monkeypatch.setenv("RECALLKEEPER_WEBHOOK_URL", "https://hooks.slack.com/services/T/B/X")
    monkeypatch.delenv("RECALLKEEPER_CONSOLE", raising=False)
    sent: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _fake_send(*a: Any, **kw: Any) -> bool:
        sent.append((a, kw))
        return True

    with patch("recallkeeper_mcp.webhooks.send_review_card_webhook", side_effect=_fake_send):
        audit_out = sched._run_audit()
    assert audit_out == {"flags_added": 0}
    assert sent == [(("https://hooks.slack.com/services/T/B/X", 1), {"console_url": None})]
    assert [name for name, _, _ in pg.calls] == ["run_audit", "review_cards"]


def test_upkeep_non_sqlite_skips_sqlite_jobs_without_errors(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    from recallkeeper_mcp.upkeep import run_upkeep

    pg = _FakePgBackend()
    monkeypatch.setenv("RECALLKEEPER_RETENTION_NOTE_DAYS", "30")
    monkeypatch.delenv("RECALLKEEPER_RETENTION_EVENT_DAYS", raising=False)
    caplog.set_level(logging.ERROR)

    ref_day = date(2026, 6, 1)
    dry = run_upkeep(pg, today=ref_day, now="2026-06-01T00:00:00+00:00", dry_run=True)
    assert dry == {
        "expired": {"dry_run": True, "would_forget": 2},
        "summaries": {"skipped": "postgres"},
        "owner_updates": {"skipped": "postgres"},
        "auto_close": {"skipped": "postgres"},
        "entities": {"skipped": "postgres"},
        "retention": {"dry_run": True, "notes_retired": 0, "events_retired": 0, "total": 0},
    }

    live = run_upkeep(pg, today=ref_day, now="2026-06-01T00:00:00+00:00", dry_run=False)
    assert live == {
        "expired": {"forgotten": 3},
        "summaries": {"skipped": "postgres"},
        "owner_updates": {"skipped": "postgres"},
        "auto_close": {"skipped": "postgres"},
        "entities": {"skipped": "postgres"},
        "retention": {"dry_run": False, "notes_retired": 0, "events_retired": 0, "total": 0},
    }

    assert caplog.records == []
    assert [name for name, _, _ in pg.calls] == [
        "count_expired_due",
        "apply_retention_policy",
        "expire_due",
        "apply_retention_policy",
    ]
    assert pg.calls[1][2] == {"note_days": 30, "event_days": None, "dry_run": True, "today": ref_day}
    assert pg.calls[3][2] == {"note_days": 30, "event_days": None, "dry_run": False, "today": ref_day}
