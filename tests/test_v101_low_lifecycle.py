"""Regression tests for v1.0.1 Wave 3 low lifecycle fixes (L13, L14, L15, L16)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from recallkeeper_mcp.autoclose import _plain_normal_live
from recallkeeper_mcp.compliance import set_legal_hold
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.owner_updates import _owner_kind
from recallkeeper_mcp.receipts import undo, write_receipt
from recallkeeper_mcp.scheduler import Scheduler
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.webhooks import format_webhook_payload, validate_webhook_url


def _make_store(path: Path) -> MemoryStore:
    return MemoryStore(path, EmbeddingService(model_name="unused", enabled=False), allow_create=True)


def test_webhook_rejects_noncanonical_ipv4_literals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECALLKEEPER_WEBHOOK_ALLOW_PRIVATE", raising=False)
    for bad in (
        "https://2130706433/hook",
        "https://0x7f000001/hook",
        "https://0177.0.0.1/hook",
        "https://127.1/hook",
        "https://167772161/hook",
        "https://0xa9fea9fe/hook",
        "https://127.1./hook",
    ):
        with pytest.raises(ValueError, match="blocked IP"):
            validate_webhook_url(bad)

    with pytest.raises(ValueError, match="blocked IP"):
        format_webhook_payload(1, console_url="https://127.1/console/cards")

    # Public non-loopback hostnames and public dotted-quad stay valid.
    assert validate_webhook_url("https://hooks.slack.com/services/T/B/X").startswith("https://")
    assert validate_webhook_url("https://93.184.216.34/hook") == "https://93.184.216.34/hook"


def test_undo_entity_refuses_when_linked_memory_or_summary_is_under_legal_hold(
    tmp_path: Path,
) -> None:
    s = _make_store(tmp_path / "l14.db")
    try:
        ent_id = s.add_entity("AutoHold", "thing")["id"]
        with s._write_transaction():
            s._conn.execute("UPDATE entities SET source = 'auto' WHERE id = ?", (ent_id,))
            m1 = s.remember("Fact 1", "fact", "abacus")
            sid = s.remember(
                "Summary of AutoHold",
                "note",
                "system",
                tags=["summary"],
                entities=["AutoHold"],
                entity_link_source="system",
            )
            s._conn.execute("UPDATE memories SET hidden_by = ? WHERE id = ?", (sid, m1))
            rid = write_receipt(
                s,
                "entity_added",
                "learned",
                memory_ids=[m1],
                ref={"entity_id": ent_id, "name_key": "autohold", "aliases": []},
            )
        set_legal_hold(s, sid, hold=True, reason="litigation")

        with pytest.raises(ValueError, match="legal hold"):
            with s._write_transaction():
                undo(s, rid, by="fleet", client_id="fleet")

        assert s._conn.execute("SELECT 1 FROM entities WHERE id = ?", (ent_id,)).fetchone() is not None
        assert s._conn.execute("SELECT hidden_by FROM memories WHERE id = ?", (m1,)).fetchone()[0] == sid
        assert (
            s._conn.execute(
                "SELECT COUNT(*) FROM memory_entities WHERE memory_id = ? AND entity_id = ?",
                (sid, ent_id),
            ).fetchone()[0]
            == 1
        )
    finally:
        s.close()


def test_autoclose_and_owner_updates_handle_note_with_governed_kind() -> None:
    row = {
        "sensitivity": "normal",
        "forgotten_at": None,
        "superseded_by": None,
        "hidden_by": None,
        "note": 1,
        "kind": "rule",
        "requested_kind": None,
        "effective_kind": "note",
    }
    assert _plain_normal_live(row) is False
    assert _owner_kind(row) == "rule"

    plain_note = {**row, "kind": "fact"}
    assert _plain_normal_live(plain_note) is True
    assert _owner_kind(plain_note) is None


def test_scheduler_start_is_thread_safe(tmp_path: Path) -> None:
    s = _make_store(tmp_path / "l16.db")
    try:
        sched = Scheduler(store=s, data_dir=tmp_path, tick_seconds=0.05)
        threads_seen: set[int] = set()
        lock = threading.Lock()
        barrier = threading.Barrier(6)

        def _orig_loop() -> None:
            with lock:
                threads_seen.add(threading.get_ident())
            sched._stop.wait(0.2)

        sched._loop = _orig_loop

        def _starter() -> None:
            barrier.wait()
            sched.start()

        workers = [threading.Thread(target=_starter) for _ in range(6)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=5)
        time.sleep(0.05)
        sched.stop(timeout=2)
        assert len(threads_seen) == 1
        assert sched._thread is None
    finally:
        s.close()
