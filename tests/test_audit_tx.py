"""run_audit writes inside one store transaction and leaves the connection clean on failure."""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pytest

from recallkeeper_mcp import audit
from recallkeeper_mcp.audit import run_audit
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore

TODAY = date(2026, 11, 20)


@pytest.fixture
def audit_store(tmp_path: Path) -> MemoryStore:
    mem = MemoryStore(tmp_path / "tx.db", EmbeddingService(model_name="x", enabled=False))
    mem.remember("Medicaid income proof due 2026-11-18 or coverage can end", "fact", "juno")
    yield mem
    mem.close()


def runs(store: MemoryStore) -> int:
    return store._conn.execute("SELECT COUNT(*) FROM audit_runs").fetchone()[0]


def test_failure_mid_run_leaves_no_run_and_clean_connection(
    audit_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a, **k):
        raise RuntimeError("fingerprint failed")

    monkeypatch.setattr(audit, "_fingerprint", boom)
    with pytest.raises(RuntimeError):
        run_audit(audit_store, today=TODAY)
    assert runs(audit_store) == 0
    assert audit_store._conn.in_transaction is False
    monkeypatch.undo()
    audit_store.remember("A later write still works", "fact", "juno")
    assert run_audit(audit_store, today=TODAY)["found"] >= 1


def test_locked_database_leaves_clean_state(audit_store: MemoryStore, tmp_path: Path) -> None:
    audit_store._conn.execute("PRAGMA busy_timeout=200")
    other = sqlite3.connect(tmp_path / "tx.db", isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(sqlite3.OperationalError):
            run_audit(audit_store, today=TODAY)
        assert audit_store._conn.in_transaction is False
    finally:
        other.execute("ROLLBACK")
        other.close()
    assert runs(audit_store) == 0
    result = run_audit(audit_store, today=TODAY)
    assert result["found"] >= 1 and runs(audit_store) == 1


def test_purge_between_find_and_write_leaves_no_flag(audit_store: MemoryStore, tmp_path: Path) -> None:
    other = MemoryStore(tmp_path / "tx.db", EmbeddingService(model_name="x", enabled=False))
    mid = other.remember(
        "Rule: never share the garage code with visitors", "rule", "claude-code",
        provenance="imported", enforce=False,
    )
    real = audit.find_unverified_rules

    def find_then_purge(store):
        out = real(store)
        assert any(mid in f["memory_ids"] for f in out)
        other.hard_purge(mid)
        return out

    audit.find_unverified_rules = find_then_purge
    try:
        result = run_audit(audit_store, today=TODAY)
    finally:
        audit.find_unverified_rules = real
        other.close()
    rows = audit_store._conn.execute("SELECT memory_ids FROM pending_review").fetchall()
    assert all(mid not in r["memory_ids"] for r in rows)
    assert result["by_type"].get("unverified_rule", 0) == 0
