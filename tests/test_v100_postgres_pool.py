"""Concurrency, eviction, rollback, and atomicity tests for PostgresConnectionPool."""

from __future__ import annotations

import json
import threading
import time
from datetime import date
from typing import Any

import pytest

from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.postgres_backend import PostgresMemoryStore
from recallkeeper_mcp.postgres_pool import PostgresConnectionPool


class _Info:
    def __init__(self, status: int = 0) -> None:
        self.transaction_status = status


class _FakePooledConn:
    def __init__(self, cid: int, *, in_tx: bool = False, fail_rollback: bool = False) -> None:
        self.cid = cid
        self.info = _Info(2 if in_tx else 0)
        self.fail_rollback = fail_rollback
        self.closed = False
        self.broken = False
        self.rollbacks = 0
        self.commits = 0

    def cursor(self) -> Any:
        return self

    def execute(self, _sql: str, _params: tuple[Any, ...] = ()) -> None:
        return None

    def fetchone(self) -> dict[str, Any]:
        return {"ok": 1}

    def fetchall(self) -> list[dict[str, Any]]:
        return [{"ok": 1}]

    def commit(self) -> None:
        self.commits += 1
        self.info.transaction_status = 0

    def rollback(self) -> None:
        self.rollbacks += 1
        if self.fail_rollback:
            raise ConnectionError("lost connection during rollback")
        self.info.transaction_status = 0

    def close(self) -> None:
        self.closed = True


def test_pool_validation_redaction_rollback_and_broken_eviction() -> None:
    secret = "poolpw-" + "secret-xyz"
    dsn = f"postgresql://svc:{secret}@db.example.com:5432/rk"
    for bad_size in (0, -2, True):
        with pytest.raises(ValueError, match="max_size"):
            PostgresConnectionPool(dsn, connect_fn=lambda _u: _FakePooledConn(1), max_size=bad_size)
    for bad_timeout in (0, -1.0, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="timeout_s"):
            PostgresConnectionPool(
                dsn, connect_fn=lambda _u: _FakePooledConn(1), timeout_s=bad_timeout
            )

    def _boom(_u: str) -> Any:
        raise ConnectionError(f"auth failed with {secret}")

    bad_pool = PostgresConnectionPool(dsn, connect_fn=_boom, max_size=2)
    assert secret not in repr(bad_pool)
    with pytest.raises(RuntimeError) as exc_info:
        bad_pool.acquire()
    assert secret not in str(exc_info.value)
    assert bad_pool.in_use_count == 0
    bad_pool.close()

    created: list[_FakePooledConn] = []
    lock = threading.Lock()

    def _make(_u: str) -> _FakePooledConn:
        with lock:
            c = _FakePooledConn(len(created) + 1)
            created.append(c)
            return c

    pool = PostgresConnectionPool(dsn, connect_fn=_make, max_size=2, timeout_s=0.2)
    try:
        # Uncommitted state rolled back cleanly on normal return.
        with pool.connection() as c1:
            c1.info.transaction_status = 2
        assert c1.rollbacks == 1 and pool.idle_count == 1 and not c1.closed

        # Normal app exception rolls back and returns connection to pool.
        with pytest.raises(ValueError, match="bad input"):
            with pool.connection() as c_app:
                raise ValueError("bad input")
        assert c_app is c1 and c1.rollbacks == 2 and not c1.closed

        # Connection error discards broken connection and next checkout creates a fresh one.
        with pytest.raises(ConnectionError):
            with pool.connection() as c_broken:
                raise ConnectionError("socket reset")
        assert c_broken.closed is True and pool.idle_count == 0
        with pool.connection() as c_fresh:
            assert c_fresh is not c_broken and c_fresh.cid == 2

        # Failed rollback on return also discards the connection.
        c_fresh.fail_rollback = True
        c_fresh.info.transaction_status = 2
        with pool.connection():
            pass
        assert c_fresh.closed is True and pool.idle_count == 0

        # Dead idle connection is evicted on acquire.
        c_dead = pool.acquire()
        c_dead.closed = True
        pool.release(c_dead)
        assert pool.idle_count == 0
        c_new = pool.acquire()
        assert c_new is not c_dead and not c_new.closed
        pool.release(c_new)
    finally:
        pool.close()
    assert all(c.closed for c in created)
    with pytest.raises(RuntimeError, match="closed"):
        pool.acquire()


def test_pool_bounded_timeout_and_close_while_in_use() -> None:
    created: list[_FakePooledConn] = []

    def _make(_u: str) -> _FakePooledConn:
        c = _FakePooledConn(len(created) + 1)
        created.append(c)
        return c

    pool = PostgresConnectionPool("postgresql://u@localhost/rk", connect_fn=_make, max_size=2, timeout_s=0.1)
    c1 = pool.acquire()
    c2 = pool.acquire()
    assert pool.in_use_count == 2
    for bad_wait in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="timeout"):
            pool.acquire(timeout=bad_wait)
    with pytest.raises(TimeoutError, match="Timed out"):
        pool.acquire(timeout=0.05)

    # Closing while in use wakes nothing broken; returned connections close immediately.
    pool.close()
    assert not c1.closed and not c2.closed
    pool.release(c1)
    pool.release(c2)
    assert c1.closed and c2.closed


def test_tx_lock_rolls_back_conn_without_transaction_status() -> None:
    created: list[Any] = []

    class _NoInfoConn:
        def __init__(self, *, fail_rb: bool = False) -> None:
            self.closed = False
            self.rollbacks = 0
            self.fail_rb = fail_rb

        def cursor(self) -> Any:
            return self

        def rollback(self) -> None:
            self.rollbacks += 1
            if self.fail_rb:
                raise RuntimeError("rb failed")

        def close(self) -> None:
            self.closed = True

    def _make(_u: str) -> _NoInfoConn:
        c = _NoInfoConn(fail_rb=(len(created) == 1))
        created.append(c)
        return c

    emb = EmbeddingService(model_name="disabled", enabled=False, provider="disabled")
    store = PostgresMemoryStore(
        "postgresql://u@localhost/rk", emb, connect_fn=_make, pool_max_size=2
    )
    try:
        with pytest.raises(ValueError, match="boom"):
            with store._lock:
                raise ValueError("boom")
        assert created[0].rollbacks == 1 and not created[0].closed

        # If rollback itself fails on exit, mark the connection broken and discard it.
        created[0].fail_rb = True
        with pytest.raises(ValueError, match="boom2"):
            with store._lock:
                raise ValueError("boom2")
        assert created[0].closed is True and store.pool.idle_count == 0
    finally:
        store.close()


def test_postgres_store_parallel_reads_and_atomic_answer_card_replace() -> None:
    barrier = threading.Barrier(2)
    created: list[Any] = []
    memories: dict[str, dict[str, Any]] = {}
    pending: dict[int, dict[str, Any]] = {}
    lock = threading.Lock()
    committed_snaps: list[tuple[int, int]] = []

    class _ParCursor:
        _rows: list[dict[str, Any]]

        def __init__(self, conn: _ParConn) -> None:
            self._conn = conn
            self._rows = []
            self.rowcount = 1

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
            norm = " ".join(sql.split())
            if norm == "SELECT 1 AS ok":
                # Proves two concurrent probe_ready() calls run on two distinct pooled connections.
                barrier.wait(timeout=2.0)
                self._rows = [{"ok": 1}]
                return
            if norm == "SELECT 2 AS ok":
                self._rows = [{"ok": 2}]
                return
            if norm.startswith("SELECT * FROM pending_review WHERE id = %s"):
                r = pending.get(int(params[0]))
                self._rows = [dict(r)] if r else []
                return
            if norm.startswith("SELECT * FROM memories WHERE id = %s"):
                r = memories.get(str(params[0]))
                self._rows = [dict(r)] if r else []
                return
            if norm.startswith("SELECT m.* FROM memories m WHERE m.content_hash"):
                self._rows = []
                return
            if norm.startswith("INSERT INTO memories"):
                cols = [c.strip() for c in norm.split("(", 1)[1].split(")", 1)[0].split(",")]
                row = dict(zip(cols, params))
                row.setdefault("superseded_by", None)
                row.setdefault("forgotten_at", None)
                row.setdefault("hidden_by", None)
                row.setdefault("legal_hold", 0)
                memories[row["id"]] = row
                self._conn.tx_ops += 1
                self._rows = []
                return
            if norm.startswith("UPDATE memories SET superseded_by"):
                new_id, old_id = str(params[0]), str(params[1])
                memories[old_id]["superseded_by"] = new_id
                self._conn.tx_ops += 1
                self._rows = []
                return
            if norm.startswith("UPDATE pending_review SET status = 'resolved'"):
                pending[int(params[3])]["status"] = "resolved"
                self._conn.tx_ops += 1
                self._rows = []
                return
            if norm.startswith("SELECT * FROM memories WHERE forgotten_at IS NULL"):
                self._rows = [dict(r) for r in memories.values() if r.get("forgotten_at") is None]
                return
            if norm.startswith("UPDATE memories SET forgotten_at = %s") and "WHERE id IN (" in norm:
                for mid in params[2:]:
                    memories[str(mid)]["forgotten_at"] = params[0]
                self._rows = []
                return
            if norm.startswith("SELECT pg_advisory_xact_lock("):
                self._rows = [{"pg_advisory_xact_lock": ""}]
                return
            if norm.startswith("SELECT entry_hash FROM access_audit_log"):
                self._rows = []
                return
            if norm.startswith("SELECT entity_id FROM memory_entities WHERE memory_id = %s"):
                self._rows = []
                return
            if norm.startswith("SELECT * FROM rejected_values WHERE content_hash = %s") or norm.startswith(
                "SELECT * FROM rejected_values WHERE value_key = %s"
            ):
                self._rows = []
                return
            if norm.startswith("INSERT INTO access_audit_log"):
                self._rows = [{"seq": 1}]
                return
            raise AssertionError(f"Unexpected SQL: {norm}")

        def fetchone(self) -> dict[str, Any] | None:
            return self._rows[0] if self._rows else None

        def fetchall(self) -> list[dict[str, Any]]:
            return list(self._rows)

    class _ParConn:
        def __init__(self, cid: int) -> None:
            self.cid = cid
            self.closed = False
            self.tx_ops = 0

        def cursor(self) -> _ParCursor:
            return _ParCursor(self)

        def commit(self) -> None:
            committed_snaps.append((self.cid, self.tx_ops))
            self.tx_ops = 0

        def rollback(self) -> None:
            self.tx_ops = 0

        def close(self) -> None:
            self.closed = True

    def _make(_u: str) -> _ParConn:
        with lock:
            c = _ParConn(len(created) + 1)
            created.append(c)
            return c

    emb = EmbeddingService(model_name="disabled", enabled=False, provider="disabled")
    store = PostgresMemoryStore(
        "postgresql://u@localhost/rk", emb, connect_fn=_make, pool_max_size=4
    )
    try:
        # Two concurrent reads must acquire two distinct pooled connections without blocking.
        results: list[bool] = []
        t1 = threading.Thread(target=lambda: results.append(store.probe_ready()))
        t2 = threading.Thread(target=lambda: results.append(store.probe_ready()))
        t1.start()
        t2.start()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        assert results == [True, True]
        assert len(created) >= 2

        # answer_card(choice="replace") must commit INSERT + UPDATEs atomically in ONE commit.
        m1 = store.remember_detailed("Old rule A", "rule", "robin", provenance="owner_words")["id"]
        m2 = store.remember_detailed("Old rule B", "rule", "robin", provenance="owner_words")["id"]
        pending[1] = {
            "id": 1,
            "fingerprint": "fp-1",
            "flag_type": "conflict",
            "severity": "warning",
            "memory_ids": json.dumps([m1, m2]),
            "summary": "conflict",
            "status": "pending",
        }
        committed_snaps.clear()
        res = store.answer_card(
            "pg-1", "replace", "robin", new_text="Merged rule C", provenance="owner_words"
        )
        assert res["memories_replaced"] == 2
        assert len(committed_snaps) == 1
        assert committed_snaps[0][1] == 4  # 1 insert + 2 supersede updates + 1 flag resolve

        # apply_retention_policy() uses <= cutoff to match SQLite compliance.py.
        cutoff_note = store.remember_detailed(
            "Boundary day note", "note", "claude-code", created_at="2025-12-02T10:00:00+00:00"
        )["id"]
        ret = store.apply_retention_policy(note_days=30, today=date(2026, 1, 1))
        assert ret["notes_retired"] == 1
        assert memories[cutoff_note]["forgotten_at"] is not None

        # Standalone _fetchone() / _fetchall() work cleanly without holding _lock.
        assert store._fetchone("SELECT 2 AS ok") == {"ok": 2}
        assert store._fetchall("SELECT 2 AS ok") == [{"ok": 2}]
        time.sleep(0)
    finally:
        store.close()
    assert all(c.closed for c in created)
