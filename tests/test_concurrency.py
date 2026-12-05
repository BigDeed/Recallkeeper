"""Several OS processes write one WAL database at the same time."""

from __future__ import annotations

import multiprocessing as mp
import sqlite3
import time
from pathlib import Path

from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore

_REMEMBER_EACH = 75
_INGEST_BATCHES = 15
_INGEST_BATCH = 5
_AUDITS = 15
_BLOCKER_HOLDS = 10
_BLOCKER_SLEEP_S = 0.3
_WORKERS = 6
_JOIN_S = 120


# The blocker holds the write lock for _BLOCKER_HOLDS x _BLOCKER_SLEEP_S = 3 s in total, and
# three writers plus an auditor queue behind it. With the store's default 5 s busy timeout a
# single write can wait for the blocker twice and give up, which is what made this test fail
# intermittently on a loaded CI runner. The timeout is a constructor argument, so the test sets
# its own: the point of the test is that every write lands, not that the default timeout is
# generous enough for an artificial 3 s blocker.
_BUSY_TIMEOUT_MS = 30_000


def _emb() -> EmbeddingService:
    return EmbeddingService(model_name="disabled", enabled=False, _model=None)


def _finish(q, errors: list[str]) -> None:
    q.put(errors)
    q.close()
    q.join_thread()


def _remember_worker(db: str, worker: int, barrier, q) -> None:
    errors: list[str] = []
    store = None
    try:
        barrier.wait(60)
        store = MemoryStore(Path(db), _emb(), busy_timeout_ms=_BUSY_TIMEOUT_MS)
        for i in range(_REMEMBER_EACH):
            out = store.remember_detailed(
                f"concurrency remember w{worker} i{i}",
                "fact",
                "claude-code",
            )
            if out.get("duplicate"):
                errors.append(f"remember w{worker} i{i} hit an existing row")
    except BaseException as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        if store is not None:
            try:
                store.close()
            except BaseException as exc:
                errors.append(f"close {type(exc).__name__}: {exc}")
        _finish(q, errors)


def _ingest_worker(db: str, worker: int, barrier, q) -> None:
    errors: list[str] = []
    store = None
    try:
        barrier.wait(60)
        store = MemoryStore(Path(db), _emb(), busy_timeout_ms=_BUSY_TIMEOUT_MS)
        for batch_i in range(_INGEST_BATCHES):
            items = [
                {
                    "content": f"concurrency ingest w{worker} b{batch_i} i{j}",
                    "source_ref": f"concurrency:{worker}:{batch_i}:{j}",
                    "source_bot": "claude-code",
                }
                for j in range(_INGEST_BATCH)
            ]
            out = store.ingest(items)
            bad = [row for row in out["results"] if row.get("outcome") != "imported"]
            if out.get("imported") != _INGEST_BATCH or bad:
                errors.append(
                    f"ingest w{worker} batch {batch_i}: imported={out.get('imported')} bad={bad}"
                )
    except BaseException as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        if store is not None:
            try:
                store.close()
            except BaseException as exc:
                errors.append(f"close {type(exc).__name__}: {exc}")
        _finish(q, errors)


def _audit_worker(db: str, barrier, q) -> None:
    errors: list[str] = []
    store = None
    try:
        barrier.wait(60)
        store = MemoryStore(Path(db), _emb(), busy_timeout_ms=_BUSY_TIMEOUT_MS)
        for _ in range(_AUDITS):
            store.run_audit(trigger="manual")
    except BaseException as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        if store is not None:
            try:
                store.close()
            except BaseException as exc:
                errors.append(f"close {type(exc).__name__}: {exc}")
        _finish(q, errors)


def _blocker_worker(db: str, barrier, q) -> None:
    errors: list[str] = []
    conn = None
    try:
        barrier.wait(60)
        conn = sqlite3.connect(db, timeout=10, isolation_level=None)
        for _ in range(_BLOCKER_HOLDS):
            conn.execute("BEGIN IMMEDIATE")
            time.sleep(_BLOCKER_SLEEP_S)
            conn.execute("COMMIT")
    except BaseException as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except BaseException as exc:
                errors.append(f"close {type(exc).__name__}: {exc}")
        _finish(q, errors)


def test_concurrent_processes_keep_every_write(tmp_path: Path) -> None:
    db = tmp_path / "concurrency.db"
    parent = MemoryStore(db, _emb())
    parent.close()

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(_WORKERS)
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_remember_worker, args=(str(db), 0, barrier, q)),
        ctx.Process(target=_remember_worker, args=(str(db), 1, barrier, q)),
        ctx.Process(target=_ingest_worker, args=(str(db), 0, barrier, q)),
        ctx.Process(target=_ingest_worker, args=(str(db), 1, barrier, q)),
        ctx.Process(target=_audit_worker, args=(str(db), barrier, q)),
        ctx.Process(target=_blocker_worker, args=(str(db), barrier, q)),
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(_JOIN_S)
    alive = [proc.pid for proc in procs if proc.is_alive()]
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
    for proc in procs:
        if proc.is_alive():
            proc.join(5)
    assert not alive, f"workers still alive after {_JOIN_S}s: {alive}"
    assert [proc.exitcode for proc in procs] == [0] * _WORKERS

    errors: list[str] = []
    for _ in procs:
        errors.extend(q.get(timeout=10))
    assert errors == []

    con = sqlite3.connect(str(db))
    try:
        memories = con.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        ingested = con.execute("SELECT COUNT(*) FROM ingest_log").fetchone()[0]
        audits = con.execute("SELECT COUNT(*) FROM audit_runs").fetchone()[0]
        integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        con.close()
    assert memories == _REMEMBER_EACH * 2 + _INGEST_BATCHES * _INGEST_BATCH * 2
    assert ingested == _INGEST_BATCHES * _INGEST_BATCH * 2
    assert audits == _AUDITS
    assert integrity == "ok"
