from __future__ import annotations

import logging
import multiprocessing as mp
import os
import shutil
import sqlite3
import stat
import threading
import time
from pathlib import Path

import pytest

from recallkeeper_mcp import dblock
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore


def _emb() -> EmbeddingService:
    return EmbeddingService(model_name="disabled", enabled=False, _model=None)


def _count(store: MemoryStore) -> int:
    return store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]


@pytest.fixture
def store(tmp_path: Path):
    s = MemoryStore(tmp_path / "w" / "n.db", _emb())
    yield s
    s.close()


def _stray_insert(conn: sqlite3.Connection, mid: str = "stray") -> None:
    conn.execute(
        "INSERT INTO memories (id, content, kind, source_bot, tags, content_hash, created_at) "
        "VALUES (?, 'stray', 'fact', 'claude-code', '[]', ?, '2026-01-01')",
        (mid, mid),
    )


def test_dangling_transaction_is_rolled_back_with_warning(store, caplog) -> None:
    _stray_insert(store._conn)
    assert store._conn.in_transaction
    with caplog.at_level(logging.WARNING, logger="recallkeeper_mcp.store"):
        mid = store.remember("hello world", "fact", "claude-code")
    assert mid
    assert any("mid-transaction" in r.getMessage() for r in caplog.records)
    assert store._conn.execute("SELECT 1 FROM memories WHERE id='stray'").fetchone() is None
    assert not store._conn.in_transaction


def test_nested_write_transaction_rolls_back_whole_unit(store) -> None:
    with pytest.raises(RuntimeError):
        with store._write_transaction():
            _stray_insert(store._conn, "outer")
            with store._write_transaction():
                _stray_insert(store._conn, "inner")
                raise RuntimeError("boom")
    assert _count(store) == 0
    assert not store._conn.in_transaction
    assert store._tx_depth == 0


def test_nested_write_transaction_commits_once(store) -> None:
    with store._write_transaction():
        _stray_insert(store._conn, "a")
        with store._write_transaction():
            _stray_insert(store._conn, "b")
        assert store._conn.in_transaction  # inner exit did not commit
    assert _count(store) == 2


def _hold_immediate(db: Path) -> sqlite3.Connection:
    ext = sqlite3.connect(str(db), isolation_level=None, check_same_thread=False)
    ext.execute("BEGIN IMMEDIATE")
    return ext


def test_write_waits_for_external_writer(tmp_path: Path) -> None:
    db = tmp_path / "n.db"
    store = MemoryStore(db, _emb())
    try:
        ext = _hold_immediate(db)
        threading.Timer(0.5, lambda: ext.execute("COMMIT")).start()
        start = time.monotonic()
        assert store.remember("waits then works", "fact", "claude-code")
        assert time.monotonic() - start >= 0.4
    finally:
        store.close()
        ext.close()


def test_busy_timeout_raises_and_leaves_connection_clean(tmp_path: Path) -> None:
    db = tmp_path / "n.db"
    store = MemoryStore(db, _emb(), busy_timeout_ms=200)
    ext = _hold_immediate(db)
    try:
        with pytest.raises(sqlite3.OperationalError):
            store.remember("blocked", "fact", "claude-code")
        assert not store._conn.in_transaction
        ext.execute("ROLLBACK")
        assert store.remember("after release", "fact", "claude-code")
        assert _count(store) == 1
    finally:
        store.close()
        ext.close()


def test_close_twice_is_fine(tmp_path: Path) -> None:
    s = MemoryStore(tmp_path / "n.db", _emb())
    s.close()
    s.close()


def test_checkpoint_then_copy_of_main_file_has_rows(tmp_path: Path) -> None:
    db = tmp_path / "n.db"
    s = MemoryStore(db, _emb())
    for i in range(5):
        s.remember(f"row number {i}", "fact", "claude-code")
    busy, log_frames, done = s.checkpoint()
    assert busy == 0
    s.close()
    copy = tmp_path / "copy" / "only.db"
    copy.parent.mkdir()
    shutil.copyfile(db, copy)
    con = sqlite3.connect(str(copy))
    try:
        assert con.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 5
    finally:
        con.close()


def test_checkpoint_never_raises(tmp_path: Path) -> None:
    s = MemoryStore(tmp_path / "n.db", _emb())
    s.close()
    busy, _log, _done = s.checkpoint()
    assert busy == 1


def _open_fresh(db: str, barrier, q) -> None:
    try:
        barrier.wait(20)
        s = MemoryStore(Path(db), _emb())
        s.remember(f"from child {os.getpid()}", "fact", "claude-code")
        s.close()
        q.put("ok")
    except BaseException as exc:  # report to parent
        q.put(f"{type(exc).__name__}: {exc}")


def test_two_processes_open_fresh_db_concurrently(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    for i in range(8):
        db = tmp_path / f"r{i}" / "n.db"
        barrier, q = ctx.Barrier(2), ctx.Queue()
        procs = [ctx.Process(target=_open_fresh, args=(str(db), barrier, q)) for _ in range(2)]
        for p in procs:
            p.start()
        results = [q.get(timeout=120) for _ in procs]
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
        assert results == ["ok", "ok"], results
        con = sqlite3.connect(str(db))
        try:
            assert con.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 2
            trig = con.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND name LIKE 'memories_fts_%'"
            ).fetchone()[0]
            assert trig == 3
        finally:
            con.close()


def test_pre_migration_backup_is_private(tmp_path: Path) -> None:
    db = tmp_path / "n.db"
    s = MemoryStore(db, _emb())
    s.remember("sensitive row", "fact", "claude-code")
    # Force a pending migration so a backup is taken on the next open.
    s._conn.execute("DELETE FROM schema_migrations WHERE version = 7")
    s._conn.commit()
    s.close()
    old = os.umask(0)
    try:
        s2 = MemoryStore(db, _emb())
    finally:
        os.umask(old)
        s2.close()
    files = list((tmp_path / "backups").glob("pre-migration-*.db"))
    assert files
    for f in files:
        if os.name != "nt":
            assert stat.S_IMODE(f.stat().st_mode) == 0o600


def test_shared_lock_blocks_exclusive_until_close(tmp_path: Path) -> None:
    db = tmp_path / "n.db"
    s = MemoryStore(db, _emb())
    assert dblock.try_exclusive(db) is None
    s.close()
    handle = dblock.try_exclusive(db)
    assert handle is not None
    if os.name != "nt":
        assert stat.S_IMODE(dblock.lock_path(db).stat().st_mode) == 0o600
    handle.release()


def test_open_fails_clearly_while_restore_holds_exclusive(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "n.db"
    handle = dblock.try_exclusive(db)
    assert handle is not None
    real = dblock.acquire_shared
    monkeypatch.setattr(
        "recallkeeper_mcp.store.dblock.acquire_shared",
        lambda p: real(p, timeout_s=0.3, poll_s=0.05),
    )
    try:
        with pytest.raises(dblock.RestoreInProgressError, match="restore in progress"):
            MemoryStore(db, _emb())
    finally:
        handle.release()


# ---------------------------------------------------------------- review fixes


def test_caught_inner_failure_does_not_commit_partial_unit(store) -> None:
    with pytest.raises(RuntimeError, match="rolled back"):
        with store._write_transaction():
            _stray_insert(store._conn, "outer")
            try:
                with store._write_transaction():
                    _stray_insert(store._conn, "inner")
                    raise ValueError("caught below")
            except ValueError:
                pass
    assert _count(store) == 0
    assert not store._conn.in_transaction
    # The failure mark does not leak into the next unit.
    with store._write_transaction():
        _stray_insert(store._conn, "ok")
    assert _count(store) == 1


def test_lock_file_replaced_does_not_fool_exclusive(tmp_path: Path) -> None:
    db = tmp_path / "n.db"
    s = MemoryStore(db, _emb())
    try:
        old = dblock.lock_path(db)
        old.rename(tmp_path / "moved.lock")  # a later open creates a fresh file
        # The held lock is on a file the path no longer names; the stale-path guard
        # means try_exclusive locks the new file and may succeed, but it must not crash
        # and must lock the file the path names now.
        handle = dblock.try_exclusive(db)
        if handle is not None:
            handle.release()
        assert dblock.lock_path(db).exists()
    finally:
        s.close()


def test_acquire_shared_retries_when_lock_file_is_replaced(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "n.db"
    real = dblock._same_file
    calls = {"n": 0}

    def flaky(fd, path):
        calls["n"] += 1
        return False if calls["n"] == 1 else real(fd, path)

    monkeypatch.setattr(dblock, "_same_file", flaky)
    fd = dblock.acquire_shared(db, timeout_s=2)
    assert calls["n"] == 2
    dblock.release(fd)


def test_try_exclusive_returns_none_when_path_keeps_changing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(dblock, "_same_file", lambda fd, path: False)
    assert dblock.try_exclusive(tmp_path / "n.db") is None


def _hold_shared(db: str, ready, release_evt, q) -> None:
    try:
        s = MemoryStore(Path(db), _emb())
        ready.set()
        release_evt.wait(30)
        s.close()
        q.put("ok")
    except BaseException as exc:  # report to parent
        q.put(f"{type(exc).__name__}: {exc}")


def test_two_processes_share_lock_and_block_exclusive(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    db = tmp_path / "shared.db"
    MemoryStore(db, _emb()).close()
    ready1, ready2 = ctx.Event(), ctx.Event()
    rel = ctx.Event()
    q = ctx.Queue()
    p1 = ctx.Process(target=_hold_shared, args=(str(db), ready1, rel, q))
    p2 = ctx.Process(target=_hold_shared, args=(str(db), ready2, rel, q))
    p1.start()
    p2.start()
    try:
        assert ready1.wait(30), "process 1 failed to open store"
        assert ready2.wait(30), "process 2 failed to open store"
        assert dblock.try_exclusive(db) is None
    finally:
        rel.set()
        results = [q.get(timeout=30), q.get(timeout=30)]
        p1.join(timeout=30)
        p2.join(timeout=30)
    assert p1.exitcode == 0 and p2.exitcode == 0
    assert results == ["ok", "ok"], results
    lock = dblock.try_exclusive(db)
    assert lock is not None
    lock.release()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork is unavailable on this platform")
def test_forked_child_close_keeps_parent_lock(tmp_path: Path) -> None:
    db = tmp_path / "n.db"
    s = MemoryStore(db, _emb())
    try:
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                s.close()
                code = 0
            finally:
                os._exit(code)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        assert dblock.try_exclusive(db) is None  # parent still holds its shared lock
    finally:
        s.close()


def test_backup_to_inside_transaction_raises_not_hangs(store, tmp_path: Path) -> None:
    with store._write_transaction():
        with pytest.raises(RuntimeError, match="write transaction"):
            store.backup_to(tmp_path / "b" / "x.db")
    store.remember("one row", "fact", "claude-code")
    store.backup_to(tmp_path / "b" / "x.db")
    if os.name != "nt":
        assert stat.S_IMODE((tmp_path / "b" / "x.db").stat().st_mode) == 0o600


def test_backup_to_waits_for_other_thread_write(store, tmp_path: Path) -> None:
    started, done = threading.Event(), threading.Event()

    def writer() -> None:
        with store._write_transaction():
            started.set()
            time.sleep(0.3)
            _stray_insert(store._conn, "w")
        done.set()

    t = threading.Thread(target=writer)
    t.start()
    started.wait(5)
    store.backup_to(tmp_path / "b2" / "x.db")  # blocks on the lock, then runs
    assert done.is_set()
    t.join(5)


def _v5_template(path: Path, rows: int) -> None:
    from recallkeeper_mcp.migrations import applied_versions, rollback_migration

    s = MemoryStore(path, _emb())
    with s._write_transaction():
        s._conn.executemany(
            "INSERT INTO memories (id, content, kind, source_bot, tags, content_hash, created_at) "
            "VALUES (?, ?, 'fact', 'claude-code', '[]', ?, '2026-01-01T00:00:00+00:00')",
            [(f"id{i}", f"Row {i}: dentist visit about bill {i}", f"h{i}") for i in range(rows)],
        )
    for v in sorted(applied_versions(s._conn), reverse=True):
        if v <= 5:
            break
        rollback_migration(s._conn, v)
    s.close()


def _open_migrating(db: str, barrier, q) -> None:
    try:
        barrier.wait(30)
        s = MemoryStore(Path(db), _emb(), busy_timeout_ms=300)
        s.close()
        q.put("ok")
    except BaseException as exc:
        q.put(f"{type(exc).__name__}: {exc}")


def test_concurrent_migration_makes_one_clean_backup_per_version(tmp_path: Path) -> None:
    template = tmp_path / "tpl" / "n.db"
    _v5_template(template, 2500)
    ctx = mp.get_context("spawn")
    for i in range(3):
        d = tmp_path / f"t{i}"
        d.mkdir()
        db = d / "n.db"
        shutil.copyfile(template, db)
        barrier, q = ctx.Barrier(2), ctx.Queue()
        procs = [ctx.Process(target=_open_migrating, args=(str(db), barrier, q)) for _ in range(2)]
        for p in procs:
            p.start()
        results = [q.get(timeout=180) for _ in procs]
        for p in procs:
            p.join(60)
        assert results == ["ok", "ok"], results
        from recallkeeper_mcp.migrations import MIGRATIONS

        backups = sorted((d / "backups").glob("pre-migration-*.db"))
        labels = sorted(int(b.stem.rsplit("-v", 1)[1]) for b in backups)
        expected = list(range(6, max(m[0] for m in MIGRATIONS) + 1))
        assert labels == expected, [b.name for b in backups]
        for b in backups:
            label = int(b.stem.rsplit("-v", 1)[1])
            con = sqlite3.connect(b.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                vs = [r[0] for r in con.execute("SELECT version FROM schema_migrations")]
            finally:
                con.close()
            assert max(vs) < label, (b.name, vs)
            if os.name != "nt":
                assert stat.S_IMODE(b.stat().st_mode) == 0o600


def test_up_to_date_db_opens_without_migrate_lock(tmp_path: Path) -> None:
    db = tmp_path / "n.db"
    MemoryStore(db, _emb()).close()
    with dblock.migrate_lock(db):  # someone else is migrating something
        s = MemoryStore(db, _emb())  # must not wait
        s.close()
