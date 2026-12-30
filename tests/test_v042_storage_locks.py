"""Regression tests for v0.4.2 storage-locks fixes."""

from __future__ import annotations

import ctypes
import io
import os
import shutil
import sqlite3
import threading
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from recallkeeper_mcp import dblock, migrations, owner_updates, restore
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService, pack_vector
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.vector_index import VectorIndex, normalized


def test_snapshot_cow_after_remove_last_and_add() -> None:
    """Removing the last row and inserting a new row must not mutate an active snapshot."""
    idx = VectorIndex()
    idx._loaded = True
    idx._dim = 3
    idx._mat = np.zeros((4, 3), dtype=np.float32)
    idx.add("A", np.array([1.0, 0.0, 0.0], dtype=np.float32), rowid=1)
    idx.add("B", np.array([0.0, 1.0, 0.0], dtype=np.float32), rowid=2)

    snap = idx.snapshot()
    query = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    assert snap.ids_tuple == ("A", "B")
    assert snap.mat.flags.writeable is False
    assert snap.cosines(query, ["A", "B"]) == {"A": 0.0, "B": 0.0}

    idx.remove("B")
    idx.add("C", np.array([0.0, 0.0, 1.0], dtype=np.float32), rowid=3)

    assert snap.ids_tuple == ("A", "B")
    assert snap.cosines(query, ["A", "B"]) == {"A": 0.0, "B": 0.0}
    assert idx.cosines(query, ["A", "C"]) == {"A": 0.0, "C": 1.0}


def test_snapshot_cow_across_multiple_snapshots_and_appends() -> None:
    """Appending stays zero-copy while remove-last + add protects every earlier snapshot."""
    idx = VectorIndex()
    idx._loaded = True
    idx._dim = 3
    idx._mat = np.zeros((8, 3), dtype=np.float32)
    idx.add("A", np.array([1.0, 0.0, 0.0], dtype=np.float32), rowid=1)
    idx.add("B", np.array([0.0, 1.0, 0.0], dtype=np.float32), rowid=2)

    snap1 = idx.snapshot()
    base_ptr = snap1.mat.ctypes.data

    # Pure append does not copy _mat.
    idx.add("C", np.array([0.0, 0.0, 1.0], dtype=np.float32), rowid=3)
    assert idx._mat.ctypes.data == base_ptr

    snap2 = idx.snapshot()
    # Remove C, take an intermediate snapshot of [A, B], then add D into C's vacated slot.
    idx.remove("C")
    _snap3 = idx.snapshot()
    idx.add("D", np.array([1.0, 0.0, 0.0], dtype=np.float32), rowid=4)

    q_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    assert snap1.cosines(q_z, ["A", "B"]) == {"A": 0.0, "B": 0.0}
    assert snap2.cosines(q_z, ["A", "B", "C"]) == {"A": 0.0, "B": 0.0, "C": 1.0}
    assert idx.cosines(np.array([1.0, 0.0, 0.0], dtype=np.float32), ["D"]) == {"D": 1.0}

    # Removing both remaining rows and re-adding must not corrupt snap1 or snap2 either.
    snap4 = idx.snapshot()
    idx.remove("D")
    idx.remove("B")
    idx.remove("A")
    idx.add("X", np.array([0.0, 0.0, 1.0], dtype=np.float32), rowid=5)
    idx.add("Y", np.array([0.0, 0.0, 1.0], dtype=np.float32), rowid=6)
    assert snap4.cosines(q_z, ["A", "B", "D"]) == {"A": 0.0, "B": 0.0, "D": 0.0}
    assert idx.cosines(q_z, ["X", "Y"]) == {"X": 1.0, "Y": 1.0}


def test_snapshot_cow_via_two_conn_refresh_sync(tmp_path: Path) -> None:
    """A _sync() cycle that deletes the last row and inserts a new row preserves old snapshots."""
    db = tmp_path / "cow_sync.db"
    wconn = sqlite3.connect(str(db))
    wconn.execute("PRAGMA journal_mode=WAL")
    wconn.execute("CREATE TABLE memory_embeddings (memory_id TEXT PRIMARY KEY, vector BLOB NOT NULL)")
    v_a = pack_vector(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    v_b = pack_vector(np.array([0.0, 1.0, 0.0], dtype=np.float32))
    v_c = pack_vector(np.array([0.0, 0.0, 1.0], dtype=np.float32))
    wconn.executemany("INSERT INTO memory_embeddings VALUES (?, ?)", [("A", v_a), ("B", v_b)])
    wconn.commit()

    rconn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        idx = VectorIndex()
        assert idx.refresh(rconn) is True
        snap = idx.snapshot()
        query = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        assert snap.cosines(query, ["A", "B"]) == pytest.approx({"A": 0.0, "B": 0.0})

        wconn.execute("DELETE FROM memory_embeddings WHERE memory_id = 'B'")
        wconn.execute("INSERT INTO memory_embeddings VALUES ('C', ?)", (v_c,))
        wconn.commit()

        assert idx.refresh(rconn) is True
        assert snap.ids_tuple == ("A", "B")
        assert snap.cosines(query, ["A", "B"]) == pytest.approx({"A": 0.0, "B": 0.0})
        assert idx.snapshot().cosines(query, ["A", "C"]) == pytest.approx({"A": 0.0, "C": 1.0})
    finally:
        rconn.close()
        wconn.close()


def test_store_init_migrate_true_refuses_newer_schema_without_mutation(tmp_path: Path) -> None:
    """SL-2: opening a future-schema DB with migrate=True must not switch to WAL or create objects."""
    future_ver = max(m[0] for m in migrations.MIGRATIONS) + 1
    db = tmp_path / f"v{future_ver}.db"
    conn = sqlite3.connect(str(db))
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute(
        "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)"
    )
    for v in range(1, future_ver + 1):
        conn.execute(
            "INSERT INTO schema_migrations VALUES (?, ?, '2026-01-01T00:00:00+00:00')",
            (v, f"m{v}"),
        )
    conn.execute("CREATE TABLE future_memories (id TEXT PRIMARY KEY)")
    conn.commit()
    before_objs = conn.execute("SELECT type, name FROM sqlite_master ORDER BY type, name").fetchall()
    before_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    conn.close()

    emb = EmbeddingService(model_name="fake", enabled=False)
    with pytest.raises(migrations.SchemaVersionError):
        MemoryStore(db, emb, migrate=True)

    check = sqlite3.connect(str(db))
    after_objs = check.execute("SELECT type, name FROM sqlite_master ORDER BY type, name").fetchall()
    after_mode = check.execute("PRAGMA journal_mode").fetchone()[0]
    check.close()
    assert after_mode == before_mode == "delete"
    assert after_objs == before_objs
    assert not Path(str(db) + ".lock").exists()
    assert not Path(str(db) + "-wal").exists()
    assert not Path(str(db) + "-shm").exists()


def test_store_vector_rejects_non_finite_and_normalized_uses_float64(tmp_path: Path) -> None:
    """SL-4: NaN/Inf embeddings are rejected; large finite float32 norms do not overflow."""
    normed = normalized(np.array([1e20, 1e20], dtype=np.float32))
    assert normed is not None
    assert normed == pytest.approx(np.array([2**-0.5, 2**-0.5], dtype=np.float32), abs=1e-6)
    zero = normalized(np.array([0.0, 0.0], dtype=np.float32))
    assert zero is not None and np.all(zero == 0.0)

    emb = EmbeddingService(model_name="fake", enabled=False)
    st = MemoryStore(tmp_path / "vec.db", emb)
    try:
        for bad in (
            np.array([float("nan"), 1.0, 0.0], dtype=np.float32),
            np.array([float("inf"), 0.0, 0.0], dtype=np.float32),
            np.array([float("-inf"), 0.0, 0.0], dtype=np.float32),
        ):
            with pytest.raises(ValueError, match="finite"):
                st.remember("bad vector row", "fact", "claude-code", vector=bad)
        assert st._primary_conn.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0] == 0
        assert st._primary_conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    finally:
        st.close()


def test_win32_dblock_error_handling() -> None:
    """SL-5: _win_lock returns False only on ERROR_LOCK_VIOLATION and formats Win32 errors."""

    def _fn(ret: int):
        def f(*_args: object) -> int:
            return ret

        f.argtypes = None  # type: ignore[attr-defined]
        f.restype = None  # type: ignore[attr-defined]
        return f

    class FakeWinDLL:
        def __init__(self, _name: str, use_last_error: bool = False) -> None:
            self.CreateFileW = _fn(ctypes.c_void_p(-1).value or 0)
            self.CloseHandle = _fn(1)
            self.LockFileEx = _fn(0)
            self.UnlockFileEx = _fn(1)

    fake_msvcrt = types.SimpleNamespace(open_osfhandle=lambda _h, _f: 99, get_osfhandle=lambda _fd: 1234)
    messages = {5: "Access is denied.", 32: "The process cannot access the file."}

    def fake_win_error(code: int) -> OSError:
        exc = OSError(None, messages[code])
        exc.errno = 13 if code == 5 else None
        return exc

    with (
        patch.object(dblock, "IS_WINDOWS", True),
        patch.object(ctypes, "WinDLL", FakeWinDLL, create=True),
        patch.object(ctypes, "WinError", fake_win_error, create=True),
        patch.object(ctypes, "FormatError", lambda c: messages[c], create=True),
        patch.object(dblock, "_msvcrt", lambda: fake_msvcrt),
    ):
        with patch.object(ctypes, "get_last_error", lambda: 33, create=True):
            assert dblock._win_lock(99, exclusive=True) is False
        with patch.object(ctypes, "get_last_error", lambda: 5, create=True):
            with pytest.raises(OSError, match="Access is denied."):
                dblock._win_lock(99, exclusive=True)
            with pytest.raises(OSError, match="Access is denied.") as exc_info:
                dblock._win_open(Path("fake.lock"))
            assert exc_info.value.filename == "fake.lock"
        with patch.object(ctypes, "get_last_error", lambda: 32, create=True):
            with pytest.raises(OSError, match="cannot access the file") as exc_info:
                dblock._win_open(Path("fake.lock"))
            assert not isinstance(exc_info.value, BrokenPipeError)


def test_restore_refuses_symlink_to_unclean_backup(tmp_path: Path) -> None:
    """SL-6: _file_problem must inspect -wal/-journal beside the resolved symlink target."""
    data_dir = tmp_path / "restore_data"
    data_dir.mkdir()
    bdir = tmp_path / "baks"
    bdir.mkdir()
    target = bdir / "copy.db"
    c = sqlite3.connect(str(target))
    try:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT, forgotten_at TEXT, superseded_by TEXT)")
        c.execute("INSERT INTO memories VALUES ('1', 'in-main', NULL, NULL)")
        c.commit()
        c.execute("PRAGMA wal_checkpoint(FULL)")
        c.execute("PRAGMA wal_autocheckpoint=0")
        c.execute("INSERT INTO memories VALUES ('2', 'in-wal', NULL, NULL)")
        c.commit()
        link = bdir / "clean-link.db"
        try:
            os.symlink(target, link)
        except OSError:
            pytest.skip("symlinks unavailable on this system")
        settings = Settings(
            data_dir=data_dir,
            token_file=data_dir / "token",
            host="127.0.0.1",
            port=49996,
            max_content_bytes=65536,
            rate_limit_per_minute=120,
        )
        out, err = io.StringIO(), io.StringIO()
        assert restore.run_restore(settings, link, yes=False, out=out, err=err) == restore.EXIT_REFUSED
        assert "copy.db-wal" in err.getvalue()
    finally:
        c.close()


def test_restore_does_not_use_immutable_with_hot_journal(tmp_path: Path) -> None:
    """SL-7: hot -journal must trigger recovery in _current_summary and _pre_restore_copy."""
    db = tmp_path / "live.db"
    c = sqlite3.connect(str(db))
    c.execute("PRAGMA journal_mode=DELETE")
    c.execute("CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT, forgotten_at TEXT, superseded_by TEXT)")
    for i in range(50):
        c.execute("INSERT INTO memories VALUES (?, ?, NULL, NULL)", (str(i), "x" * 200))
    c.commit()
    c.close()

    c2 = sqlite3.connect(str(db), isolation_level=None)
    c2.execute("PRAGMA cache_size=2")
    c2.execute("BEGIN IMMEDIATE")
    for i in range(50, 250):
        c2.execute("INSERT INTO memories VALUES (?, ?, NULL, NULL)", (str(i), "y" * 200))
    snap = tmp_path / "snap.db"
    shutil.copy2(db, snap)
    journal = Path(str(db) + "-journal")
    assert journal.exists()
    shutil.copy2(journal, Path(str(snap) + "-journal"))
    c2.execute("ROLLBACK")
    c2.close()

    # With immutable=False on ?mode=ro, SQLite refuses to read past a hot -journal instead
    # of silently reporting dirty uncommitted rows or backing up unrecovered pages.
    summary = restore._current_summary(snap)
    assert isinstance(summary, str) and "unreadable" in summary
    assert Path(str(snap) + "-journal").exists()

    dest = tmp_path / "pre.db"
    with pytest.raises(sqlite3.OperationalError):
        restore._pre_restore_copy(snap, dest)
    assert not dest.exists()


def test_after_owner_write_uses_read_scope(tmp_path: Path) -> None:
    """SL-8: _after_owner_write must read replaced rows via _read_scope(), never unlocked primary."""
    emb = EmbeddingService(model_name="fake", enabled=False)
    st = MemoryStore(tmp_path / "owner.db", emb)
    try:
        m1 = st.remember(
            "Owner rule one",
            "rule",
            "claude-code",
            provenance="owner_words",
            source_ref="chat:1",
            created_at="2026-01-01T10:00:00+00:00",
        )
        seen: dict[str, object] = {}
        orig_can_view = st._can_view

        def spy(row, viewer, client_id):
            seen["has_read_conn"] = getattr(st._read_tls, "conn", None) is not None
            seen["using_primary"] = st._conn is st._primary_conn
            ev = threading.Event()
            t = threading.Thread(target=lambda: (st.note_use([m1]), st.flush_use_counts(), ev.set()))
            t.start()
            seen["flush_ok"] = ev.wait(timeout=2)
            t.join(timeout=2)
            return orig_can_view(row, viewer, client_id)

        st._can_view = spy
        with patch.object(owner_updates, "apply_for_new_row", return_value=[m1]):
            res = st.remember_detailed(
                "Owner rule two",
                "rule",
                "claude-code",
                provenance="owner_words",
                source_ref="chat:2",
                created_at="2026-01-02T10:00:00+00:00",
            )
        assert seen["has_read_conn"] is True
        assert seen["using_primary"] is False
        assert seen["flush_ok"] is True
        assert any(m1 in w for w in res["warnings"])
    finally:
        st.close()


def test_goal_auto_supersede_strict_subject_order_and_receipt_timestamp(tmp_path: Path) -> None:
    """LM-10 (store.py): strict subject match, no backfill superseding newer goal, current receipt time."""
    emb = EmbeddingService(model_name="fake", enabled=False)
    st = MemoryStore(tmp_path / "goals.db", emb)
    try:
        proj = WriteScope("project", "orchard")
        # Subject isolation: blank goal must NOT supersede subject='billing' goal.
        billing = st.remember_detailed(
            "Goal for billing: reconcile Q1 invoices",
            "fact",
            "pike",
            subject="billing",
            tags=["goal"],
            created_at="2026-01-10T10:00:00+00:00",
            write_scope=proj,
        )
        blank = st.remember_detailed(
            "Goal for orchard: general cleanup",
            "fact",
            "pike",
            subject=None,
            tags=["goal"],
            created_at="2026-02-10T10:00:00+00:00",
            write_scope=proj,
        )
        assert st._primary_conn.execute(
            "SELECT superseded_by FROM memories WHERE id = ?", (billing["id"],)
        ).fetchone()[0] is None
        assert not any("superseded prior active goal" in w for w in blank["warnings"])

        # Non-blank subject must NOT supersede blank-subject goal either.
        auth = st.remember_detailed(
            "Goal for auth: rotate signing keys",
            "fact",
            "pike",
            subject="auth",
            tags=["goal"],
            created_at="2026-03-10T10:00:00+00:00",
            write_scope=proj,
        )
        assert st._primary_conn.execute(
            "SELECT superseded_by FROM memories WHERE id = ?", (blank["id"],)
        ).fetchone()[0] is None
        assert not any("superseded prior active goal" in w for w in auth["warnings"])

        # Backfilled older goal must NOT supersede newer active goal on the same subject.
        older = st.remember_detailed(
            "Goal for auth: legacy key audit",
            "fact",
            "pike",
            subject="auth",
            tags=["goal"],
            created_at="2024-01-01T10:00:00+00:00",
            write_scope=proj,
        )
        assert st._primary_conn.execute(
            "SELECT superseded_by FROM memories WHERE id = ?", (auth["id"],)
        ).fetchone()[0] is None
        assert any(auth["id"] in w and "already has an active goal" in w for w in older["warnings"])

        # Explicit same-timestamp backfill also must NOT supersede.
        same_ts = st.remember_detailed(
            "Goal for auth: duplicate timestamp",
            "fact",
            "pike",
            subject="auth",
            tags=["goal"],
            created_at="2026-03-10T10:00:00+00:00",
            write_scope=proj,
        )
        assert st._primary_conn.execute(
            "SELECT superseded_by FROM memories WHERE id = ?", (auth["id"],)
        ).fetchone()[0] is None
        assert any(auth["id"] in w and "already has an active goal" in w for w in same_ts["warnings"])

        # Newer explicit goal supersedes the latest active goal on 'auth' (same_ts) and
        # stamps the receipt with current utc_now_iso(), not created_at.
        newer = st.remember_detailed(
            "Goal for auth: deploy passkeys",
            "fact",
            "pike",
            subject="auth",
            tags=["goal"],
            created_at="2026-04-01T10:00:00+00:00",
            write_scope=proj,
        )
        assert st._primary_conn.execute(
            "SELECT superseded_by FROM memories WHERE id = ?", (same_ts["id"],)
        ).fetchone()[0] == newer["id"]
        rec = st.receipts(kind="goal_superseded")["receipts"][0]
        assert rec["when"] != "2026-04-01T10:00:00+00:00"
    finally:
        st.close()


def test_vector_index_refresh_catches_reused_conn_id_and_same_conn_max_rowid_reuse(tmp_path: Path) -> None:
    """SL-3: refresh() detects max-rowid delete+insert across reused conn ids and same conn."""
    import gc

    db = tmp_path / "reuse.db"
    wconn = sqlite3.connect(str(db))
    wconn.execute("PRAGMA journal_mode=WAL")
    wconn.execute("CREATE TABLE memory_embeddings (memory_id TEXT PRIMARY KEY, vector BLOB NOT NULL)")
    v_a = pack_vector(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    v_b = pack_vector(np.array([0.0, 1.0, 0.0], dtype=np.float32))
    v_c = pack_vector(np.array([0.0, 0.0, 1.0], dtype=np.float32))
    v_d = pack_vector(np.array([1.0, 1.0, 0.0], dtype=np.float32))
    wconn.executemany("INSERT INTO memory_embeddings VALUES (?, ?)", [("A", v_a), ("B", v_b)])
    wconn.commit()

    idx = VectorIndex()
    r1 = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    id1 = id(r1)
    assert idx.refresh(r1) is True
    assert idx.ids() == ["A", "B"]
    r1.close()
    del r1
    gc.collect()
    # Weakref finalizer dropped the GC'd connection's cached version (if supported by runtime).
    assert id1 not in idx._conn_versions

    # Delete max row B (rowid 2) and insert C (reusing rowid 2).
    wconn.execute("DELETE FROM memory_embeddings WHERE memory_id = 'B'")
    wconn.execute("INSERT INTO memory_embeddings VALUES ('C', ?)", (v_c,))
    wconn.commit()

    # Reuse the freed sqlite3.Connection address when possible and verify refresh still syncs.
    kept: list[sqlite3.Connection] = []
    r2: sqlite3.Connection | None = None
    try:
        for _ in range(50):
            c = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
            if id(c) == id1:
                r2 = c
                break
            kept.append(c)
        target = r2 if r2 is not None else kept[0]
        assert idx.refresh(target) is True
        assert sorted(idx.ids()) == ["A", "C"]
    finally:
        if r2 is not None:
            r2.close()
        for c in kept:
            c.close()

    # Same-connection delete max row C (rowid 2) + insert D (reusing rowid 2): data_version unchanged.
    wconn.execute("DELETE FROM memory_embeddings WHERE memory_id = 'C'")
    wconn.execute("INSERT INTO memory_embeddings VALUES ('D', ?)", (v_d,))
    wconn.commit()
    try:
        assert idx.refresh(wconn) is True
        assert sorted(idx.ids()) == ["A", "D"]
    finally:
        wconn.close()


def test_store_close_inside_read_scope_raises_and_keeps_other_reader_safe(tmp_path: Path) -> None:
    """SL-9: close() called while holding a read connection must raise instead of skipping drain."""
    db = tmp_path / "close_guard.db"
    emb = EmbeddingService(model_name="fake", enabled=False)
    st = MemoryStore(db, emb)
    try:
        st.remember("hello", "fact", "claude-code")
        entered = threading.Event()
        proceed = threading.Event()
        seen: dict[str, object] = {}

        def other_reader() -> None:
            with st._read_scope():
                entered.set()
                proceed.wait(timeout=5)
                seen["count"] = st._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

        t = threading.Thread(target=other_reader)
        t.start()
        assert entered.wait(timeout=5)
        with st._read_scope():
            with pytest.raises(RuntimeError, match="read connection"):
                st.close()
        assert not st._closed
        assert dblock.try_exclusive(db) is None
        proceed.set()
        t.join(timeout=5)
        assert seen["count"] == 1
    finally:
        st.close()


def test_memory_store_in_memory_creates_no_files_and_reopens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SL-10: MemoryStore(Path(':memory:')) must not create .initialized/.lock files in CWD."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    emb = EmbeddingService(model_name="fake", enabled=False)
    s1 = MemoryStore(Path(":memory:"), emb)
    try:
        s1.remember("ephemeral fact", "fact", "claude-code")
        assert len(s1.recall("ephemeral")) == 1
    finally:
        s1.close()
    assert list(cwd.iterdir()) == []

    # Second open in the same CWD must also succeed cleanly.
    s2 = MemoryStore(Path(":memory:"), emb)
    try:
        assert s2.recall("ephemeral") == []
    finally:
        s2.close()
    assert list(cwd.iterdir()) == []

