"""Regression tests for v0.4.2 storage-locks fixes."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from recallkeeper_mcp.embeddings import pack_vector
from recallkeeper_mcp.vector_index import VectorIndex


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
