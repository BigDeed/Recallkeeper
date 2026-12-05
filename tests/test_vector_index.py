"""The in-memory vector index, the backfill, the maintenance thread and store locking."""

from __future__ import annotations

import random
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from recallkeeper_mcp.embeddings import cosine_similarity, pack_vector, unpack_vector
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.vector_index import VectorIndex
from tests.test_audit import BowEmbeddings


def _bow(enabled: bool = True) -> BowEmbeddings:
    return BowEmbeddings(model_name="bow", enabled=enabled, _model=None)


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    mem = MemoryStore(tmp_path / "vi.db", _bow(), recall_min_cosine=0.62)
    yield mem
    mem.close()


def _db_vectors(store: MemoryStore) -> dict[str, np.ndarray]:
    with store.exclusive():
        rows = store._conn.execute("SELECT memory_id, vector FROM memory_embeddings").fetchall()
    return {r[0]: unpack_vector(r[1]) for r in rows}


def assert_in_sync(store: MemoryStore, query: str = "garage door code kitchen") -> VectorIndex:
    """The index holds exactly the stored vectors and scores them like brute force."""
    db = _db_vectors(store)
    with store.exclusive():
        index = store._vector_index()
        assert set(index.ids()) == set(db)
        qvec = store.embeddings.embed_one(query)
        got = index.cosines(qvec, list(db))
    for mid, vec in db.items():
        assert got[mid] == pytest.approx(cosine_similarity(qvec, vec), abs=1e-5)
    return index


# ------------------------------------------------------------------ the index itself


def test_top_k_equals_brute_force() -> None:
    rng = np.random.default_rng(7)
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE memory_embeddings (memory_id TEXT PRIMARY KEY, vector BLOB NOT NULL)")
    vectors = {f"m{i:04d}": rng.normal(size=384).astype(np.float32) for i in range(400)}
    conn.executemany(
        "INSERT INTO memory_embeddings VALUES (?, ?)",
        [(mid, pack_vector(v)) for mid, v in vectors.items()],
    )
    conn.commit()
    index = VectorIndex()
    assert index.refresh(conn) is True and index.refresh(conn) is False
    assert len(index) == 400 and index.dim == 384
    for _ in range(5):
        q = rng.normal(size=384).astype(np.float32)
        brute = sorted(((mid, cosine_similarity(q, v)) for mid, v in vectors.items()), key=lambda t: -t[1])
        for k in (1, 10, 400, 1000):
            top = index.top_k(q, k)
            assert [mid for mid, _ in top] == [mid for mid, _ in brute[: min(k, 400)]]
            for (_, a), (_, b) in zip(top, brute):
                assert a == pytest.approx(b, abs=1e-5)
        scores = index.cosines(q, list(vectors))
        assert all(scores[mid] == pytest.approx(cosine_similarity(q, v), abs=1e-5) for mid, v in vectors.items())
    # A query of another dimension cannot be compared; it is not an error.
    assert index.top_k(np.ones(10, dtype=np.float32), 5) == []
    assert not index.comparable(np.ones(10, dtype=np.float32))


def test_index_add_remove_and_out_of_band_writes() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE memory_embeddings (memory_id TEXT PRIMARY KEY, vector BLOB NOT NULL)")
    index = VectorIndex()
    index.refresh(conn)
    assert len(index) == 0 and index.top_k(np.ones(4), 3) == []
    a, b = np.array([1, 0, 0, 0], np.float32), np.array([0, 1, 0, 0], np.float32)
    cur = conn.execute("INSERT INTO memory_embeddings VALUES ('a', ?)", (pack_vector(a),))
    index.add("a", a, rowid=cur.lastrowid)
    conn.commit()
    assert index.refresh(conn) is False  # applied in place, no re-read needed
    # A write on the same connection that bypasses add() is caught by the table fingerprint.
    conn.execute("INSERT INTO memory_embeddings VALUES ('b', ?)", (pack_vector(b),))
    conn.commit()
    assert index.refresh(conn) is True and set(index.ids()) == {"a", "b"}
    assert index.top_k(b, 1)[0][0] == "b"
    conn.execute("DELETE FROM memory_embeddings WHERE memory_id = 'a'")
    conn.commit()
    assert index.refresh(conn) is True and index.ids() == ["b"]
    assert index.full_loads == 1


# ------------------------------------------------------------------ in sync with the store


def test_index_stays_in_sync_through_every_write_path(bow_store: MemoryStore) -> None:
    store = bow_store
    a = store.remember("The garage door code is kept in the kitchen drawer", "fact", "the-steward")
    b = store.remember("Tessa takes piano lessons every Tuesday", "fact", "juno")
    index = assert_in_sync(store)
    loads = index.full_loads
    assert loads == 1

    c = store.remember("The garage remote battery was replaced", "fact", "the-steward")
    index = assert_in_sync(store)
    assert c in index.ids() and index.full_loads == loads and index.syncs == 0  # queue applied

    store.forget(b, "obsolete", "juno")
    assert_in_sync(store)  # the vector stays; recall filters the row out
    assert b not in [r["id"] for r in store.recall("piano lessons Tuesday", min_cosine=0.0)]

    new = store.supersede(a, "The garage door code is kept in the hall closet", "the-steward")
    index = assert_in_sync(store)
    assert {a, new} <= set(index.ids())
    got = [r["id"] for r in store.recall("garage door code", min_cosine=0.0)]
    assert new in got and a not in got

    store.hard_purge(c)
    index = assert_in_sync(store)
    assert c not in index.ids()
    near = store.vector_neighbors(
        store.embeddings.embed_one("garage remote battery"), k=50, viewer="juno", client_id="fleet"
    )
    assert near and c not in [mid for mid, _ in near]
    assert index.full_loads == loads


def test_rolled_back_transaction_leaves_index_unchanged(bow_store: MemoryStore) -> None:
    store = bow_store
    store.remember("The garage door code is kept in the kitchen drawer", "fact", "the-steward")
    assert_in_sync(store)
    before = set(store._index.ids())
    with pytest.raises(RuntimeError, match="boom"):
        with store._write_transaction():
            store.remember("A row that is rolled back", "fact", "juno")
            raise RuntimeError("boom")
    assert set(store._index.ids()) == before
    assert_in_sync(store)

    # The index read the uncommitted row inside the unit; the rollback must not leave it behind.
    # It costs one id re-read (a sync), not a full reload.
    loads, syncs = store._index.full_loads, store._index.syncs
    with pytest.raises(RuntimeError, match="boom"):
        with store._write_transaction():
            store.remember("Another rolled back row about the garage", "fact", "juno")
            near = store.vector_neighbors(store.embeddings.embed_one("rolled back garage"), k=5, viewer="juno", client_id="fleet")
            assert len(near) == 2
            raise RuntimeError("boom")
    index = assert_in_sync(store)
    assert set(index.ids()) == before
    assert index.full_loads == loads and index.syncs > syncs

    # A failed write (supersede of a missing row) rolls back its vector too.
    with pytest.raises(ValueError):
        store.remember_detailed("Points at nothing", "fact", "juno", supersedes_id="no-such-id")
    assert set(store._index.ids()) == before
    assert_in_sync(store)


def test_second_store_on_same_file_is_seen(tmp_path: Path) -> None:
    db = tmp_path / "shared.db"
    first = MemoryStore(db, _bow(), recall_min_cosine=0.62)
    second = MemoryStore(db, _bow(), recall_min_cosine=0.62)
    try:
        a = first.remember("The garage door code is kept in the kitchen drawer", "fact", "the-steward")
        assert_in_sync(first)
        loads = first._index.full_loads
        b = second.remember("Garage door opener code changed in March", "fact", "the-steward")
        qvec = first.embeddings.embed_one("garage door opener code")
        near = [mid for mid, _ in first.vector_neighbors(qvec, k=5, viewer="juno", client_id="fleet")]
        assert near[0] == b and a in near
        assert first._index.full_loads == loads and first._index.syncs >= 1  # data_version
        assert [r["id"] for r in first.recall("opener march")][:1] == [b]
        second.hard_purge(b)
        assert [mid for mid, _ in first.vector_neighbors(qvec, k=5, viewer="juno", client_id="fleet")] == [a]
        assert_in_sync(first)
    finally:
        second.close()
        first.close()


def test_remember_with_precomputed_vector_does_not_embed(bow_store: MemoryStore, monkeypatch) -> None:
    store = bow_store
    text = "The garage door code is kept in the kitchen drawer"
    vec = store.embeddings.embed_one(text)

    def no_embed(texts):  # noqa: ANN001
        raise AssertionError("embed must not be called when a vector is given")

    monkeypatch.setattr(store.embeddings, "embed", no_embed)
    out = store.remember_detailed(text, "fact", "the-steward", vector=vec)
    stored = _db_vectors(store)[out["id"]]
    assert np.allclose(stored, vec)
    monkeypatch.undo()
    assert_in_sync(store)


# ------------------------------------------------------------------ backfill


def _rows_without_vectors(tmp_path: Path, texts: list[str]) -> tuple[MemoryStore, BowEmbeddings, list[str]]:
    emb = _bow(enabled=False)
    store = MemoryStore(tmp_path / "bf.db", emb, recall_min_cosine=0.62)
    ids = [store.remember(t, "fact", "juno") for t in texts]
    assert _db_vectors(store) == {}
    return store, emb, ids


TEXTS = [
    "The garage door code is kept in the kitchen drawer",
    "Tessa takes piano lessons every Tuesday",
    "The lawn mower needs a new blade",
    "Jonah plays soccer on Saturdays",
]


def test_backfill_is_idempotent_and_skips_forgotten_rows(tmp_path: Path) -> None:
    store, emb, ids = _rows_without_vectors(tmp_path, TEXTS)
    try:
        assert store.backfill_embeddings()["enabled"] is False
        store.forget(ids[1], "obsolete", "juno")
        assert store.stats()["embeddings_missing"] == 3
        emb.enabled = True
        first = store.backfill_embeddings(batch_size=2)
        assert (first["candidates"], first["stored"], first["skipped"], first["remaining"]) == (3, 3, 0, 0)
        assert set(_db_vectors(store)) == {ids[0], ids[2], ids[3]}
        again = store.backfill_embeddings()
        assert (again["candidates"], again["stored"], again["remaining"]) == (0, 0, 0)
        assert store.stats()["embeddings_missing"] == 0
        assert_in_sync(store)
        assert [r["id"] for r in store.recall("mower blade")][:1] == [ids[2]]
        partial = store.backfill_embeddings(limit=1)
        assert partial["candidates"] == 0
    finally:
        store.close()


@pytest.mark.parametrize("action", ["purge", "forget"])
def test_backfill_survives_purge_between_select_and_insert(tmp_path: Path, monkeypatch, action: str) -> None:
    store, emb, ids = _rows_without_vectors(tmp_path, TEXTS)
    try:
        emb.enabled = True
        victim = ids[0]
        real_embed = emb.embed
        calls = []

        def embed_and_interfere(texts):  # noqa: ANN001
            if not calls:
                # Another thread changes the row while the backfill embeds. If the backfill held
                # the store lock while embedding, this thread could not finish.
                def change() -> None:
                    if action == "purge":
                        store.hard_purge(victim)
                    else:
                        store.forget(victim, "gone", "juno")

                worker = threading.Thread(target=change)
                worker.start()
                worker.join(5)
                assert not worker.is_alive(), "backfill held the store lock while embedding"
            calls.append(len(texts))
            return real_embed(texts)

        monkeypatch.setattr(emb, "embed", embed_and_interfere)
        out = store.backfill_embeddings()
        assert (out["candidates"], out["stored"], out["skipped"], out["remaining"]) == (4, 3, 1, 0)
        assert victim not in _db_vectors(store)
        monkeypatch.undo()
        assert_in_sync(store)
    finally:
        store.close()


def test_backfill_skips_a_row_the_model_rejects(tmp_path: Path, monkeypatch) -> None:
    store, emb, ids = _rows_without_vectors(tmp_path, TEXTS)
    try:
        emb.enabled = True
        real_embed = emb.embed

        def picky(texts):  # noqa: ANN001
            if any("mower" in t for t in texts):
                raise RuntimeError("model rejected the text")
            return real_embed(texts)

        monkeypatch.setattr(emb, "embed", picky)
        out = store.backfill_embeddings()
        assert (out["stored"], out["failed"], out["remaining"]) == (3, 1, 1)
        assert set(_db_vectors(store)) == {ids[0], ids[1], ids[3]}
        assert_in_sync(store)
    finally:
        store.close()


# ------------------------------------------------------------------ maintenance thread


def _wait_for(predicate, timeout: float = 10.0) -> bool:  # noqa: ANN001
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def test_maintenance_enables_backfills_and_stops_on_close(tmp_path: Path, monkeypatch) -> None:
    store, emb, ids = _rows_without_vectors(tmp_path, TEXTS)
    calls: list[bool] = []

    def fake_try_load(allow_download: bool) -> bool:
        calls.append(allow_download)
        if len(calls) < 3:
            emb.last_error = "OSError: not cached"
            return False
        emb.enabled = True
        emb.last_error = None
        return True

    monkeypatch.setattr(emb, "try_load", fake_try_load)
    store.maintenance_join_timeout = 5.0
    try:
        assert store.start_embedding_maintenance(
            allow_download=False, retry_initial=0.02, retry_max=0.05, backfill_interval=0.05
        )
        assert not store.start_embedding_maintenance(False)  # already running
        assert _wait_for(lambda: emb.enabled and store.stats()["embeddings_missing"] == 0)
        assert len(calls) == 3 and set(calls) == {False}
        assert set(_db_vectors(store)) == set(ids)
        # A row written while the thread runs is embedded on write and stays in the index.
        late = store.remember("The shed key hangs by the back door", "fact", "juno")
        assert_in_sync(store)
        assert late in store._index.ids()
        thread = store._maint_thread
        assert thread is not None and thread.is_alive()
    finally:
        started = time.monotonic()
        store.close()
        elapsed = time.monotonic() - started
    assert not thread.is_alive()
    assert elapsed < store.maintenance_join_timeout
    store.close()  # still idempotent


def test_maintenance_retries_with_backoff_until_closed(tmp_path: Path, monkeypatch) -> None:
    store, emb, _ = _rows_without_vectors(tmp_path, TEXTS[:1])
    stamps: list[float] = []
    monkeypatch.setattr(emb, "try_load", lambda allow: stamps.append(time.monotonic()) or False)
    try:
        store.start_embedding_maintenance(True, retry_initial=0.05, retry_max=0.2, backfill_interval=1)
        assert _wait_for(lambda: len(stamps) >= 5, timeout=5)
    finally:
        store.close()
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert gaps[0] >= 0.04 and gaps[2] > gaps[0]  # 0.05, 0.1, 0.2, 0.2, ...
    assert all(g < 1.0 for g in gaps)
    assert store._maint_thread is None


# ------------------------------------------------------------------ locking


def test_exclusive_blocks_other_threads(bow_store: MemoryStore) -> None:
    store = bow_store
    mid = store.remember("The garage door code is kept in the kitchen drawer", "fact", "the-steward")
    qvec = store.embeddings.embed_one("garage")
    calls = {
        "stats": store.stats,
        "recall": lambda: store.recall("garage"),
        "decisions": store.decisions,
        "history": lambda: store.history(mid),
        "entities_of": lambda: store.entities_of(mid),
        "list_entities": store.list_entities,
        "review_queue": store.review_queue,
        "timeline": store.timeline,
        "vector_neighbors": lambda: store.vector_neighbors(qvec, k=3, viewer="juno", client_id="fleet"),
        "backfill_embeddings": store.backfill_embeddings,
    }
    done: dict[str, float] = {}

    def reader(name: str) -> None:
        calls[name]()
        done[name] = time.monotonic()

    with store.exclusive():
        workers = [threading.Thread(target=reader, args=(name,)) for name in calls]
        for w in workers:
            w.start()
        time.sleep(0.3)
        assert done == {}  # every one is blocked while another thread holds the store
        released = time.monotonic()
    for w in workers:
        w.join(5)
    assert set(done) == set(calls)
    assert all(at >= released for at in done.values())


def test_two_threads_mixed_calls_inside_exclusive(bow_store: MemoryStore, monkeypatch) -> None:
    store = bow_store
    words = "garage door code kitchen piano lesson tuesday soccer saturday mower blade shed key".split()
    errors: list[BaseException] = []
    seen = _watch_embed(store, monkeypatch)
    store.start_embedding_maintenance(False, backfill_interval=0.01)

    def worker(seed: int) -> None:
        rng = random.Random(seed)
        mine: list[str] = []
        try:
            for i in range(200):
                op = rng.choice(["remember", "remember", "recall", "recall", "forget", "supersede",
                                 "decisions", "stats", "history", "neighbors", "backfill"])
                text = " ".join(rng.sample(words, 4)) + f" note {seed}-{i}"
                with store.exclusive():
                    if op == "remember" or not mine and op in ("forget", "supersede", "history"):
                        mine.append(store.remember(text, "fact", "juno"))
                    elif op == "recall":
                        for item in store.recall(" ".join(rng.sample(words, 2)), limit=5):
                            assert {"score", "cosine", "matched_by"} <= item.keys()
                    elif op == "forget":
                        store.forget(mine.pop(), "test", "juno")
                    elif op == "supersede":
                        mine.append(store.supersede(mine.pop(), text + " v2", "juno"))
                    elif op == "decisions":
                        store.decisions(subject="nothing")
                    elif op == "stats":
                        store.stats()
                    elif op == "history":
                        store.history(mine[-1])
                    elif op == "neighbors":
                        store.vector_neighbors(store.embeddings.embed_one(text), k=5, viewer="juno", client_id="fleet")
                    else:
                        store.backfill_embeddings(limit=5)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(s,)) for s in (1, 2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert not any(t.is_alive() for t in threads)
    assert errors == []
    assert seen and not any(call["in_tx"] for call in seen)  # no thread embedded inside its write
    store.stop_embedding_maintenance()
    assert_in_sync(store)
    with store.exclusive():
        assert store._conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not store._conn.in_transaction


# ------------------------------------------------------------------ H1: the model never runs inside a write


def _watch_embed(store: MemoryStore, monkeypatch, delay: float = 0.0) -> list[dict]:
    """Record, for every embed() call, whether the calling thread had a write transaction open."""
    seen: list[dict] = []
    real = store.embeddings.embed

    def watched(texts):  # noqa: ANN001
        owns_lock = store._write_lock._is_owned()
        seen.append(
            {
                "n": len(texts),
                "thread": threading.current_thread().name,
                "in_tx": owns_lock and (store._tx_depth > 0 or store._conn.in_transaction),
                "at": time.monotonic(),
            }
        )
        if delay:
            time.sleep(delay)
        return real(texts)

    monkeypatch.setattr(store.embeddings, "embed", watched)
    return seen


def test_no_write_transaction_is_open_while_embedding(tmp_path: Path, monkeypatch) -> None:
    store, emb, ids = _rows_without_vectors(tmp_path, TEXTS)
    try:
        emb.enabled = True
        seen = _watch_embed(store, monkeypatch)
        real = store.embeddings.embed

        def strict(texts):  # noqa: ANN001
            # The single-threaded form of the rule: no transaction on the connection at all.
            assert not store._conn.in_transaction, "embed() ran inside a write transaction"
            return real(texts)

        monkeypatch.setattr(store.embeddings, "embed", strict)
        first = store.remember("The shed key hangs by the back door", "fact", "juno")
        store.remember_detailed("Recycling goes out every second Monday", "fact", "juno")
        store.supersede(first, "The shed key hangs in the hall closet", "juno")
        store.recall("shed key")
        store.ingest([{"content": "The bikes need new tires", "source_ref": "j:1", "source_bot": "abacus"}])
        store.backfill_embeddings()
        with store.exclusive():
            store.remember("A row written inside exclusive()", "fact", "juno")
        assert len(seen) >= 8 and not any(call["in_tx"] for call in seen)
        assert store.stats()["embeddings_missing"] == 0
    finally:
        store.close()


def test_remember_does_not_hold_the_sqlite_write_lock_while_embedding(bow_store: MemoryStore, monkeypatch) -> None:
    store = bow_store
    entered, release = threading.Event(), threading.Event()
    real = store.embeddings.embed

    def slow(texts):  # noqa: ANN001
        entered.set()
        release.wait(5)
        return real(texts)

    monkeypatch.setattr(store.embeddings, "embed", slow)
    worker = threading.Thread(target=lambda: store.remember("The porch light is on a timer", "fact", "juno"))
    worker.start()
    try:
        assert entered.wait(5)
        other = sqlite3.connect(str(store.db_path), timeout=0.5, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")  # would fail with "database is locked" before H1
            other.execute("ROLLBACK")
        finally:
            other.close()
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert [r["content"] for r in store.recall("porch light timer")][:1] == ["The porch light is on a timer"]


def test_backfill_embeds_one_text_at_a_time_and_lets_a_tool_call_in(tmp_path: Path, monkeypatch) -> None:
    texts = [f"Garden note {i} about the tomato beds and the basil" for i in range(12)]
    store, emb, _ = _rows_without_vectors(tmp_path, texts)
    try:
        emb.enabled = True
        seen = _watch_embed(store, monkeypatch, delay=0.15)
        result: dict = {}
        worker = threading.Thread(
            target=lambda: result.update(store.backfill_embeddings()), name="backfill-test"
        )
        worker.start()
        assert _wait_for(lambda: len(seen) >= 2, timeout=5)
        started = time.monotonic()
        with store.exclusive():  # how the server runs a tool call
            store.recall("tomato basil")
        waited = time.monotonic() - started
        worker.join(30)
        assert result["stored"] == 12 and result["remaining"] == 0
        backfill_calls = [c for c in seen if c["thread"] == "backfill-test"]
        assert {c["n"] for c in backfill_calls} == {1}  # one text per call
        assert not any(c["in_tx"] for c in seen)
        # The tool call waited for at most the text in progress (0.15 s) plus its own embed,
        # not for the remaining backfill (about 1.5 s).
        assert waited < 0.9, waited
    finally:
        store.close()


def test_backfill_stops_between_texts(tmp_path: Path, monkeypatch) -> None:
    store, emb, _ = _rows_without_vectors(tmp_path, [f"Shed item {i} on the top shelf" for i in range(10)])
    try:
        emb.enabled = True
        stop = threading.Event()
        real = emb.embed
        calls = []

        def stop_on_third(texts):  # noqa: ANN001
            calls.append(texts)
            if len(calls) == 3:
                stop.set()
            return real(texts)

        monkeypatch.setattr(emb, "embed", stop_on_third)
        out = store.backfill_embeddings(stop=stop)
        assert len(calls) == 3
        assert (out["stored"], out["remaining"]) == (3, 7)  # what was embedded is still kept
    finally:
        store.close()


# ------------------------------------------------------------------ L1: vector dimension


def test_store_rejects_a_vector_of_another_dimension(bow_store: MemoryStore) -> None:
    store = bow_store
    store.recall("warm up")  # the store has now seen a model vector (128 dimensions)
    with pytest.raises(ValueError, match="dimensions"):
        store.remember("An ingest item with a bad precomputed vector", "fact", "juno", vector=[0.1, 0.2, 0.3])
    assert store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    good = store.remember("summer holiday family vacation in july", "fact", "juno")
    assert store._index.dim == 128
    assert [r["id"] for r in store.recall("family vacation july")] == [good]


def test_a_bad_first_vector_cannot_fix_the_index_dimension(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "dim.db", _bow(), recall_min_cosine=0.62)
    try:
        store.remember("A row with a three number vector", "fact", "juno", vector=[0.1, 0.2, 0.3])
        good = store.remember("summer holiday family vacation in july", "fact", "juno")
        assert [r["id"] for r in store.recall("family vacation july")] == [good]
        assert store._index.dim == 128
    finally:
        store.close()
    # After a restart the full load keeps the model's dimension, even if most stored vectors
    # had another one.
    db = tmp_path / "dim.db"
    raw = sqlite3.connect(str(db))
    rows = [r[0] for r in raw.execute("SELECT id FROM memories")]
    raw.execute("DELETE FROM memory_embeddings")
    for mid in rows:
        raw.execute("INSERT INTO memory_embeddings VALUES (?, ?)", (mid, pack_vector(np.ones(3, np.float32))))
    raw.execute("DELETE FROM memory_embeddings WHERE memory_id = ?", (good,))
    raw.execute(
        "INSERT INTO memory_embeddings VALUES (?, ?)",
        (good, pack_vector(_bow().embed_one("summer holiday family vacation in july"))),
    )
    raw.commit()
    raw.close()
    store = MemoryStore(db, _bow(), recall_min_cosine=0.62)
    try:
        assert [r["id"] for r in store.recall("family vacation july")] == [good]
        assert store._index.dim == 128 and len(store._index) == 1
    finally:
        store.close()


# ------------------------------------------------------------------ L3: commits elsewhere


def test_unrelated_commit_elsewhere_does_not_resync(bow_store: MemoryStore) -> None:
    store = bow_store
    store.remember("The garage door code is kept in the kitchen drawer", "fact", "the-steward")
    index = assert_in_sync(store)
    loads, syncs = index.full_loads, index.syncs
    other = sqlite3.connect(str(store.db_path))
    try:
        other.execute("CREATE TABLE IF NOT EXISTS unrelated (x)")
        other.execute("INSERT INTO unrelated VALUES (1)")
        other.commit()
    finally:
        other.close()
    with store.exclusive():
        assert store._vector_index().refresh(store._conn) is False
    assert (index.full_loads, index.syncs) == (loads, syncs)


def test_rowid_reuse_by_another_store_is_detected(tmp_path: Path) -> None:
    db = tmp_path / "reuse.db"
    first = MemoryStore(db, _bow(), recall_min_cosine=0.62)
    second = MemoryStore(db, _bow(), recall_min_cosine=0.62)
    try:
        first.remember("The garage door code is kept in the kitchen drawer", "fact", "the-steward")
        last = first.remember("The lawn mower needs a new blade", "fact", "juno")
        assert_in_sync(first)
        top = first._conn.execute("SELECT MAX(rowid) FROM memory_embeddings").fetchone()[0]
        second.hard_purge(last)  # frees the highest rowid ...
        new = second.remember("The snow shovel is behind the shed", "fact", "juno")
        reused = second._conn.execute(
            "SELECT rowid FROM memory_embeddings WHERE memory_id = ?", (new,)
        ).fetchone()[0]
        assert reused == top  # ... which the next vector takes: same count, same highest rowid
        near = first.vector_neighbors(
            first.embeddings.embed_one("snow shovel shed"), k=1, viewer="juno", client_id="fleet"
        )
        assert near[0][0] == new
        assert_in_sync(first)
    finally:
        second.close()
        first.close()
