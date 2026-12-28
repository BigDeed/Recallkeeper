"""Concurrent WAL read pool, VectorSnapshot copy-on-write, and store decomposition tests."""

from __future__ import annotations

import asyncio
import math
import re
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from recallkeeper_mcp import store as store_module
from recallkeeper_mcp.client_policy import FLEET_DEFAULT
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.vector_index import VectorIndex


class BowEmbeddings(EmbeddingService):
    def embed(self, texts: list[str]) -> list[np.ndarray]:
        out = []
        for text in texts:
            vec = np.zeros(64, dtype=np.float32)
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[zlib.crc32(word.encode()) % 64] += 1.0
            out.append(vec)
        return out


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    s = MemoryStore(tmp_path / "wal.db", emb, recall_min_cosine=0.0)
    yield s
    s.close()


def _settings(tmp_data: Path) -> Settings:
    return Settings(
        data_dir=tmp_data,
        token_file=tmp_data / "token",
        host="127.0.0.1",
        port=47996,
        max_content_bytes=65536,
        rate_limit_per_minute=1000,
    )


async def _call(mcp, name: str, args: dict) -> dict:
    with policy_test_override(FLEET_DEFAULT):
        res = await mcp.call_tool(name, args)
    return res[1] if isinstance(res, tuple) else res


def test_vector_snapshot_copy_on_write() -> None:
    idx = VectorIndex()
    idx._loaded = True
    v1 = np.eye(1, 4, 0, dtype=np.float32)[0]
    v2 = np.eye(1, 4, 1, dtype=np.float32)[0]
    v3 = np.eye(1, 4, 2, dtype=np.float32)[0]
    v4 = np.eye(1, 4, 3, dtype=np.float32)[0]
    idx.add("a", v1, rowid=1)
    idx.add("b", v2, rowid=2)
    snap = idx.snapshot()
    assert len(snap) == 2
    assert snap.ids() == ["a", "b"]
    # Appending past the snapshot slice does not copy the backing matrix.
    idx.add("c", v3, rowid=3)
    assert np.shares_memory(snap.mat, idx._mat)
    assert np.allclose(snap.mat[0], v1)
    # Dropping an active non-last row triggers copy-on-write so snap stays intact.
    idx.remove("a")
    assert not np.shares_memory(snap.mat, idx._mat)
    assert snap.ids() == ["a", "b"]
    assert np.allclose(snap.mat[0], v1)
    assert np.allclose(snap.mat[1], v2)
    # Overwriting an existing active row also preserves the new snapshot.
    snap2 = idx.snapshot()
    idx.add("b", v4, rowid=2)
    assert not np.shares_memory(snap2.mat, idx._mat)
    assert np.allclose(snap2.mat[snap2.position("b")], v2)
    assert np.allclose(idx.scores(v4)[idx.position("b")], 1.0)


async def test_parallel_wal_readers_overlap(bow_store: MemoryStore, tmp_data: Path, monkeypatch) -> None:
    bow_store.remember(
        "Use blue valves on north loop",
        "rule",
        "juno",
        provenance="owner_words",
        write_scope=WriteScope("project", "alpha"),
    )
    bow_store.remember(
        "North loop pressure target is 42 psi",
        "fact",
        "juno",
        subject="pressure",
        write_scope=WriteScope("project", "alpha"),
    )
    mcp = create_mcp_server(_settings(tmp_data), bow_store)

    lock = threading.Lock()
    state = {"active": 0, "max": 0}
    conn_ids: set[int] = set()

    real_vis = bow_store._visible_clause

    def slow_vis(*a, **kw):
        with lock:
            state["active"] += 1
            state["max"] = max(state["max"], state["active"])
            conn_ids.add(id(bow_store._conn))
        try:
            time.sleep(0.08)
            return real_vis(*a, **kw)
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(bow_store, "_visible_clause", slow_vis)

    results = await asyncio.gather(
        _call(mcp, "recall", {"query": "pressure loop", "project": "alpha"}),
        _call(mcp, "recall", {"query": "pressure loop", "project": "alpha"}),
        _call(mcp, "ask", {"question": "What is the north loop pressure target?", "project": "alpha"}),
        _call(mcp, "brief", {"topic": "pressure", "project": "alpha"}),
        _call(mcp, "bubble", {"project": "alpha", "topic": "pressure"}),
        _call(mcp, "bubble", {"project": "alpha", "topic": "pressure"}),
    )
    assert state["max"] >= 3
    assert len(conn_ids) >= 3
    assert results[0]["results"] == results[1]["results"]
    assert results[4]["cursor"] == results[5]["cursor"]
    assert results[4]["status"] in ("ok", "partial")
    assert bow_store._index.syncs == 0


def test_reads_do_not_wait_for_slow_write_embedding(bow_store: MemoryStore, monkeypatch) -> None:
    bow_store.remember(
        "Keep backups on local disk",
        "rule",
        "juno",
        provenance="owner_words",
        write_scope=WriteScope("project", "beta"),
    )
    entered = threading.Event()
    release = threading.Event()
    real_embed_one = bow_store.embeddings.embed_one

    def slow_embed_one(text: str):
        if "cobalt lantern harbor" in text:
            entered.set()
            release.wait(timeout=2.0)
            time.sleep(0.05)
        return real_embed_one(text)

    monkeypatch.setattr(bow_store.embeddings, "embed_one", slow_embed_one)
    write_result: dict[str, object] = {}

    def writer() -> None:
        write_result["out"] = bow_store.remember_detailed(
            "cobalt lantern harbor is the staging codename",
            "fact",
            "juno",
            subject="staging codename",
            write_scope=WriteScope("project", "beta"),
        )

    wt = threading.Thread(target=writer)
    wt.start()
    assert entered.wait(timeout=2.0)

    t0 = time.monotonic()
    b_res = bow_store.brief(viewer="juno", client_id="fleet")
    d_res = bow_store.decisions(viewer="juno", client_id="fleet")
    bub_res = bow_store.bubble(project="beta", topic="staging", viewer="juno", client_id="fleet")
    elapsed = time.monotonic() - t0
    assert elapsed < 0.15
    assert b_res["status"] != "unavailable"
    assert isinstance(d_res, list)
    assert bub_res["status"] in ("ok", "partial", "empty")

    release.set()
    wt.join(timeout=5.0)
    assert not wt.is_alive()
    assert "id" in write_result["out"]

    after = bow_store.bubble(project="beta", topic="cobalt lantern harbor", viewer="juno", client_id="fleet")
    assert any("cobalt lantern harbor" in item["text"] for item in after["details"])


def test_concurrent_hard_purge_and_recall_snapshot_safety(bow_store: MemoryStore) -> None:
    seed_ids = [
        bow_store.remember(f"initial sensor reading {i} kelvin", "fact", "juno")
        for i in range(25)
    ]
    qvec = bow_store.embeddings.embed_one("sensor reading kelvin")
    stop = threading.Event()
    errors: list[BaseException] = []

    def reader(seed: int) -> None:
        try:
            while not stop.is_set():
                rows = bow_store.recall("sensor reading kelvin", limit=10, viewer="juno")
                for row in rows:
                    cos = row["cosine"]
                    if cos is not None:
                        assert math.isfinite(cos) and -1.01 <= cos <= 1.01
                hits = bow_store.vector_neighbors(qvec, k=10, viewer="juno", client_id="fleet")
                for _mid, cos in hits:
                    assert math.isfinite(cos) and -1.01 <= cos <= 1.01
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    readers = [threading.Thread(target=reader, args=(i,)) for i in range(4)]
    for t in readers:
        t.start()
    try:
        live = list(seed_ids)
        for i in range(40):
            new_id = bow_store.remember(f"transient reading {i} sensor kelvin", "fact", "juno")
            live.append(new_id)
            if live:
                victim = live.pop(0)
                bow_store.hard_purge(victim)
    finally:
        stop.set()
        for t in readers:
            t.join(timeout=10.0)

    assert not any(t.is_alive() for t in readers)
    assert errors == []
    assert bow_store._primary_conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_store_decomposition_and_legacy_reexports() -> None:
    store_path = Path(__file__).resolve().parents[1] / "src" / "recallkeeper_mcp" / "store.py"
    line_count = len(store_path.read_text(encoding="utf-8").splitlines())
    assert line_count < 2000, f"store.py has {line_count} lines; expected < 2000"
    for name in (
        "MemoryStore",
        "utc_now_iso",
        "normalize_content",
        "content_hash",
        "parse_tags",
        "_authority",
        "_AUTHORITY_SQL",
        "RECALL_COMMON_WORDS",
        "_BOT_NAME_WORDS",
        "_fts_varints",
        "_floor_words",
    ):
        assert hasattr(store_module, name), f"Missing re-export {name}"
