"""R3-b item 2: use counts, counted in memory and written in batches.

recall, ask and brief never write to the database. The server notes which rows a tool returned;
a background flush (every minute, and at close) writes them in one short transaction to
memory_use. A failed flush keeps the counts. Use counts do not change ranking in this release.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore


def _use(store: MemoryStore) -> dict[str, tuple[str, int]]:
    return {r[0]: (r[1], r[2]) for r in store._conn.execute("SELECT memory_id, last_recalled_at, recall_count FROM memory_use")}


def test_note_and_flush(store: MemoryStore) -> None:
    a = store.remember("The porch light is on a timer", "fact", "juno")
    b = store.remember("The hose is in the shed", "fact", "juno")
    store.note_use([a, b], now="2026-11-01T00:00:00+00:00")
    store.note_use([a], now="2026-11-02T00:00:00+00:00")
    assert _use(store) == {}  # nothing written yet
    gen = store._write_gen
    assert store.flush_use_counts() == 2
    assert store._write_gen == gen  # recall caches are kept
    assert _use(store) == {a: ("2026-11-02T00:00:00+00:00", 2), b: ("2026-11-01T00:00:00+00:00", 1)}
    store.note_use([a], now="2026-10-01T00:00:00+00:00")  # an older stamp never moves it back
    store.flush_use_counts()
    assert _use(store)[a] == ("2026-11-02T00:00:00+00:00", 3)
    assert store.flush_use_counts() == 0


def test_failed_flush_keeps_counts_and_never_raises(store: MemoryStore) -> None:
    a = store.remember("The porch light is on a timer", "fact", "juno")
    store.note_use([a], now="2026-11-01T00:00:00+00:00")
    store._conn.execute("ALTER TABLE memory_use RENAME TO memory_use_away")
    store._conn.commit()
    assert store.flush_use_counts() == 0
    assert store.recall("porch light")  # reads still work
    store._conn.execute("ALTER TABLE memory_use_away RENAME TO memory_use")
    store._conn.commit()
    assert store.flush_use_counts() == 1
    assert _use(store)[a][1] == 1


def test_counter_is_capped(store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MemoryStore, "USE_COUNT_MAX_IDS", 2)
    store.note_use(["x1", "x2", "x3"])
    assert set(store._use_counts) == {"x1", "x2"}


def test_close_flushes(tmp_data: Path, disabled_embeddings: EmbeddingService) -> None:
    db = tmp_data / "close.db"
    s = MemoryStore(db, disabled_embeddings, allow_create=True)
    a = s.remember("The porch light is on a timer", "fact", "juno")
    s.note_use([a])
    s.close()
    again = MemoryStore(db, disabled_embeddings)
    try:
        assert _use(again)[a][1] == 1
    finally:
        again.close()


def test_background_flush_thread(store: MemoryStore) -> None:
    import time

    a = store.remember("The porch light is on a timer", "fact", "juno")
    assert store.start_use_flush(interval=0.05) is True
    assert store.start_use_flush(interval=0.05) is False
    store.note_use([a])
    deadline = time.monotonic() + 5
    while not _use(store) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert _use(store)[a][1] == 1


def test_read_paths_write_nothing(store: MemoryStore) -> None:
    store.remember("The porch light is on a timer", "fact", "juno")
    before = store._conn.total_changes
    store.recall("porch light")
    store.ask("is the porch light on a timer")
    store.brief(topic="porch")
    assert store._conn.total_changes == before
    assert _use(store) == {}


@pytest.fixture
def mcp(store: MemoryStore, tmp_data: Path):
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47992,
        max_content_bytes=4096, rate_limit_per_minute=1000,
    )
    server = create_mcp_server(settings, store)
    install_policies({"fleet": FLEET_DEFAULT})
    return server


async def call(mcp, name: str, args: dict) -> dict:
    with policy_test_override(FLEET_DEFAULT):
        res = await mcp.call_tool(name, args)
    return res[1] if isinstance(res, tuple) else res


async def test_tools_count_what_they_return(mcp, store: MemoryStore) -> None:
    a = store.remember("The porch light is on a timer", "fact", "juno")
    store.remember("The garden hose is in the shed", "fact", "juno")
    out = await call(mcp, "recall", {"query": "porch light timer"})
    returned = [r["id"] for r in out["results"]]
    assert a in returned
    ask = await call(mcp, "ask", {"question": "is the porch light on a timer"})
    await call(mcp, "brief", {"topic": "porch light"})
    store.flush_use_counts()
    use = _use(store)
    assert set(use) <= set(returned) | {ask["current"]["id"]} | {r["id"] for r in ask["related"]}
    assert use[a][1] >= 2
    # Ranking is not changed by use counts.
    again = await call(mcp, "recall", {"query": "porch light timer"})
    assert [r["id"] for r in again["results"]] == returned
