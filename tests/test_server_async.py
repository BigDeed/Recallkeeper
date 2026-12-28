"""Tools run store work off the event loop: writes serialized, reads concurrent over WAL."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from recallkeeper_mcp import cli
from recallkeeper_mcp.client_policy import FLEET_DEFAULT
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import build_app, create_mcp_server
from recallkeeper_mcp.store import MemoryStore


class BowEmbeddings(EmbeddingService):
    def embed(self, texts: list[str]) -> list[np.ndarray]:
        out = []
        for text in texts:
            vec = np.zeros(128, dtype=np.float32)
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[zlib.crc32(word.encode()) % 128] += 1.0
            out.append(vec)
        return out


def _settings(tmp_data: Path) -> Settings:
    return Settings(
        data_dir=tmp_data,
        token_file=tmp_data / "token",
        host="127.0.0.1",
        port=47997,
        max_content_bytes=65536,
        rate_limit_per_minute=1000,
    )


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    s = MemoryStore(tmp_path / "bow.db", emb, recall_min_cosine=0.0)
    yield s
    s.close()


@pytest.fixture
def mcp(bow_store: MemoryStore, tmp_data: Path):
    return create_mcp_server(_settings(tmp_data), bow_store)


async def _call(mcp, name: str, args: dict) -> dict:
    with policy_test_override(FLEET_DEFAULT):
        res = await mcp.call_tool(name, args)
    return res[1] if isinstance(res, tuple) else res


async def test_slow_store_call_does_not_stall_event_loop(mcp, bow_store, monkeypatch) -> None:
    real = bow_store.recall

    def slow(*a, **kw):
        time.sleep(0.5)
        return real(*a, **kw)

    monkeypatch.setattr(bow_store, "recall", slow)
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.02)
            ticks += 1

    task = asyncio.create_task(ticker())
    try:
        await _call(mcp, "recall", {"query": "anything"})
    finally:
        task.cancel()
    assert ticks >= 15  # a blocked loop would tick about once


async def test_writes_never_overlap_and_reads_run_concurrently(mcp, bow_store, monkeypatch) -> None:
    write_state = {"inside": 0, "max": 0}
    read_state = {"inside": 0, "max": 0}
    guard = threading.Lock()
    read_ids: list[str] = []

    def wrap_write(name: str) -> None:
        real = getattr(bow_store, name)

        def inner(*a, **kw):
            with guard:
                write_state["inside"] += 1
                write_state["max"] = max(write_state["max"], write_state["inside"])
                assert write_state["inside"] == 1, "write re-entered by two threads"
            try:
                time.sleep(0.03)
                return real(*a, **kw)
            finally:
                with guard:
                    write_state["inside"] -= 1

        monkeypatch.setattr(bow_store, name, inner)

    real_recall = bow_store._recall_locked

    def wrapped_recall(*a, **kw):
        with guard:
            read_state["inside"] += 1
            read_state["max"] = max(read_state["max"], read_state["inside"])
        try:
            time.sleep(0.06)
            return real_recall(*a, **kw)
        finally:
            with guard:
                read_state["inside"] -= 1

    wrap_write("remember_detailed")
    wrap_write("forget")
    monkeypatch.setattr(bow_store, "_recall_locked", wrapped_recall)

    seed = await _call(mcp, "remember", {"content": "seed note alpha", "kind": "fact", "source_bot": "juno"})
    read_ids.append(seed["id"])
    write_calls = [
        _call(mcp, "remember", {"content": f"note number {i}", "kind": "fact", "source_bot": "juno"})
        for i in range(5)
    ]
    write_calls.append(_call(mcp, "forget", {"id": read_ids[0], "reason": "cleanup", "source_bot": "juno"}))
    read_calls = [_call(mcp, "recall", {"query": "note"}) for _ in range(5)]
    results = await asyncio.gather(*write_calls, *read_calls)
    assert write_state["max"] == 1
    assert read_state["max"] >= 2
    for res in results[-5:]:
        assert isinstance(res["results"], list)


async def test_recall_items_have_score_cosine_matched_by(mcp) -> None:
    await _call(mcp, "remember", {"content": "Robin likes green tea", "kind": "fact", "source_bot": "juno"})
    out = await _call(mcp, "recall", {"query": "green tea"})
    assert out["results"]
    for item in out["results"]:
        assert "score" in item and "cosine" in item and "matched_by" in item


def test_build_app_does_not_allow_download(tmp_data: Path, monkeypatch) -> None:
    seen: list[object] = []

    def fake_create(cls, allow_download: bool = True):
        seen.append(allow_download)
        return EmbeddingService(model_name="disabled", enabled=False, _model=None)

    monkeypatch.setattr(EmbeddingService, "create", classmethod(fake_create))
    from recallkeeper_mcp import server

    mcp, _ = build_app(_settings(tmp_data))
    try:
        assert seen == [False]
    finally:
        server.get_store().close()


def _run_cli(monkeypatch, argv: list[str]) -> int:
    monkeypatch.setattr("sys.argv", ["recallkeeper", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code


def test_cli_backfill_embeddings_prints_counts(tmp_data: Path, monkeypatch, capsys) -> None:
    db = tmp_data / "recallkeeper.db"
    plain = MemoryStore(db, EmbeddingService(model_name="off", enabled=False, _model=None))
    plain.remember(content="Robin drinks green tea", kind="fact", source_bot="juno")
    plain.close()
    bow = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    seen: list[object] = []

    def fake_create(cls, allow_download: bool = True):
        seen.append(allow_download)
        return bow

    monkeypatch.setattr(EmbeddingService, "create", classmethod(fake_create))
    assert _run_cli(monkeypatch, ["backfill-embeddings", "--limit", "10"]) == 0
    counts = json.loads(capsys.readouterr().out)
    assert isinstance(counts, dict)
    assert seen == [False]


def test_cli_backfill_embeddings_disabled_exits_1(tmp_data: Path, monkeypatch) -> None:
    off = EmbeddingService(model_name="off", enabled=False, _model=None)
    monkeypatch.setattr(EmbeddingService, "create", classmethod(lambda cls, allow_download=True: off))
    assert _run_cli(monkeypatch, ["backfill-embeddings"]) == 1
