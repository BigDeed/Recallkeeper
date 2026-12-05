"""R3-b item 5: the feedback tool and scripts/calibration.py."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore

ROOT = Path(__file__).resolve().parent.parent
HELPER = dataclasses.replace(
    FLEET_DEFAULT, client_id="helper", allowed_bots=frozenset({"claude-code"}), owner_words=False,
    sensitivity_read=frozenset(),
)


@pytest.fixture(autouse=True)
def _policies() -> None:
    install_policies({"fleet": FLEET_DEFAULT, "helper": HELPER})


def _rows(store: MemoryStore) -> list[dict]:
    return [dict(r) for r in store._conn.execute("SELECT * FROM feedback ORDER BY id")]


def test_feedback_is_stored_with_counts_friendly_fields(store: MemoryStore) -> None:
    mid = store.remember("The porch light is on a timer", "fact", "juno")
    assert store.feedback("right", "ask", confidence="Sure", memory_id=mid, note="worked") == {"ok": True}
    store.feedback("wrong", "recall")
    rows = _rows(store)
    assert [(r["rating"], r["about"], r["confidence"], r["memory_id"], r["note"], r["written_by"]) for r in rows] == [
        ("right", "ask", "sure", mid, "worked", "fleet"),
        ("wrong", "recall", None, None, None, "fleet"),
    ]


def test_feedback_validates_and_guards_secrets(store: MemoryStore) -> None:
    with pytest.raises(ValueError, match="rating must be"):
        store.feedback("great", "ask")
    with pytest.raises(ValueError, match="about must be"):
        store.feedback("right", "everything")
    with pytest.raises(ValueError, match="confidence must be"):
        store.feedback("right", "ask", confidence="very")
    with pytest.raises(ValueError, match="at most 300"):
        store.feedback("right", "ask", note="x" * 301)
    with pytest.raises(ValueError):
        store.feedback("right", "ask", note="the password is hunter2hunter2")
    assert _rows(store) == []


def test_hidden_or_unknown_memory_id_is_dropped_silently(store: MemoryStore) -> None:
    private = store.remember("Dentist visit notes", "fact", "juno", sensitivity="medical")
    store.feedback("right", "ask", memory_id=private, viewer="claude-code", client_id="helper")
    store.feedback("right", "ask", memory_id="no-such-id")
    store.feedback("right", "ask", memory_id=private, viewer="robin")
    assert [r["memory_id"] for r in _rows(store)] == [None, None, private]


def test_feedback_keeps_recall_caches(store: MemoryStore) -> None:
    store.remember("The porch light is on a timer", "fact", "juno")
    gen = store._write_gen
    store.feedback("unclear", "brief")
    assert store._write_gen == gen


def test_calibration_counts_only(store: MemoryStore, capsys) -> None:
    for rating, conf in [("right", "sure"), ("right", "sure"), ("wrong", "sure"), ("unclear", "not sure"), ("right", None)]:
        store.feedback(rating, "ask", confidence=conf, note="private words")
    store.feedback("wrong", "recall", confidence="sure")
    spec = importlib.util.spec_from_file_location("calibration", ROOT / "scripts" / "calibration.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.counts(store.db_path)
    by = {r["confidence"]: r for r in out}
    assert by["sure"] == {"confidence": "sure", "n": 4, "right": 2, "wrong": 2, "unclear": 0, "right_share": 0.5}
    assert by["not sure"]["unclear"] == 1 and by["none given"]["n"] == 1
    assert mod.counts(store.db_path, "ask")[0]["n"] == 3
    assert mod.main(["--db", str(store.db_path), "--json"]) == 0
    printed = capsys.readouterr().out
    assert "private words" not in printed and json.loads(printed)


@pytest.fixture
def mcp(store: MemoryStore, tmp_data: Path):
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47993,
        max_content_bytes=4096, rate_limit_per_minute=1000,
    )
    server = create_mcp_server(settings, store)
    install_policies({"fleet": FLEET_DEFAULT, "helper": HELPER})
    return server


async def test_feedback_tool(mcp, store: MemoryStore) -> None:
    with policy_test_override(HELPER):
        res = await mcp.call_tool("feedback", {"rating": "right", "about": "ask", "confidence": "fairly sure"})
    out = res[1] if isinstance(res, tuple) else res
    assert out == {"ok": True}
    assert _rows(store)[0]["written_by"] == "helper"
