"""One malformed inbox item or a locked database must not break ingest."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from recallkeeper_mcp import ingest as ingest_mod
from recallkeeper_mcp.client_policy import FLEET_DEFAULT
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.ingest import ingest_inbox, parse_jsonl
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore


def item(text: str, ref: str, **kw) -> dict:
    return {"content": text, "source_ref": ref, "source_bot": "abacus", **kw}


def count(store: MemoryStore, table: str = "memories") -> int:
    return store._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_parse_jsonl_names_real_line_number() -> None:
    with pytest.raises(ValueError, match="line 3"):
        parse_jsonl('{"content": "a"}\n\n[1, 2]\n')
    with pytest.raises(ValueError, match="line 2"):
        parse_jsonl('{"content": "a"}\n{nope\n')


def test_bad_inbox_files_do_not_block_good_one(store: MemoryStore, tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    bad = {
        "a_array.jsonl": "[1,2]\n",
        "b_tags.jsonl": json.dumps(item("x one", "r:1", tags=5)) + "\n",
        "c_created_int.jsonl": json.dumps(item("x two", "r:2", created_at=5)) + "\n",
        "d_created_text.jsonl": json.dumps(item("x three", "r:3", created_at="last tuesday")) + "\n",
        "e_subject.jsonl": json.dumps(item("x four", "r:4", subject=5)) + "\n",
    }
    for name, text in bad.items():
        (inbox / name).write_text(text, encoding="utf-8")
    (inbox / "z_good.jsonl").write_text(json.dumps(item("Good item", "r:good")) + "\n", encoding="utf-8")
    summary = ingest_inbox(store, inbox)
    assert summary["files"] == 6 and summary["imported"] == 1
    assert count(store) == 1
    # Every bad file ends in rejected/ with an .err: a file whose items all fail is rejected whole.
    rejected = {p.name.split(".")[0] for p in (inbox / "rejected").glob("*.err")}
    assert rejected == {"a_array", "b_tags", "c_created_int", "d_created_text", "e_subject"}
    assert len(summary["item_errors"]) == 4
    assert len(list((inbox / "rejected").glob("*.items.jsonl"))) == 4
    assert [p for p in inbox.iterdir() if p.is_file()] == []
    assert any(p.name.startswith("z_good") for p in (inbox / "processed").iterdir())


async def test_mcp_batch_with_bad_middle_item(store: MemoryStore, tmp_data: Path) -> None:
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47996,
        max_content_bytes=65536, rate_limit_per_minute=1000,
    )
    mcp = create_mcp_server(settings, store)
    items = [item("First good", "m:1"), item("Bad", "m:2", tags=5), item("Third good", "m:3")]
    with policy_test_override(FLEET_DEFAULT):
        res = await mcp.call_tool("ingest", {"items": items})
    data = res[1] if isinstance(res, tuple) else res
    assert data["imported"] == 2 and data["error"] == 1
    assert [r["outcome"] for r in data["results"]] == ["imported", "error", "imported"]
    assert "tags" in data["results"][1]["error"]
    assert count(store) == 2


def test_log_failure_rolls_back_memory_and_rerun_imports_once(
    store: MemoryStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "abacus.jsonl").write_text(json.dumps(item("Locked item", "l:1")) + "\n", encoding="utf-8")

    def locked(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ingest_mod, "_log", locked)
    summary = ingest_inbox(store, inbox)
    assert summary["item_errors"][0]["retryable"] is True
    assert count(store) == 0 and count(store, "ingest_log") == 0
    assert store._conn.in_transaction is False
    assert (inbox / "abacus.jsonl").exists()

    monkeypatch.undo()
    again = ingest_inbox(store, inbox)
    assert again["imported"] == 1 and count(store) == 1 and count(store, "ingest_log") == 1
    assert not (inbox / "abacus.jsonl").exists()
    third = ingest_inbox(store, inbox)
    assert third["files"] == 0 and count(store) == 1


def _inbox_file(tmp_path: Path, name: str, items: list[dict]) -> Path:
    inbox = tmp_path / "inbox"
    inbox.mkdir(exist_ok=True)
    (inbox / name).write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    return inbox


def test_transient_item_error_keeps_file_and_reruns(
    store: MemoryStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inbox = _inbox_file(tmp_path, "abacus.jsonl", [item("Flaky one", "t:1"), item("Fine two", "t:2")])
    real = ingest_mod.find_near_duplicate
    calls = {"n": 0}

    def flaky(st, content, viewer, client_id, **kwargs):
        calls["n"] += 1
        if "Flaky" in content and calls["n"] == 1:
            raise MemoryError("cannot allocate")
        return real(st, content, viewer, client_id, **kwargs)

    monkeypatch.setattr(ingest_mod, "find_near_duplicate", flaky)
    first = ingest_inbox(store, inbox)
    assert first["item_errors"][0]["retryable"] is True
    assert (inbox / "abacus.jsonl").exists() and count(store) == 1
    second = ingest_inbox(store, inbox)
    assert count(store) == 2 and second["skipped"] == 1
    assert not (inbox / "abacus.jsonl").exists()


def test_permanent_item_errors_written_beside_processed_file(store: MemoryStore, tmp_path: Path) -> None:
    inbox = _inbox_file(tmp_path, "abacus.jsonl", [item("Good", "p:1"), item("Bad", "p:2", tags=5)])
    summary = ingest_inbox(store, inbox)
    assert summary["imported"] == 1
    assert any(p.name.startswith("abacus") for p in (inbox / "processed").iterdir())
    lines = next((inbox / "rejected").glob("*.items.jsonl")).read_text().splitlines()
    rec = json.loads(lines[0])
    assert rec["index"] == 1 and "tags" in rec["error"] and rec["item"]["source_ref"] == "p:2"
    assert next((inbox / "rejected").glob("*.err")).exists()


def test_concurrent_duplicate_is_logged_as_duplicate(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = {}

    def racing(st, content, viewer, client_id, **kwargs):
        other["id"] = st.remember(content, "fact", "abacus")
        return None

    monkeypatch.setattr(ingest_mod, "find_near_duplicate", racing)
    res = ingest_mod.ingest_items(store, [item("Race text", "d:1")])
    assert res["duplicate"] == 1 and res["imported"] == 0
    assert res["results"][0]["id"] == other["id"]
    row = store._conn.execute("SELECT outcome, memory_id FROM ingest_log").fetchone()
    assert (row["outcome"], row["memory_id"]) == ("duplicate", other["id"])
    assert count(store) == 1


def test_file_over_max_batch_is_processed_in_chunks(store: MemoryStore, tmp_path: Path) -> None:
    n = ingest_mod.MAX_BATCH + 5
    inbox = _inbox_file(tmp_path, "abacus.jsonl", [item(f"Bulk {i}", f"b:{i}") for i in range(n)])
    summary = ingest_inbox(store, inbox)
    assert summary["imported"] == n and count(store) == n and summary["errors"] == 0
    assert any(p.name.startswith("abacus") for p in (inbox / "processed").iterdir())
