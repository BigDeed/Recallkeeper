from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.ingest import (
    MAX_BATCH,
    bot_from_filename,
    ingest_inbox,
    parse_markdown,
    ref_hash,
)
from recallkeeper_mcp.jsonl_io import import_lines
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore
from tests.test_audit import BowEmbeddings


@pytest.fixture
def bow_store(tmp_path: Path) -> MemoryStore:
    mem = MemoryStore(tmp_path / "ing.db", BowEmbeddings(model_name="bow", enabled=True, _model=None))
    yield mem
    mem.close()


def count(store: MemoryStore) -> int:
    return store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]


def item(text: str, ref: str, bot: str = "abacus", **kw) -> dict:
    return {"content": text, "source_ref": ref, "source_bot": bot, **kw}


def test_bot_items_come_in_as_notes(store: MemoryStore) -> None:
    res = store.ingest([item("Abacus says the HOA is paid monthly", "j:1", kind="decision")])
    assert res["imported"] == 1
    mid = res["results"][0]["id"]
    row = store._conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()
    assert (row["kind"], row["note"], row["provenance"]) == ("fact", 1, "bot_inferred")
    assert row["source_ref"] == "j:1"
    assert "ingested" in json.loads(row["tags"])
    assert store.decisions() == []


def test_owner_words_with_source_ref_keeps_kind(store: MemoryStore) -> None:
    res = store.ingest(
        [item("Never autopay anything", "chat:t9u", kind="rule", provenance="owner_words")]
    )
    assert res["results"][0]["kind"] == "rule"
    assert [d["content"] for d in store.decisions()] == ["Never autopay anything"]


def test_item_errors_do_not_stop_the_batch(store: MemoryStore) -> None:
    res = store.ingest(
        [
            {"content": "No ref here", "source_bot": "juno"},
            item("Unknown bot", "j:2", bot="mystery"),
            item("   ", "j:3"),
            item("A good one", "j:4"),
        ]
    )
    assert (res["imported"], res["error"]) == (1, 3)
    errs = [r["error"] for r in res["results"] if r["outcome"] == "error"]
    assert any("source_ref is required" in e for e in errs)
    assert any("Valid ids" in e for e in errs)
    assert count(store) == 1


def test_default_bot_for_batch(store: MemoryStore) -> None:
    res = store.ingest([{"content": "From the batch bot", "source_ref": "j:5"}], default_bot="Juno")
    assert res["imported"] == 1
    assert store.stats()["by_bot"] == {"juno": 1}


def test_idempotent_by_source_ref_hash(store: MemoryStore) -> None:
    batch = [item("Amos likes mild spice", "j:6")]
    first = store.ingest(batch)
    again = store.ingest(batch)
    assert first["imported"] == 1
    assert again["imported"] == 0 and again["already_ingested"] == 1
    assert again["results"][0]["id"] == first["results"][0]["id"]
    assert count(store) == 1
    assert store.stats()["ingested"] == {"imported": 1}
    assert ref_hash("j:6", "Amos likes mild spice") != ref_hash("j:7", "Amos likes mild spice")


def test_same_text_new_ref_is_exact_duplicate(store: MemoryStore) -> None:
    store.ingest([item("Juno calendars bills", "j:8")])
    res = store.ingest([item("juno calendars bills", "j:9")])
    assert res["duplicate"] == 1 and res["imported"] == 0
    assert count(store) == 1


def test_near_duplicate_skipped(bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("recallkeeper_mcp.ingest.NEAR_DUPLICATE_COSINE", 0.85)
    bow_store.remember("The HOA bill is paid every month by Abacus from the Maple account", "fact", "abacus")
    res = bow_store.ingest(
        [item("The HOA bill is paid every month by Abacus from the Maple account today", "j:10")]
    )
    assert res["near_duplicate"] == 1 and res["imported"] == 0
    assert res["results"][0]["similarity"] >= 0.85
    res2 = bow_store.ingest([item("Remy turns two on November fourteenth", "j:11")])
    assert res2["imported"] == 1


def test_edited_content_same_ref_imports_again(store: MemoryStore) -> None:
    store.ingest([item("Journal line v1", "j:12")])
    res = store.ingest([item("Journal line v2 with new facts", "j:12")])
    assert res["imported"] == 1
    assert count(store) == 2


def test_dry_run_writes_nothing(store: MemoryStore) -> None:
    res = store.ingest([item("Dry run item", "j:13")], dry_run=True)
    assert res["imported"] == 1 and res["dry_run"] is True
    assert res["results"][0]["outcome"] == "would_import"
    assert count(store) == 0
    assert store._conn.execute("SELECT COUNT(*) FROM ingest_log").fetchone()[0] == 0


def test_batch_limit(store: MemoryStore) -> None:
    with pytest.raises(ValueError, match="Batch too large"):
        store.ingest([item(f"x{i}", f"r{i}") for i in range(MAX_BATCH + 1)])


def test_parse_markdown_cues() -> None:
    text = "# Notes\n- Robin decided to skip the lawn service\n- Weather was nice\n* Always text first\nplain\n"
    got = parse_markdown(text, "file:juno.md")
    assert [g["source_ref"] for g in got] == ["file:juno.md#L2", "file:juno.md#L4"]
    assert len(parse_markdown(text, "file:juno.md", only_decisions=False)) == 3


def test_bot_from_filename() -> None:
    assert bot_from_filename(Path("juno__journal.md")) == "juno"
    assert bot_from_filename(Path("Quartermaster.md")) == "quartermaster"
    assert bot_from_filename(Path("dr-sprocket.jsonl")) == "dr-sprocket"
    assert bot_from_filename(Path("mystery.md")) is None


def test_inbox_pipeline(store: MemoryStore, tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "juno__notes.md").write_text(
        "- Robin decided to register Iris at Oakbank\n- idle chatter\n", encoding="utf-8"
    )
    (inbox / "abacus.jsonl").write_text(
        json.dumps(item("Abacus paid FCWS water", "abacus:1", bot="abacus")) + "\n", encoding="utf-8"
    )
    (inbox / "mystery__x.md").write_text("- Always do the thing\n", encoding="utf-8")
    (inbox / "broken.jsonl").write_text("{not json\n", encoding="utf-8")
    summary = ingest_inbox(store, inbox)
    assert summary["files"] == 4 and summary["imported"] == 2 and summary["errors"] == 2
    assert sorted(p.name.split(".")[0] for p in (inbox / "processed").iterdir()) == ["abacus", "juno__notes"]
    assert len(list((inbox / "rejected").glob("*.err"))) == 2
    assert [p for p in inbox.iterdir() if p.is_file()] == []
    assert count(store) == 2

    # Dropping the same file again changes nothing.
    (inbox / "juno__notes.md").write_text(
        "- Robin decided to register Iris at Oakbank\n- idle chatter\n", encoding="utf-8"
    )
    again = ingest_inbox(store, inbox)
    assert again["imported"] == 0 and again["skipped"] == 1
    assert count(store) == 2


def test_inbox_dry_run_leaves_files(store: MemoryStore, tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "juno.md").write_text("- Always text first\n", encoding="utf-8")
    summary = ingest_inbox(store, inbox, dry_run=True)
    assert summary["imported"] == 1
    assert (inbox / "juno.md").exists() and count(store) == 0


def test_cli_ingest_inbox(tmp_data: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from recallkeeper_mcp import cli

    monkeypatch.setattr(
        cli.EmbeddingService, "create",
        classmethod(lambda cls: cls(model_name="x", enabled=False)),
    )
    inbox = tmp_data / "inbox"
    inbox.mkdir()
    (inbox / "otto__j.md").write_text("- Otto decided to send the draft Friday\n", encoding="utf-8")
    assert cli.cmd_ingest_inbox(argparse.Namespace(dir=None, dry_run=False)) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["imported"] == 1
    assert (inbox / "processed").is_dir()


async def test_ingest_tool_over_mcp(store: MemoryStore, tmp_data: Path) -> None:
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47997,
        max_content_bytes=65536, rate_limit_per_minute=1000,
    )
    mcp = create_mcp_server(settings, store)
    with policy_test_override(FLEET_DEFAULT):
        res = await mcp.call_tool(
            "ingest",
            {"items": [item("Tool path item", "tool:1")], "dry_run": False},
        )
        data = res[1] if isinstance(res, tuple) else res
        assert data["imported"] == 1
        again = await mcp.call_tool("ingest", {"items": [item("Tool path item", "tool:1")]})
    data2 = again[1] if isinstance(again, tuple) else again
    assert data2["already_ingested"] == 1


class _CountingBow(BowEmbeddings):
    """BowEmbeddings that counts embed() calls. embed_one goes through embed."""

    def __init__(self) -> None:
        super().__init__(model_name="bow", enabled=True, _model=None)
        self.calls = 0

    def embed(self, texts: list[str]):
        self.calls += 1
        return super().embed(texts)


def test_each_imported_item_is_embedded_once(tmp_path: Path) -> None:
    emb = _CountingBow()
    mem = MemoryStore(tmp_path / "once.db", emb)
    try:
        batch = [
            item("Abacus paid the water bill on Tuesday", "e:1"),
            item("Iris prefers the blue cup at breakfast", "e:2"),
            item("The garage code stays in the lockbox", "e:3"),
        ]
        res = mem.ingest(batch)
        assert res["imported"] == 3
        assert [r["outcome"] for r in res["results"]] == ["imported", "imported", "imported"]
        assert emb.calls == len(batch)
    finally:
        mem.close()


def test_near_duplicate_matches_earlier_item_in_the_same_batch(
    bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("recallkeeper_mcp.ingest.NEAR_DUPLICATE_COSINE", 0.85)
    first = "The HOA bill is paid every month by Abacus from the Maple account"
    second = "The HOA bill is paid every month by Abacus from the Maple account today"
    res = bow_store.ingest([item(first, "b:1"), item(second, "b:2")])
    assert res["results"][0]["outcome"] == "imported"
    assert res["results"][1]["outcome"] == "near_duplicate"
    assert res["results"][1]["id"] == res["results"][0]["id"]
    assert res["imported"] == 1 and res["near_duplicate"] == 1


def test_jsonl_v2_import_vectors_are_visible_to_neighbors(bow_store: MemoryStore) -> None:
    content = "The garage door opener battery is in the kitchen drawer"
    rec = {
        "export_version": 2,
        "id": "mem-jsonl-vec",
        "content": content,
        "kind": "fact",
        "source_bot": "abacus",
        "created_at": "2026-06-01T00:00:00+00:00",
        "tags": [],
        "entities": [],
    }
    imported = import_lines(bow_store, [json.dumps(rec)])
    assert imported.imported == 1
    hits = bow_store.vector_neighbors(
        bow_store.embeddings.embed_one(content), k=1, viewer=None, client_id="fleet"
    )
    assert hits[0][0] == "mem-jsonl-vec"
    assert hits[0][1] > 0.99


def test_ingest_log_rolls_back(store: MemoryStore) -> None:
    from recallkeeper_mcp.migrations import applied_versions, rollback_migration

    for version in sorted(applied_versions(store._conn), reverse=True):
        if version < 5:
            break
        rollback_migration(store._conn, version)
    names = {r[0] for r in store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "ingest_log" not in names
