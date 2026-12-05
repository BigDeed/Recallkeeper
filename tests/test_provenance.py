from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.provenance import backfill_provenance, decide_kind, quotes_owner
from recallkeeper_mcp.store import MemoryStore
from tests.test_bots import _legacy_db


def row(store: MemoryStore, mid: str) -> sqlite3.Row:
    return store._conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()


def test_default_provenance_is_bot_inferred(store: MemoryStore) -> None:
    out = store.remember_detailed("Juno prefers morning reminders", "preference", "juno")
    assert out["provenance"] == "bot_inferred"
    assert out["kind"] == "preference" and out["downgraded_from"] is None


def test_owner_defaults_to_owner_words(store: MemoryStore) -> None:
    out = store.remember_detailed("No more late fees", "rule", "robin", source_ref="chat:abc")
    assert out["provenance"] == "owner_words" and out["kind"] == "rule"
    assert out["warnings"] == []


@pytest.mark.parametrize("kind", ["rule", "decision"])
def test_bot_rule_or_decision_is_downgraded_to_note(store: MemoryStore, kind: str) -> None:
    out = store.remember_detailed("Always pay on the 1st", kind, "abacus")
    assert out["kind"] == "note" and out["downgraded_from"] == kind
    assert out["warnings"] and "owner_words" in out["warnings"][0]
    r = row(store, out["id"])
    assert (r["kind"], r["note"], r["requested_kind"]) == ("fact", 1, kind)
    assert store.decisions() == []
    assert store.recall("pay on the 1st")[0]["kind"] == "note"


def test_imported_rule_is_also_downgraded(store: MemoryStore) -> None:
    out = store.remember_detailed("Seed rule", "rule", "system", provenance="imported")
    assert out["kind"] == "note"


def test_owner_words_rule_allowed_and_listed(store: MemoryStore) -> None:
    out = store.remember_detailed(
        "Never autopay anything", "rule", "abacus", provenance="owner_words", source_ref="chat:t1u"
    )
    assert out["kind"] == "rule"
    d = store.decisions()
    assert [x["id"] for x in d] == [out["id"]]
    assert d[0]["provenance"] == "owner_words" and d[0]["source_ref"] == "chat:t1u"


def test_owner_words_without_source_ref_warns_but_stores(store: MemoryStore) -> None:
    out = store.remember_detailed("Robin said hi", "fact", "juno", provenance="owner_words")
    assert out["provenance"] == "owner_words"
    assert out["warnings"] and "source_ref" in out["warnings"][0]


def test_invalid_provenance_rejected(store: MemoryStore) -> None:
    with pytest.raises(ValueError, match="Invalid provenance"):
        store.remember("x y z", "fact", "juno", provenance="vibes")
    with pytest.raises(ValueError, match="Invalid kind"):
        store.remember("x y z", "idea", "juno")


def test_explicit_note_kind_and_filters(store: MemoryStore) -> None:
    n = store.remember("Maybe Tessa likes tulips", "note", "juno")
    f = store.remember("Tessa's email is on file", "fact", "juno")
    notes = store.recall("Tessa", kind="note")
    facts = store.recall("Tessa", kind="fact")
    assert [x["id"] for x in notes] == [n]
    assert [x["id"] for x in facts] == [f]
    assert store.stats()["by_kind"] == {"note": 1, "fact": 1}


def test_note_upgraded_when_owner_words_arrive(store: MemoryStore) -> None:
    first = store.remember_detailed("Pay HOA by the 5th", "rule", "juno")
    assert first["kind"] == "note"
    second = store.remember_detailed(
        "pay hoa by the 5th", "rule", "juno", provenance="owner_words", source_ref="chat:x"
    )
    assert second["id"] != first["id"] and second["kind"] == "rule"
    assert row(store, first["id"])["superseded_by"] == second["id"]
    assert [d["id"] for d in store.decisions()] == [second["id"]]


def test_duplicate_note_returns_existing(store: MemoryStore) -> None:
    a = store.remember_detailed("Same text here", "rule", "juno")
    b = store.remember_detailed("same text here", "rule", "juno")
    assert b["id"] == a["id"] and b["duplicate"] is True


def test_supersede_keeps_rule_only_with_owner_words(store: MemoryStore) -> None:
    old = store.remember("Rule v1", "rule", "robin", source_ref="chat:1")
    by_bot = store.supersede_detailed(old, "Rule v2 by bot", "juno")
    assert by_bot["kind"] == "note" and by_bot["downgraded_from"] == "rule"
    by_owner = store.supersede_detailed(
        by_bot["id"], "Rule v3 from Robin", "juno", kind="rule", provenance="owner_words",
        source_ref="chat:2",
    )
    assert by_owner["kind"] == "rule"


def test_only_owner_words_filter(store: MemoryStore) -> None:
    store.remember("Robin rule A", "rule", "abacus", provenance="owner_words", source_ref="c")
    store.import_jsonl_line({"content": "Old rule B", "kind": "rule", "source_bot": "otto"})
    assert len(store.decisions()) == 2
    only = store.decisions(only_owner_words=True)
    assert [d["content"] for d in only] == ["Robin rule A"]


def test_admin_import_keeps_kind_and_roundtrips_notes(store: MemoryStore, tmp_path: Path) -> None:
    store.remember("A noted thing", "rule", "juno")
    store.remember("A robin rule", "rule", "robin", source_ref="chat:9")
    lines = store.export_jsonl()
    other = MemoryStore(tmp_path / "o.db", EmbeddingService(model_name="x", enabled=False))
    try:
        for line in lines:
            other.import_jsonl_line(json.loads(line))
        kinds = {
            r["content"]: (r["kind"], r["note"], r["provenance"])
            for r in other._conn.execute("SELECT content, kind, note, provenance FROM memories")
        }
        assert kinds["A noted thing"] == ("fact", 1, "bot_inferred")
        assert kinds["A robin rule"] == ("rule", 0, "owner_words")
    finally:
        other.close()


@pytest.mark.parametrize(
    "text",
    [
        "Tessa Marlow email: x@y.com (Robin confirmed 2026-10-06).",
        "Robin rule (2026-10-30): no bot pays any bill unless Robin asks.",
        "Robin 11/5 morning brief: approved Fern Place HOA $56 payment only.",
        "On 2026-11-05, Robin explicitly answered yes to enabling remote climate.",
        "LANTERN iOS design rules (Robin, 2026-11-06): chat is the design system.",
        "Fleet quiet mode is OFF as of 2026-10-27 (Robin).",
        "Robin (2026-11-05 t526u): 'Let's fix it' for the connector.",
        "Robin chose: 'Use a Tailscale address for the house when away'.",
        "Robin signs outside emails as Milo Marlow, not Miles.",
    ],
)
def test_quotes_owner_true(text: str) -> None:
    assert quotes_owner(text)


@pytest.mark.parametrize(
    "text",
    [
        "Never use em dashes in anything sent to anyone.",
        "Robin mobile phone: (941) 555-0117.",
        "Outlook forwards new bill notices to Juno.",
        "Milo and Tessa's baby was born.",
        "Bills-to-Juno cutoff: 2026-11-04T14:43:00Z. Next run checks mail after this.",
    ],
)
def test_quotes_owner_false(text: str) -> None:
    assert not quotes_owner(text)


def test_backfill_rules() -> None:
    assert backfill_provenance("Seed fact", ["seed-2026-11-03"]) == (
        "imported", "seed:seed-2026-11-03")
    assert backfill_provenance("Robin rule (2026-09-14): do x", ["seed-2026-11-03"]) == (
        "owner_words", "seed:seed-2026-11-03")
    assert backfill_provenance("A bot summary", []) == ("bot_inferred", None)


def test_decide_kind_matrix() -> None:
    assert decide_kind("rule", None, None, "robin").effective_kind == "rule"
    assert decide_kind("rule", None, None, "juno").effective_kind == "note"
    assert decide_kind("rule", None, None, "juno", enforce=False).effective_kind == "rule"
    assert decide_kind("fact", None, None, "juno").effective_kind == "fact"
    assert decide_kind("event", "imported", None, "system").effective_kind == "event"


def test_migration_backfills_legacy_rows(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    _legacy_db(db)
    con = sqlite3.connect(db)
    con.execute(
        "UPDATE memories SET content = 'Robin rule (2026-09-14): use html', "
        "tags = '[\"seed-2026-11-03\"]' WHERE id = 'a'"
    )
    con.execute("UPDATE memories SET tags = '[\"seed-2026-11-03\"]' WHERE id = 'b'")
    con.commit()
    con.close()
    store = MemoryStore(db, EmbeddingService(model_name="x", enabled=False))
    try:
        got = {
            r["id"]: (r["provenance"], r["source_ref"])
            for r in store._conn.execute("SELECT id, provenance, source_ref FROM memories")
        }
        assert got["a"] == ("owner_words", "seed:seed-2026-11-03")
        assert got["b"] == ("imported", "seed:seed-2026-11-03")
        assert got["c"] == ("bot_inferred", None)
        assert store._conn.execute("SELECT SUM(note) FROM memories").fetchone()[0] == 0
    finally:
        store.close()
