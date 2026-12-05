from __future__ import annotations

import json
from pathlib import Path

import pytest

from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.jsonl_io import ImportFormatError, export_lines, import_lines
from recallkeeper_mcp.store import MemoryStore


def _snap(store: MemoryStore) -> dict[str, list[tuple]]:
    c = store._conn
    return {
        "memories": [tuple(r) for r in c.execute("SELECT * FROM memories ORDER BY id")],
        "links": [tuple(r) for r in c.execute("SELECT * FROM memory_entities ORDER BY memory_id, entity_id")],
        "entities": [
            tuple(r)
            for r in c.execute(
                "SELECT id, name, type, aliases, description FROM entities ORDER BY id"
            )
        ],
    }


def _fresh(tmp_path: Path, name: str) -> MemoryStore:
    return MemoryStore(
        tmp_path / name / "n.db", EmbeddingService(model_name="x", enabled=False, _model=None)
    )


@pytest.fixture
def populated(store: MemoryStore) -> MemoryStore:
    store.add_entity("Zorblax", "thing", ["zorb"], "custom entity")
    old = store.remember("Router is the grey one", "fact", "pike", entities=["zorblax"])
    new = store.supersede(old, "Router is the white one", "pike")
    newer = store.supersede(new, "Router is the black one", "pike")
    gone = store.remember("Wrong thing about the garage", "fact", "pike")
    store.forget(gone, "was wrong", "robin")
    manual = store.remember("The wifi password hint is in the drawer", "fact", "pike")
    store.set_sensitivity(manual, "id", "robin", "manual")
    store.remember("Quiet note about the cat", "fact", "pike", sensitivity="medical")
    store.remember("Moved flats", "event", "pike", event_date="2026-03-04")
    store.remember("Plain note about zorb parts", "rule", "pike", entities=["zorblax"])
    store.remember(
        "Never buy a diesel car", "rule", "robin", provenance="owner_words", source_ref="chat:1"
    )
    store.remember("Jonah has a pediatrician visit", "fact", "juno")
    assert newer
    return store


def test_roundtrip_identical_snapshots(populated: MemoryStore, tmp_path: Path) -> None:
    lines = export_lines(populated)
    other = _fresh(tmp_path, "b")
    try:
        res = import_lines(other, lines)
        assert res.imported == len(lines) and res.skipped_existing == 0
        assert _snap(other) == _snap(populated)
        kinds = {r["requested_kind"] for r in other._conn.execute("SELECT requested_kind FROM memories")}
        assert "rule" in kinds
        rows = other._conn.execute(
            "SELECT sensitivity, sensitivity_source FROM memories WHERE content LIKE 'The wifi%'"
        ).fetchone()
        assert tuple(rows) == ("id", "manual:robin")
        assert other._conn.execute(
            "SELECT sensitivity, sensitivity_source FROM memories WHERE content LIKE 'Quiet note%'"
        ).fetchone()[:] == ("medical", "explicit")
        assert other._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE forgotten_at IS NOT NULL"
        ).fetchone()[0] == 1
        assert other._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE superseded_by IS NOT NULL"
        ).fetchone()[0] == 2
        assert other._conn.execute(
            "SELECT event_date_source FROM memories WHERE content='Moved flats'"
        ).fetchone()[0] == "explicit"
        assert other._conn.execute(
            "SELECT 1 FROM memory_entities WHERE source='manual' AND entity_id='zorblax'"
        ).fetchone()
        assert other._conn.execute(
            "SELECT 1 FROM memory_entities WHERE source='auto'"
        ).fetchone()
        assert other._conn.execute(
            "SELECT 1 FROM memory_entities WHERE source='inherited'"
        ).fetchone()
    finally:
        other.close()


def test_export_orders_targets_first(populated: MemoryStore) -> None:
    seen: set[str] = set()
    for line in export_lines(populated):
        rec = json.loads(line)
        assert rec["export_version"] == 2
        if rec["superseded_by"]:
            assert rec["superseded_by"] in seen
        seen.add(rec["id"])


def test_reimport_is_idempotent(populated: MemoryStore, tmp_path: Path) -> None:
    lines = export_lines(populated)
    other = _fresh(tmp_path, "c")
    try:
        import_lines(other, lines)
        before = _snap(other)
        res = import_lines(other, lines)
        assert res.imported == 0 and res.skipped_existing == len(lines)
        assert _snap(other) == before
    finally:
        other.close()


def test_legacy_chain_restores_without_resurrecting(store: MemoryStore) -> None:
    lines = [
        json.dumps({"id": "a", "content": "Plan A text", "kind": "fact", "source_bot": "pike",
                    "created_at": "2026-01-01T00:00:00+00:00", "superseded_by": "b"}),
        json.dumps({"id": "b", "content": "Plan B text", "kind": "fact", "source_bot": "pike",
                    "created_at": "2026-01-02T00:00:00+00:00", "superseded_by": "c"}),
        json.dumps({"id": "c", "content": "Plan C text", "kind": "fact", "source_bot": "pike",
                    "created_at": "2026-01-03T00:00:00+00:00", "superseded_by": None}),
        json.dumps({"id": "d", "content": "Orphan text", "kind": "fact", "source_bot": "pike",
                    "created_at": "2026-01-04T00:00:00+00:00", "superseded_by": "zzz"}),
    ]
    res = import_lines(store, lines)
    assert res.legacy == 4 and res.tombstoned == 1
    active = [
        r["content"]
        for r in store._conn.execute(
            "SELECT content FROM memories WHERE superseded_by IS NULL AND forgotten_at IS NULL"
        )
    ]
    assert active == ["Plan C text"]
    a = store._conn.execute("SELECT superseded_by FROM memories WHERE content='Plan A text'").fetchone()[0]
    b = store._conn.execute("SELECT id FROM memories WHERE content='Plan B text'").fetchone()[0]
    assert a == b


def test_normal_record_with_medical_text_is_stored_medical(store: MemoryStore) -> None:
    rec = {
        "export_version": 2, "id": "m1", "content": "Jonah takes a new prescription",
        "kind": "fact", "source_bot": "pike", "created_at": "2026-01-01T00:00:00+00:00",
        "sensitivity": "normal", "tags": [], "entities": [],
    }
    import_lines(store, [json.dumps(rec)])
    row = store._conn.execute("SELECT sensitivity FROM memories WHERE id='m1'").fetchone()
    assert row[0] == "medical"
    leg = {"content": "Jonah has an allergy flare", "kind": "fact", "source_bot": "pike"}
    import_lines(store, [json.dumps(leg)])
    assert store._conn.execute(
        "SELECT sensitivity FROM memories WHERE content LIKE 'Jonah has an allergy%'"
    ).fetchone()[0] == "medical"


def test_bad_line_writes_nothing(store: MemoryStore) -> None:
    good = json.dumps({"content": "Fine text here", "kind": "fact", "source_bot": "pike"})
    with pytest.raises(ImportFormatError) as ei:
        import_lines(store, [good, "", "{not json", good])
    assert ei.value.line == 3
    with pytest.raises(ImportFormatError) as ei:
        import_lines(store, [good, json.dumps({"content": "x", "kind": "bogus"})])
    assert ei.value.line == 2
    assert store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0


def test_v2_dangling_successor_is_tombstoned(store: MemoryStore) -> None:
    rec = {
        "export_version": 2, "id": "m1", "content": "Old version text", "kind": "fact",
        "source_bot": "pike", "created_at": "2026-01-01T00:00:00+00:00",
        "superseded_by": "missing", "tags": [], "entities": [],
    }
    res = import_lines(store, [json.dumps(rec)])
    assert res.tombstoned == 1
    row = store._conn.execute("SELECT superseded_by, forgotten_at FROM memories WHERE id='m1'").fetchone()
    assert row[0] is None and row[1]
