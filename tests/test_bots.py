from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from recallkeeper_mcp.bots import REGISTRY, canonical_bot, require_bot, valid_ids
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.migrations import applied_versions, rollback_migration
from recallkeeper_mcp.store import MemoryStore

LEGACY_SCHEMA = """
CREATE TABLE memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('fact','decision','preference','rule','event')),
    source_bot TEXT NOT NULL,
    subject TEXT,
    tags TEXT NOT NULL DEFAULT '[]',
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    superseded_by TEXT REFERENCES memories(id),
    forgotten_at TEXT,
    forget_reason TEXT,
    forget_source_bot TEXT
);
"""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("curator", "the-curator"),
        ("The Curator", "the-curator"),
        ("the-curator", "the-curator"),
        ("  THE   CURATOR ", "the-curator"),
        ("dr sprocket", "dr-sprocket"),
        ("dr-sprocket", "dr-sprocket"),
        ("Dr. Sprocket", "dr-sprocket"),
        ("Outlook", "outlook"),
        ("outlook", "outlook"),
        ("quartermaster", "quartermaster"),
        ("Quartermaster", "quartermaster"),
        ("Quartermaster \u00b7 Ops lead", "quartermaster"),
        ("Mr. Almanac", "mr-almanac"),
        ("Agent Zero", "agent-zero"),
        ("Pathfinder Navigator", "pathfinder-navigator"),
        ("Dealmaker", "dealmaker"),
        ("Wrench", "wrench"),
        ("curator-smoke", "the-curator"),
        ("import", "system"),
        ("Robin", "robin"),
        ("Claude Code", "claude-code"),
        ("claude-code", "claude-code"),
    ],
)
def test_alias_normalization(raw: str, expected: str) -> None:
    assert canonical_bot(raw) == expected
    assert require_bot(raw) == expected


def test_registry_has_whole_fleet() -> None:
    for slug in (
        "the-curator", "dr-sprocket", "outlook", "quartermaster", "recallkeeper", "juno", "abacus",
        "bram", "wrench", "otto", "spade", "pike", "mr-almanac", "mr-q", "forager",
        "the-steward", "switchboard", "pathfinder-navigator", "amos", "dealmaker",
        "agent-zero", "bug-report", "robin", "claude-code",
    ):
        assert slug in REGISTRY
    assert valid_ids() == sorted(REGISTRY)


def test_unknown_bot_rejected_with_valid_list() -> None:
    with pytest.raises(ValueError) as exc:
        require_bot("health-bot")
    msg = str(exc.value)
    assert "health-bot" in msg
    assert "the-curator" in msg and "quartermaster" in msg
    assert "\u2014" not in msg


def test_remember_normalizes_and_keeps_raw(store: MemoryStore) -> None:
    mid = store.remember("Normalize me please", "fact", "The Curator")
    row = store._conn.execute(
        "SELECT source_bot, source_bot_raw FROM memories WHERE id = ?", (mid,)
    ).fetchone()
    assert row["source_bot"] == "the-curator"
    assert row["source_bot_raw"] == "The Curator"


def test_remember_rejects_unknown_bot(store: MemoryStore) -> None:
    with pytest.raises(ValueError, match="Valid ids"):
        store.remember("No such bot wrote this", "fact", "mystery-bot")
    assert store.stats()["by_bot"] == {}


def test_forget_and_supersede_validate_bot(store: MemoryStore) -> None:
    mid = store.remember("Original", "fact", "juno")
    with pytest.raises(ValueError, match="Valid ids"):
        store.forget(mid, "nope", "mystery-bot")
    with pytest.raises(ValueError, match="Valid ids"):
        store.supersede(mid, "Changed", "mystery-bot")
    store.forget(mid, "cleanup", "Quartermaster")
    row = store._conn.execute(
        "SELECT forget_source_bot, forget_source_bot_raw FROM memories WHERE id = ?", (mid,)
    ).fetchone()
    assert (row[0], row[1]) == ("quartermaster", "Quartermaster")


def _legacy_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.executescript(LEGACY_SCHEMA)
    rows = [
        ("a", "A", "curator"),
        ("b", "B", "The Curator"),
        ("c", "C", "Outlook"),
        ("d", "D", "outlook"),
        ("e", "E", "dr sprocket"),
        ("f", "F", "Quartermaster \u00b7 Ops lead"),
        ("g", "G", "totally-unknown"),
    ]
    for mid, content, bot in rows:
        con.execute(
            "INSERT INTO memories (id, content, kind, source_bot, tags, content_hash, created_at, "
            "forget_source_bot) VALUES (?, ?, 'fact', ?, '[]', ?, '2026-01-01', ?)",
            (mid, content, bot, mid, "Wrench" if mid == "a" else None),
        )
    con.commit()
    con.close()


def test_migration_on_legacy_db_is_reversible(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    _legacy_db(db)
    store = MemoryStore(db, EmbeddingService(model_name="x", enabled=False))
    try:
        got = {r["id"]: (r["source_bot"], r["source_bot_raw"]) for r in store._conn.execute(
            "SELECT id, source_bot, source_bot_raw FROM memories")}
        assert got["a"] == ("the-curator", "curator")
        assert got["b"] == ("the-curator", "The Curator")
        assert got["c"] == ("outlook", "Outlook")
        assert got["d"] == ("outlook", "outlook")
        assert got["e"] == ("dr-sprocket", "dr sprocket")
        assert got["f"] == ("quartermaster", "Quartermaster \u00b7 Ops lead")
        assert got["g"] == ("totally-unknown", "totally-unknown")
        assert store._conn.execute(
            "SELECT forget_source_bot FROM memories WHERE id='a'").fetchone()[0] == "wrench"
        assert 1 in applied_versions(store._conn)
        assert list((tmp_path / "backups").glob("pre-migration-*-v1.db"))
        assert store.stats()["by_bot"]["the-curator"] == 2

        for version in sorted(applied_versions(store._conn), reverse=True):
            rollback_migration(store._conn, version)
        assert applied_versions(store._conn) == []
        assert store._conn.execute(
            "SELECT source_bot FROM memories WHERE id='a'").fetchone()[0] == "curator"
    finally:
        store.close()


def test_migration_down_restores_raw(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    _legacy_db(db)
    store = MemoryStore(db, EmbeddingService(model_name="x", enabled=False))
    try:
        from recallkeeper_mcp import migrations

        down_1 = [m for m in migrations.MIGRATIONS if m[0] == 1][0][3]
        down_1(store._conn)
        store._conn.commit()
        got = {r["id"]: r["source_bot"] for r in store._conn.execute(
            "SELECT id, source_bot FROM memories")}
        assert got["a"] == "curator"
        assert got["f"] == "Quartermaster \u00b7 Ops lead"
        assert store._conn.execute(
            "SELECT forget_source_bot FROM memories WHERE id='a'").fetchone()[0] == "Wrench"
    finally:
        store.close()


def test_migration_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    _legacy_db(db)
    for _ in range(2):
        store = MemoryStore(db, EmbeddingService(model_name="x", enabled=False))
        assert store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 7
        store.close()
