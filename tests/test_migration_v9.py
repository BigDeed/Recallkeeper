"""Migration 9 renames the stored "owner said this" provenance value to owner_words.

The old spelling is not written anywhere in the code. The migration recognises it as the one
provenance value that is neither of the two unchanged ones, keeps it in a small table, and
puts it back on rollback. These tests use an invented old spelling.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from recallkeeper_mcp import migrations
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.migrations import applied_versions, rollback_migration
from recallkeeper_mcp.store import MemoryStore

OLD = "sam_words"


def _v8_file_with_old_spelling(db: Path, emb: EmbeddingService) -> dict[str, str]:
    """A populated file as version 8 code left it: no version 9, owner rows in the old spelling."""
    store = MemoryStore(db, emb, allow_create=True)
    try:
        ids = {
            "rule": store.remember(
                "Never send email without asking first", "rule", "robin",
                provenance="owner_words", source_ref="chat:abc123",
            ),
            "note": store.remember("Newsletters get archived", "fact", "claude-code"),
            "imported": store.remember(
                "The router is in the hall closet", "fact", "system", provenance="imported",
                source_ref="file:/notes/home.md",
            ),
        }
        rollback_migration(store._conn, 12)
        rollback_migration(store._conn, 11)
        rollback_migration(store._conn, 10)
        rollback_migration(store._conn, 9)
        with store._write_transaction():
            store._conn.execute(
                "UPDATE memories SET provenance = ? WHERE provenance = 'owner_words'", (OLD,)
            )
    finally:
        store.close()
    return ids


def _provenances(conn) -> dict[str, str]:
    return {r["id"]: r["provenance"] for r in conn.execute("SELECT id, provenance FROM memories")}


def test_up_renames_the_old_spelling_and_down_restores_it(
    tmp_data: Path, disabled_embeddings: EmbeddingService
) -> None:
    db = tmp_data / "v8.db"
    ids = _v8_file_with_old_spelling(db, disabled_embeddings)

    store = MemoryStore(db, disabled_embeddings)
    try:
        conn = store._conn
        assert applied_versions(conn)[-1] == 12
        after_up = _provenances(conn)
        assert after_up[ids["rule"]] == "owner_words"
        assert after_up[ids["note"]] == "bot_inferred"
        assert after_up[ids["imported"]] == "imported"
        assert [r[0] for r in conn.execute("SELECT name FROM legacy_provenance")] == [OLD]
        # The renamed row still governs: it is a rule in the owner's own words.
        rules = store.decisions(viewer="robin")
        assert [r["id"] for r in rules] == [ids["rule"]]
        assert rules[0]["provenance"] == "owner_words"

        rollback_migration(conn, 12)
        rollback_migration(conn, 11)
        rollback_migration(conn, 10)

        rollback_migration(conn, 9)
        assert applied_versions(conn)[-1] == 8
        after_down = _provenances(conn)
        assert after_down[ids["rule"]] == OLD
        assert after_down[ids["note"]] == "bot_inferred"
        assert not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'legacy_provenance'"
        ).fetchone()
    finally:
        store.close()

    again = MemoryStore(db, disabled_embeddings)
    try:
        assert _provenances(again._conn) == after_up
    finally:
        again.close()


def test_a_new_database_has_nothing_to_rename(store: MemoryStore) -> None:
    store.remember("Bins go out on Thursday", "fact", "juno")
    conn = store._conn
    assert conn.execute("SELECT COUNT(*) FROM legacy_provenance").fetchone()[0] == 0
    before = _provenances(conn)
    rollback_migration(conn, 12)
    rollback_migration(conn, 11)
    rollback_migration(conn, 10)
    rollback_migration(conn, 9)
    assert _provenances(conn) == before  # no old spelling was recorded, so nothing is put back


@pytest.mark.parametrize("values", [("sam_words", "pat_words"), ("garbage",)])
def test_up_refuses_to_guess(
    tmp_data: Path, disabled_embeddings: EmbeddingService, values: tuple[str, ...]
) -> None:
    db = tmp_data / "odd.db"
    store = MemoryStore(db, disabled_embeddings, allow_create=True)
    try:
        conn = store._conn
        ids = [store.remember(f"Fact number {i} about the shed", "fact", "juno") for i in range(len(values))]
        rollback_migration(conn, 12)
        rollback_migration(conn, 11)
        rollback_migration(conn, 10)
        rollback_migration(conn, 9)
        with store._write_transaction():
            for memory_id, value in zip(ids, values):
                conn.execute("UPDATE memories SET provenance = ? WHERE id = ?", (value, memory_id))
        before = _provenances(conn)
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(RuntimeError, match="will not guess"):
            migrations._m9_up(conn)
        conn.rollback()
        assert _provenances(conn) == before
        assert applied_versions(conn)[-1] == 8
    finally:
        store.close()
