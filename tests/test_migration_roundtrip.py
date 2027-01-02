from __future__ import annotations

import os
import stat
from pathlib import Path

from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.migrations import applied_versions, rollback_migration
from recallkeeper_mcp.store import MemoryStore


def _snapshot(conn) -> list[tuple]:
    """All columns of memories. One label is normalised: migration 7 relabels a computed
    class 'auto' as 'auto_backfill' on re-apply (the class value itself is compared)."""
    cur = conn.execute("SELECT * FROM memories ORDER BY id")
    rows = []
    for r in cur.fetchall():
        d = dict(r)
        # Values only v8 code writes (who wrote a row, which summary folded it) are dropped by
        # m8's down by design (see test_migration_v8.py).
        for col in ("hidden_by", "written_by", "forget_written_by"):
            d.pop(col, None)
        if d.get("sensitivity_source") in ("auto", "auto_backfill"):
            d["sensitivity_source"] = "auto*"
        rows.append(tuple(d.values()))
    return rows


def _seed(store: MemoryStore) -> dict[str, str]:
    ids = {
        "owner_rule": store.remember(
            "Never send email without asking first", "rule", "robin",
            provenance="owner_words", source_ref="chat:abc123",
        ),
        "bot_rule": store.remember(
            "Always archive newsletters", "rule", "claude-code", provenance="bot_inferred"
        ),
        "imported": store.remember(
            "The router is in the hall closet", "fact", "system",
            provenance="imported", source_ref="file:/notes/home.md",
        ),
        "sens": store.remember(
            "Dentist appointment notes", "fact", "claude-code", sensitivity="medical"
        ),
        "dated": store.remember(
            "Moved to the new house", "event", "claude-code", event_date="2026-03-02"
        ),
    }
    return ids


def _rollback_to(conn, target: int) -> None:
    for v in sorted(applied_versions(conn), reverse=True):
        if v <= target:
            break
        rollback_migration(conn, v)


def test_roundtrip_7_to_3_and_back_is_lossless(
    tmp_data: Path, disabled_embeddings: EmbeddingService
) -> None:
    db = tmp_data / "rt.db"
    store = MemoryStore(db, disabled_embeddings)
    ids = _seed(store)
    row = store._conn.execute(
        "SELECT note, requested_kind FROM memories WHERE id = ?", (ids["bot_rule"],)
    ).fetchone()
    assert row["note"] == 1 and row["requested_kind"] == "rule"
    before = _snapshot(store._conn)
    owner_before = [d["id"] for d in store.decisions(only_owner_words=True)]
    assert ids["owner_rule"] in owner_before

    _rollback_to(store._conn, 2)
    assert applied_versions(store._conn) == [1, 2]
    store.close()

    reopened = MemoryStore(db, disabled_embeddings)
    try:
        assert applied_versions(reopened._conn) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        assert _snapshot(reopened._conn) == before
        assert [d["id"] for d in reopened.decisions(only_owner_words=True)] == owner_before
        assert ids["bot_rule"] not in [d["id"] for d in reopened.decisions()]
    finally:
        reopened.close()


def test_default_only_row_added_at_v2_is_backfilled(
    tmp_data: Path, disabled_embeddings: EmbeddingService
) -> None:
    db = tmp_data / "rt2.db"
    store = MemoryStore(db, disabled_embeddings)
    ids = _seed(store)
    _rollback_to(store._conn, 2)
    store._conn.execute(
        "INSERT INTO memories (id, content, kind, source_bot, tags, content_hash, created_at) "
        "VALUES ('late1', 'Robin said never call before 9am', 'fact', 'claude-code', '[]', "
        "'h-late1', '2026-11-01T00:00:00+00:00')"
    )
    store._conn.commit()
    store.close()

    reopened = MemoryStore(db, disabled_embeddings)
    try:
        late = reopened._conn.execute(
            "SELECT provenance FROM memories WHERE id = 'late1'"
        ).fetchone()
        assert late["provenance"] == "owner_words"
        kept = reopened._conn.execute(
            "SELECT provenance, source_ref FROM memories WHERE id = ?", (ids["owner_rule"],)
        ).fetchone()
        assert (kept["provenance"], kept["source_ref"]) == ("owner_words", "chat:abc123")
    finally:
        reopened.close()


def test_rollback_writes_private_pre_rollback_backup(
    tmp_data: Path, disabled_embeddings: EmbeddingService
) -> None:
    db = tmp_data / "rt3.db"
    store = MemoryStore(db, disabled_embeddings)
    _seed(store)
    rollback_migration(store._conn, 12, db)
    rollback_migration(store._conn, 11, db)
    rollback_migration(store._conn, 10, db)
    rollback_migration(store._conn, 9, db)
    rollback_migration(store._conn, 8)  # db path found through PRAGMA database_list
    rollback_migration(store._conn, 7, db)
    backups = sorted((db.parent / "backups").glob("pre-rollback-*-v*.db"))
    names = [b.name for b in backups]
    assert len(backups) == 6
    assert any(n.endswith("-v8.db") for n in names) and any(n.endswith("-v7.db") for n in names)
    for b in backups:
        if os.name != "nt":
            assert stat.S_IMODE(b.stat().st_mode) == 0o600
        assert b.stat().st_size > 0
    store.close()
