"""Migration 8 (R3-b): up, down and up again on a populated store.

The down of m8 removes every table, index and column its up added, so the rolled back file
must be a genuine v7 file again: the same sqlite_master entries (type, name, table, SQL text)
and the same rows in every v7 table. The v7 schema reference is built by code that only
knows migrations 1 to 7; the v7 rows are the v7 columns of the populated v8 file.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from recallkeeper_mcp import migrations
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.migrations import applied_versions, rollback_migration
from recallkeeper_mcp.store import MemoryStore


def _schema(conn: sqlite3.Connection) -> list[tuple]:
    return sorted(
        tuple(r)
        for r in conn.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_autoindex%'"
        )
    )


def _tables(conn: sqlite3.Connection) -> list[str]:
    return sorted(
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'memories_fts%'"
        )
    )


def _data(conn: sqlite3.Connection) -> dict[str, list[tuple]]:
    out = {}
    for table in _tables(conn):
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
        out[table] = sorted(
            tuple(r) for r in conn.execute(f"SELECT {', '.join(cols)} FROM {table}")
        )
    # The full-text index content, row by row.
    out["memories_fts"] = sorted(
        tuple(r) for r in conn.execute("SELECT rowid, content, subject, tags FROM memories_fts")
    )
    return out


def _seed(store: MemoryStore) -> dict[str, str]:
    ids = {
        "rule": store.remember(
            "Never send email without asking first", "rule", "robin",
            provenance="owner_words", source_ref="chat:abc123",
        ),
        "note": store.remember("Always archive newsletters", "rule", "claude-code"),
        "fact": store.remember("The router is in the hall closet", "fact", "juno"),
        "medical": store.remember("Dentist appointment notes", "fact", "claude-code", sensitivity="medical"),
        "event": store.remember("Moved to the new house", "event", "juno", event_date="2026-03-02"),
    }
    old = store.remember("The water bill is $80", "fact", "juno")
    ids["new"] = store.supersede(old, "The water bill is $82", "juno")
    store.forget(ids["fact"], "wrong closet", "juno")
    store.add_entity("Router", "thing", ["wifi box"], "")
    store.run_audit()
    return ids


def _v7_schema(tmp: Path, emb: EmbeddingService, monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """The schema that code knowing only migrations 1 to 7 creates (an empty store: v8 code
    cannot write rows into a v7 file, so the rows come from the round trip below)."""
    db = tmp / "genuine-v7.db"
    with monkeypatch.context() as m:
        m.setattr(migrations, "MIGRATIONS", [x for x in migrations.MIGRATIONS if x[0] <= 7])
        store = MemoryStore(db, emb, allow_create=True)
        try:
            assert applied_versions(store._conn) == [1, 2, 3, 4, 5, 6, 7]
            return _schema(store._conn)
        finally:
            store.close()


def _v7_store(db: Path, emb: EmbeddingService) -> None:
    """A populated v7 file: seeded by this code, then rolled back to v7."""
    store = MemoryStore(db, emb, allow_create=True)
    try:
        _seed(store)
        rollback_migration(store._conn, 12)
        rollback_migration(store._conn, 11)
        rollback_migration(store._conn, 10)
        rollback_migration(store._conn, 9)
        rollback_migration(store._conn, 8)
    finally:
        store.close()


V8_MEMORY_COLUMNS = ("hidden_by", "written_by", "forget_written_by")


def _v7_projection(conn: sqlite3.Connection, v7_tables: list[str]) -> dict[str, list[tuple]]:
    """The rows of the v7 tables, v7 columns only, read from a v8 file."""
    v8_cols = {(t, c) for t, c, _ddl in migrations.M8_COLUMNS}
    v8_cols |= {("memories", c) for c, _ddl in migrations.M10_COLUMNS}
    v8_cols |= {("memories", c) for c, _ddl in migrations.M11_COLUMNS}
    v8_cols |= {("memories", c) for c, _ddl in migrations.M12_COLUMNS}
    out = {}
    for table in v7_tables:
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})") if (table, r[1]) not in v8_cols]
        out[table] = sorted(tuple(r) for r in conn.execute(f"SELECT {', '.join(cols)} FROM {table}"))
    # Bookkeeping rows that belong to v8: the AUTOINCREMENT counters of v8 tables and the
    # record of migration 8 itself.
    out["sqlite_sequence"] = [r for r in out.get("sqlite_sequence", []) if r[0] not in migrations.M8_TABLES]
    out["schema_migrations"] = [r for r in out["schema_migrations"] if r[0] != 8]
    out["memories_fts"] = sorted(
        tuple(r) for r in conn.execute("SELECT rowid, content, subject, tags FROM memories_fts")
    )
    return out


def _integrity(conn: sqlite3.Connection) -> str:
    return conn.execute("PRAGMA integrity_check").fetchone()[0]


def test_m8_up_down_up_restores_v7_exactly(
    tmp_data: Path, disabled_embeddings: EmbeddingService, monkeypatch: pytest.MonkeyPatch
) -> None:
    v7_schema = _v7_schema(tmp_data, disabled_embeddings, monkeypatch)
    v7_tables = sorted(r[1] for r in v7_schema if r[0] == "table" and not r[1].startswith("memories_fts"))
    db = tmp_data / "v8.db"
    store = MemoryStore(db, disabled_embeddings, allow_create=True)
    conn = store._conn
    assert applied_versions(conn) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    _seed(store)
    # v8 data of every kind, so the down has something to remove.
    some = conn.execute("SELECT id FROM memories LIMIT 1").fetchone()[0]
    with store._write_transaction():
        conn.execute("UPDATE memories SET hidden_by = ? WHERE id = ?", (some, some))
        conn.execute("INSERT INTO memory_use VALUES (?, '2026-11-18T00:00:00+00:00', 3)", (some,))
        conn.execute(
            "INSERT INTO rejected_values (key, content_hash, created_at, created_by) VALUES ('k1', 'h', 'now', 'robin')"
        )
        conn.execute(
            "INSERT INTO feedback (created_at, rating, about, written_by) VALUES ('now', 'right', 'ask', 'fleet')"
        )
        conn.execute("INSERT INTO auto_changes (key, created_at, kind, description) VALUES ('k2', 'now', 'x', 'y')")
        conn.execute("INSERT INTO summary_state (scope, signature, built_at) VALUES ('s', 'g', 'now')")
        conn.execute("UPDATE entities SET source = 'auto' WHERE id = 'router'")
    rollback_migration(conn, 12)
    rollback_migration(conn, 11)
    rollback_migration(conn, 10)
    rollback_migration(conn, 9)  # newest first; it only renames a value, see test_migration_v9.py
    expected = _v7_projection(conn, v7_tables)
    # The FTS triggers re-index on the hidden_by update; the content is the same.
    rollback_migration(conn, 8)
    assert applied_versions(conn) == [1, 2, 3, 4, 5, 6, 7]
    assert _integrity(conn) == "ok"
    assert _schema(conn) == v7_schema
    assert _data(conn) == expected
    store.close()

    again = MemoryStore(db, disabled_embeddings)
    try:
        assert applied_versions(again._conn) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        assert _integrity(again._conn) == "ok"
        # Up after down: the same v7 values; old rows carry no v8 value; v8 tables are empty.
        assert {k: v for k, v in _v7_projection(again._conn, v7_tables).items() if k != "schema_migrations"} == {
            k: v for k, v in expected.items() if k != "schema_migrations"
        }
        assert again._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE hidden_by IS NOT NULL OR written_by IS NOT NULL "
            "OR forget_written_by IS NOT NULL"
        ).fetchone()[0] == 0
        assert [tuple(r) for r in again._conn.execute("SELECT DISTINCT source FROM entities")] == [("manual",)]
        for table in migrations.M8_TABLES:
            assert again._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    finally:
        again.close()


def test_m8_up_is_idempotent(tmp_data: Path, disabled_embeddings: EmbeddingService) -> None:
    store = MemoryStore(tmp_data / "idem.db", disabled_embeddings, allow_create=True)
    try:
        before = _schema(store._conn)
        with store._write_transaction():
            migrations._m8_up(store._conn)
            migrations._m8_up(store._conn)
        assert _schema(store._conn) == before
    finally:
        store.close()


def test_m8_down_twice_is_harmless(tmp_data: Path, disabled_embeddings: EmbeddingService) -> None:
    store = MemoryStore(tmp_data / "down2.db", disabled_embeddings, allow_create=True)
    try:
        with store._write_transaction():
            migrations._m8_down(store._conn)
            after_one = _schema(store._conn)
            migrations._m8_down(store._conn)
        assert _schema(store._conn) == after_one
        assert "memory_use" not in _tables(store._conn)
    finally:
        store.close()


def test_restore_checks_accept_v7_and_refuse_newer(
    tmp_data: Path, disabled_embeddings: EmbeddingService
) -> None:
    """restore.py (unchanged code, already generic): a v7 backup passes the staged check, says
    the service will migrate it, and opens as v8; a backup newer than the code is refused with
    a plain sentence."""
    import io

    from recallkeeper_mcp import restore as restore_mod

    old = tmp_data / "old.db"
    _v7_store(old, disabled_embeddings)
    summary = restore_mod.verify_staged(old)
    assert summary.schema_version == 7
    out = io.StringIO()
    restore_mod._print_comparison(old, summary, tmp_data / "none.db", None, out)
    assert "will apply migrations v8 to v12 on its next start" in out.getvalue()
    store = MemoryStore(old, disabled_embeddings)
    try:
        assert applied_versions(store._conn)[-1] == 12
    finally:
        store.close()

    future = tmp_data / "future.db"
    _v7_store(future, disabled_embeddings)
    con = sqlite3.connect(str(future))
    con.execute("INSERT INTO schema_migrations VALUES (99, 'future', 'x')")
    con.commit()
    con.close()
    with pytest.raises(restore_mod.BadBackupError, match="v99 is newer than this code knows"):
        restore_mod.verify_staged(future)
