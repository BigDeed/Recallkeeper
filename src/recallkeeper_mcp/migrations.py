"""Additive, reversible schema migrations.

Rules: migrations only add columns or tables and never drop or rewrite original
values without keeping them in a *_raw column. Each migration has an `up` and a
`down`. `down` drops tables the migration created and clears values the matching `up`
recomputes on its own (m1, m6, m7); added columns stay in place (harmless, and SQLite
column drops are not worth the risk).

Round trips must not lose data. m3 is the strict case: its columns hold information
that cannot be recomputed (a owner_words provenance, a source_ref, a note flag with its
requested_kind). So `_m3_down` rewrites no values at all. Older code ignores the
columns, and a note then reads as a plain fact, which is the safe direction. On a
re-apply, `_m3_up` backfills only rows that still hold nothing but defaults.

Known limitation: the `down` of m2, m4 and m5 drops tables (entities and
memory_entities, pending_review and audit_runs, ingest_log) together with any rows
users added to them. That data is only recoverable from the backup below.

Before any pending migration runs against a non-empty database, a copy is written
to <data dir>/backups/pre-migration-<utc stamp>-v<version>.db. Before any rollback,
a copy is written to <data dir>/backups/pre-rollback-<utc stamp>-v<version>.db.
Both copies are private (0600), uniquely named, and taken outside the transaction.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from recallkeeper_mcp import dblock
from recallkeeper_mcp.bots import canonical_bot
import json

from recallkeeper_mcp.dates import resolve_event_date
from recallkeeper_mcp.entities import autotag_all, seed_entities
from recallkeeper_mcp.provenance import backfill_provenance
from recallkeeper_mcp.sensitivity import classify


def add_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


# ---------------------------------------------------------------- 1: canonical bots


def _m1_up(conn: sqlite3.Connection) -> None:
    add_column(conn, "memories", "source_bot_raw", "TEXT")
    add_column(conn, "memories", "forget_source_bot_raw", "TEXT")
    conn.execute("UPDATE memories SET source_bot_raw = source_bot WHERE source_bot_raw IS NULL")
    conn.execute(
        "UPDATE memories SET forget_source_bot_raw = forget_source_bot "
        "WHERE forget_source_bot_raw IS NULL AND forget_source_bot IS NOT NULL"
    )
    for (raw,) in conn.execute("SELECT DISTINCT source_bot_raw FROM memories").fetchall():
        canon = canonical_bot(raw)
        if canon and canon != raw:
            conn.execute(
                "UPDATE memories SET source_bot = ? WHERE source_bot_raw = ?", (canon, raw)
            )
    for (raw,) in conn.execute(
        "SELECT DISTINCT forget_source_bot_raw FROM memories WHERE forget_source_bot_raw IS NOT NULL"
    ).fetchall():
        canon = canonical_bot(raw)
        if canon and canon != raw:
            conn.execute(
                "UPDATE memories SET forget_source_bot = ? WHERE forget_source_bot_raw = ?",
                (canon, raw),
            )


def _m1_down(conn: sqlite3.Connection) -> None:
    conn.execute(
        "UPDATE memories SET source_bot = source_bot_raw WHERE source_bot_raw IS NOT NULL"
    )
    conn.execute(
        "UPDATE memories SET forget_source_bot = forget_source_bot_raw "
        "WHERE forget_source_bot_raw IS NOT NULL"
    )


# ---------------------------------------------------------------- 2: entities


def _m2_up(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS entities ("
        "id TEXT PRIMARY KEY, name TEXT NOT NULL, "
        "type TEXT NOT NULL CHECK (type IN ('person','thing','org')), "
        "aliases TEXT NOT NULL DEFAULT '[]', description TEXT NOT NULL DEFAULT '', "
        "created_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS memory_entities ("
        "memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE, "
        "entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE, "
        "source TEXT NOT NULL DEFAULT 'auto', created_at TEXT NOT NULL, "
        "PRIMARY KEY (memory_id, entity_id))"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_me_entity ON memory_entities(entity_id)")
    seed_entities(conn)
    autotag_all(conn)


def _m2_down(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS memory_entities")
    conn.execute("DROP TABLE IF EXISTS entities")


# ---------------------------------------------------------------- 3: provenance


def _m3_up(conn: sqlite3.Connection) -> None:
    existing = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
    reapply = {"provenance", "source_ref", "note", "requested_kind"} <= existing
    add_column(conn, "memories", "provenance", "TEXT NOT NULL DEFAULT 'bot_inferred'")
    add_column(conn, "memories", "source_ref", "TEXT")
    add_column(conn, "memories", "note", "INTEGER NOT NULL DEFAULT 0")
    add_column(conn, "memories", "requested_kind", "TEXT")
    # Fresh columns: backfill every row. Re-apply after a rollback: the columns still hold
    # real values, so backfill only rows that carry nothing but defaults.
    where = (
        " WHERE provenance = 'bot_inferred' AND source_ref IS NULL "
        "AND note = 0 AND requested_kind IS NULL"
        if reapply
        else ""
    )
    for row in conn.execute(f"SELECT id, content, tags FROM memories{where}").fetchall():
        try:
            tags = json.loads(row["tags"]) if row["tags"] else []
        except json.JSONDecodeError:
            tags = []
        prov, ref = backfill_provenance(row["content"], tags)
        conn.execute(
            "UPDATE memories SET provenance = ?, source_ref = COALESCE(source_ref, ?) WHERE id = ?",
            (prov, ref, row["id"]),
        )


def _m3_down(conn: sqlite3.Connection) -> None:
    # Columns are additive and stay, with their values. Nothing is reset or promoted back:
    # provenance, source_ref, note and requested_kind cannot be recomputed, so a rewrite
    # would lose data. Older code ignores them (a note reads as a fact).
    return None


# ---------------------------------------------------------------- 4: review queue


def _m4_up(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS pending_review ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, fingerprint TEXT NOT NULL UNIQUE, "
        "flag_type TEXT NOT NULL, severity TEXT NOT NULL, entity_id TEXT, "
        "memory_ids TEXT NOT NULL, summary TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '{}', "
        "status TEXT NOT NULL DEFAULT 'pending', created_at TEXT NOT NULL, "
        "last_seen_at TEXT NOT NULL, resolved_at TEXT, resolved_by TEXT, resolution_note TEXT, "
        "first_run_id INTEGER, last_run_id INTEGER)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_review_status ON pending_review(status)")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS audit_runs ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL, finished_at TEXT, "
        "flags_found INTEGER, flags_new INTEGER, flags_obsolete INTEGER, trigger TEXT)"
    )


def _m4_down(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS pending_review")
    conn.execute("DROP TABLE IF EXISTS audit_runs")


# ---------------------------------------------------------------- 5: ingest log


def _m5_up(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS ingest_log ("
        "ref_hash TEXT PRIMARY KEY, source_ref TEXT NOT NULL, source_bot TEXT NOT NULL, "
        "memory_id TEXT, outcome TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '', "
        "created_at TEXT NOT NULL)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ingest_ref ON ingest_log(source_ref)")


def _m5_down(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS ingest_log")


# ---------------------------------------------------------------- 6: event dates


def _m6_up(conn: sqlite3.Connection) -> None:
    add_column(conn, "memories", "event_date", "TEXT")
    add_column(conn, "memories", "event_date_source", "TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_event_date ON memories(event_date)")
    for row in conn.execute(
        "SELECT id, content, created_at FROM memories WHERE event_date IS NULL"
    ).fetchall():
        day, source = resolve_event_date(row["content"], row["created_at"])
        conn.execute(
            "UPDATE memories SET event_date = ?, event_date_source = ? WHERE id = ?",
            (day, source, row["id"]),
        )


def _m6_down(conn: sqlite3.Connection) -> None:
    # Columns stay. Computed values are cleared so a re-run backfills again.
    # Dates a caller set explicitly are kept.
    conn.execute(
        "UPDATE memories SET event_date = NULL, event_date_source = NULL "
        "WHERE event_date_source IS NULL OR event_date_source != 'explicit'"
    )


# ---------------------------------------------------------------- 7: sensitivity


def _m7_up(conn: sqlite3.Connection) -> None:
    add_column(conn, "memories", "sensitivity", "TEXT NOT NULL DEFAULT 'normal'")
    add_column(conn, "memories", "sensitivity_source", "TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_sensitivity ON memories(sensitivity)")
    for row in conn.execute(
        "SELECT id, content, subject, tags FROM memories WHERE sensitivity_source IS NULL"
    ).fetchall():
        try:
            tags = json.loads(row["tags"]) if row["tags"] else []
        except json.JSONDecodeError:
            tags = []
        conn.execute(
            "UPDATE memories SET sensitivity = ?, sensitivity_source = 'auto_backfill' WHERE id = ?",
            (classify(row["content"], row["subject"], tags), row["id"]),
        )


def _m7_down(conn: sqlite3.Connection) -> None:
    # Column stays. Computed classes are cleared so a re-run backfills again.
    # Classes a caller set explicitly or by hand are kept.
    conn.execute(
        "UPDATE memories SET sensitivity = 'normal', sensitivity_source = NULL "
        "WHERE sensitivity_source IS NULL OR sensitivity_source IN ('auto_backfill', 'auto')"
    )


# ---------------------------------------------------------------- 8: autonomy (R3-b)
#
# Unlike m1 to m7, the down of m8 removes everything its up added, columns too, so a rolled
# back database is a v7 database again (same schema text, same v7 values). Every value that
# only v8 code writes is lost by design on a rollback: which token wrote a row, which summary
# folded a row (the originals simply become normal rows again; the summary rows stay as notes),
# use counts, rejected values, feedback and the receipts. No column below has a foreign key or
# sits in a trigger or view, so SQLite's ALTER TABLE DROP COLUMN accepts it (indexes are
# dropped first).
#
# rejected_values and auto_changes each have an opaque random `key` (16 hex characters,
# receipts.new_key). Tools and undo use the key only: the autoincrement id is a counter shared
# by every viewer, so a gap in it would tell a restricted viewer that a hidden receipt exists
# (R3-d1). The key is added in v8 itself, which was never deployed.

# (table, column, ddl) added by m8, in order.
M8_COLUMNS: tuple[tuple[str, str, str], ...] = (
    # id of the summary row that folded this row; NULL for a normal row.
    ("memories", "hidden_by", "TEXT"),
    # token client id that wrote the row, and the one that forgot it; NULL for older rows.
    ("memories", "written_by", "TEXT"),
    ("memories", "forget_written_by", "TEXT"),
    # manual (a person or a bot through add_entity) or auto (learned by the nightly job).
    ("entities", "source", "TEXT NOT NULL DEFAULT 'manual'"),
    ("audit_runs", "written_by", "TEXT"),
    ("pending_review", "written_by", "TEXT"),
)
M8_TABLES = ("memory_use", "rejected_values", "feedback", "auto_changes", "summary_state")
M8_INDEXES = (
    ("idx_memories_hidden", "memories(hidden_by)"),
    ("idx_rejected_hash", "rejected_values(content_hash)"),
    ("idx_rejected_value", "rejected_values(value_key)"),
    ("idx_feedback_created", "feedback(created_at)"),
    ("idx_auto_changes_created", "auto_changes(created_at)"),
)


def _m8_up(conn: sqlite3.Connection) -> None:
    for table, column, ddl in M8_COLUMNS:
        add_column(conn, table, column, ddl)
    # Use counts live in their own table, not on memories: every UPDATE of a memories row
    # rewrites its full-text entry (the FTS triggers), which would churn the index and empty
    # recall's keyword caches at every flush.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS memory_use ("
        "memory_id TEXT PRIMARY KEY, last_recalled_at TEXT NOT NULL, "
        "recall_count INTEGER NOT NULL DEFAULT 0)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS rejected_values ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL UNIQUE, "
        "content_hash TEXT NOT NULL, subject_key TEXT, "
        "value_key TEXT, memory_id TEXT, reason TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, "
        "created_by TEXT NOT NULL, written_by TEXT, removed_at TEXT, removed_by TEXT)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS feedback ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
        "rating TEXT NOT NULL CHECK (rating IN ('right','wrong','unclear')), "
        "about TEXT NOT NULL CHECK (about IN ('ask','recall','brief','other')), "
        "confidence TEXT, memory_id TEXT, note TEXT, written_by TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS auto_changes ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL UNIQUE, "
        "created_at TEXT NOT NULL, kind TEXT NOT NULL, "
        "description TEXT NOT NULL, memory_ids TEXT NOT NULL DEFAULT '[]', "
        "ref TEXT NOT NULL DEFAULT '{}', actor TEXT NOT NULL DEFAULT 'system', "
        "undone_at TEXT, undone_by TEXT)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS summary_state ("
        "scope TEXT PRIMARY KEY, signature TEXT NOT NULL, built_at TEXT NOT NULL, "
        "summary_id TEXT, disabled INTEGER NOT NULL DEFAULT 0)"
    )
    for name, target in M8_INDEXES:
        conn.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {target}")


def _m8_down(conn: sqlite3.Connection) -> None:
    for name, _target in M8_INDEXES:
        conn.execute(f"DROP INDEX IF EXISTS {name}")
    for table in M8_TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    for table, column, _ddl in reversed(M8_COLUMNS):
        cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column in cols:
            conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")


# ---------------------------------------------------------------- 9: owner_words
#
# The provenance value for "the owner said this" used to be spelled after one install's
# owner. It is `owner_words` now. A database written before this still holds the old spelling,
# and this migration renames it without naming it: provenance only ever had three values, two
# of them unchanged, so the one value that is neither is the old spelling of the third.
#
# The old spelling is kept in `legacy_provenance`, so `down` can put it back exactly and the
# earlier code reads its own rows again. A file with more than one unknown value, or one that
# does not look like the old spelling, is not guessed at: the migration stops, and the
# pre-migration backup is the way back.

M9_KEPT = ("owner_words", "bot_inferred", "imported")
M9_TABLE = "legacy_provenance"


def _m9_up(conn: sqlite3.Connection) -> None:
    conn.execute(f"CREATE TABLE IF NOT EXISTS {M9_TABLE} (name TEXT PRIMARY KEY)")
    marks = ",".join("?" * len(M9_KEPT))
    legacy = [
        r[0]
        for r in conn.execute(
            f"SELECT DISTINCT provenance FROM memories WHERE provenance NOT IN ({marks})", M9_KEPT
        )
    ]
    if not legacy:
        return
    if len(legacy) > 1 or not str(legacy[0]).endswith("_words"):
        raise RuntimeError(
            f"Migration 9 found {len(legacy)} unexpected provenance value(s) and will not guess "
            "which rows are the owner's own words. Nothing was changed."
        )
    conn.execute(f"INSERT OR IGNORE INTO {M9_TABLE} (name) VALUES (?)", (legacy[0],))
    conn.execute("UPDATE memories SET provenance = 'owner_words' WHERE provenance = ?", (legacy[0],))


def _m9_down(conn: sqlite3.Connection) -> None:
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (M9_TABLE,)
    ).fetchone()
    if exists:
        legacy = [r[0] for r in conn.execute(f"SELECT name FROM {M9_TABLE}")]
        if len(legacy) == 1:
            conn.execute(
                "UPDATE memories SET provenance = ? WHERE provenance = 'owner_words'", (legacy[0],)
            )
    conn.execute(f"DROP TABLE IF EXISTS {M9_TABLE}")


# ---------------------------------------------------------------- 10: scopes
#
# Memory scopes (scopes.py): every row gets a scope, the project or session it belongs to, and
# an optional expiry. Every existing row becomes shared with no expiry, which is exactly how it
# was read before, so nothing an agent could read changes.
#
# The down removes all three columns, so a rolled back file is a v9 file again. Before it does,
# it forgets every row that is not shared or that expires (forget_reason says why): v9 code has
# no scopes and would show a private or session row to everyone. Their text stays in history,
# and the pre-rollback backup keeps them as they were.

M10_COLUMNS: tuple[tuple[str, str], ...] = (
    ("scope", "TEXT NOT NULL DEFAULT 'shared'"),
    ("scope_key", "TEXT"),
    ("expires_at", "TEXT"),
)
M10_INDEXES = (
    ("idx_memories_scope", "memories(scope, scope_key)"),
    ("idx_memories_expires", "memories(expires_at)"),
)
M10_ROLLBACK_REASON = "rolled back to a version without memory scopes"


def _m10_up(conn: sqlite3.Connection) -> None:
    for column, ddl in M10_COLUMNS:
        add_column(conn, "memories", column, ddl)
    for name, target in M10_INDEXES:
        conn.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {target}")


def _m10_down(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
    if "scope" in cols:
        conn.execute(
            "UPDATE memories SET forgotten_at = ?, forget_reason = ?, forget_source_bot = 'system' "
            "WHERE forgotten_at IS NULL AND (scope != 'shared' OR expires_at IS NOT NULL)",
            (_stamp_iso(), M10_ROLLBACK_REASON),
        )
    for name, _target in M10_INDEXES:
        conn.execute(f"DROP INDEX IF EXISTS {name}")
    for column, _ddl in reversed(M10_COLUMNS):
        cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
        if column in cols:
            conn.execute(f"ALTER TABLE memories DROP COLUMN {column}")


# ---------------------------------------------------------------- 11: enterprise governance

M11_COLUMNS: tuple[tuple[str, str], ...] = (
    ("principal", "TEXT"),
    ("legal_hold", "INTEGER NOT NULL DEFAULT 0"),
    ("legal_hold_reason", "TEXT"),
)
M11_TABLES = ("access_audit_log",)
M11_INDEXES = (
    ("idx_memories_principal", "memories(principal)"),
    ("idx_memories_legal_hold", "memories(legal_hold)"),
    ("idx_access_audit_ts", "access_audit_log(ts)"),
)
M11_ROLLBACK_REASON = "rolled back to a version without enterprise governance"


def _m11_up(conn: sqlite3.Connection) -> None:
    for column, ddl in M11_COLUMNS:
        add_column(conn, "memories", column, ddl)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS access_audit_log ("
        "seq INTEGER PRIMARY KEY AUTOINCREMENT, "
        "ts TEXT NOT NULL, "
        "action TEXT NOT NULL, "
        "tool TEXT NOT NULL, "
        "client_id TEXT NOT NULL, "
        "principal TEXT, "
        "actor_bot TEXT, "
        "scope TEXT, "
        "scope_key TEXT, "
        "sensitivity TEXT, "
        "target_ids TEXT NOT NULL DEFAULT '[]', "
        "detail TEXT NOT NULL DEFAULT '', "
        "prev_hash TEXT NOT NULL, "
        "entry_hash TEXT NOT NULL)"
    )
    for name, target in M11_INDEXES:
        conn.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {target}")


def _m11_down(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
    if "scope" in cols and "sensitivity" in cols:
        conn.execute(
            "UPDATE memories SET forgotten_at = ?, forget_reason = ?, forget_source_bot = 'system' "
            "WHERE forgotten_at IS NULL AND (scope = 'team' OR sensitivity NOT IN ('normal', 'medical', 'id'))",
            (_stamp_iso(), M11_ROLLBACK_REASON),
        )
    for name, _target in M11_INDEXES:
        conn.execute(f"DROP INDEX IF EXISTS {name}")
    for table in M11_TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    for column, _ddl in reversed(M11_COLUMNS):
        cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
        if column in cols:
            conn.execute(f"ALTER TABLE memories DROP COLUMN {column}")


# ---------------------------------------------------------------- 12: bitemporal entity graph

M12_COLUMNS: tuple[tuple[str, str], ...] = (
    ("valid_from", "TEXT"),
    ("valid_until", "TEXT"),
)
M12_TABLES = ("entity_relations",)
M12_INDEXES = (
    ("idx_memories_validity", "memories(valid_from, valid_until) WHERE forgotten_at IS NULL"),
    ("idx_er_source", "entity_relations(source_entity)"),
    ("idx_er_target", "entity_relations(target_entity)"),
    ("idx_er_memory", "entity_relations(memory_id)"),
)


def _m12_up(conn: sqlite3.Connection) -> None:
    for column, ddl in M12_COLUMNS:
        add_column(conn, "memories", column, ddl)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS entity_relations ("
        "id TEXT PRIMARY KEY, "
        "source_entity TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE, "
        "relation TEXT NOT NULL, "
        "target_entity TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE, "
        "memory_id TEXT REFERENCES memories(id) ON DELETE CASCADE, "
        "valid_from TEXT, "
        "valid_until TEXT, "
        "weight REAL NOT NULL DEFAULT 1.0, "
        "created_at TEXT NOT NULL, "
        "UNIQUE(source_entity, relation, target_entity, memory_id))"
    )
    for name, target in M12_INDEXES:
        conn.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {target}")


def _m12_down(conn: sqlite3.Connection) -> None:
    for name, _target in M12_INDEXES:
        conn.execute(f"DROP INDEX IF EXISTS {name}")
    for table in M12_TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    for column, _ddl in reversed(M12_COLUMNS):
        cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
        if column in cols:
            conn.execute(f"ALTER TABLE memories DROP COLUMN {column}")


def _stamp_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# (version, name, up, down)
MIGRATIONS: list[tuple[int, str, Callable[[sqlite3.Connection], None], Callable[[sqlite3.Connection], None]]] = [
    (1, "canonical_bot_ids", _m1_up, _m1_down),
    (2, "entities", _m2_up, _m2_down),
    (3, "provenance", _m3_up, _m3_down),
    (4, "review_queue", _m4_up, _m4_down),
    (5, "ingest_log", _m5_up, _m5_down),
    (6, "event_dates", _m6_up, _m6_down),
    (7, "sensitivity", _m7_up, _m7_down),
    (8, "autonomy", _m8_up, _m8_down),
    (9, "owner_words", _m9_up, _m9_down),
    (10, "scopes", _m10_up, _m10_down),
    (11, "enterprise_governance", _m11_up, _m11_down),
    (12, "bitemporal_entity_graph", _m12_up, _m12_down),
]


def _ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        "version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)"
    )
    conn.commit()


def applied_versions(conn: sqlite3.Connection) -> list[int]:
    _ensure_table(conn)
    return [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"-p{os.getpid()}"


def _create_backup_file(dest_dir: Path, version: int, prefix: str = "pre-migration") -> Path:
    """Create a new private (0600) empty backup file. Never reuses an existing name."""
    existed = dest_dir.exists()
    dest_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not existed and os.name != "nt":
        os.chmod(dest_dir, 0o700)
    for n in range(100):
        suffix = "" if n == 0 else f"-{n}"
        dest = dest_dir / f"{prefix}-{_stamp()}{suffix}-v{version}.db"
        try:
            fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        os.close(fd)
        return dest
    raise FileExistsError(f"Could not create a unique backup name for v{version}")


def apply_migrations(conn: sqlite3.Connection, db_path: Path) -> list[int]:
    """Apply pending migrations in order. Returns the versions applied.

    A cross-process lock serializes the whole run, so a second process waits, then
    sees the first one's versions and does nothing. An up-to-date DB takes no lock.

    A database with a version this code does not know (a newer schema) is refused with
    SchemaVersionError before anything is written (R3-d1): older code must never open, read
    or write a newer schema, also on the server path.
    """
    done = set(applied_versions(conn))
    known = {m[0] for m in MIGRATIONS}
    if done - known:
        raise SchemaVersionError(
            SchemaStatus(True, sorted(done), [v for v in sorted(known) if v not in done], sorted(done - known)).describe()
        )
    if not [m for m in MIGRATIONS if m[0] not in done]:
        return []
    with dblock.migrate_lock(db_path):
        return _apply_locked(conn, db_path)


def _apply_locked(conn: sqlite3.Connection, db_path: Path) -> list[int]:
    done = set(applied_versions(conn))  # re-read: another process may have finished
    if done - {m[0] for m in MIGRATIONS}:
        raise SchemaVersionError(schema_status(db_path).describe())
    pending = [m for m in MIGRATIONS if m[0] not in done]
    if not pending:
        return []
    has_rows = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] > 0
    applied: list[int] = []
    for version, name, up, _down in pending:
        if has_rows:
            dest = _create_backup_file(db_path.parent / "backups", version)
            bck = sqlite3.connect(str(dest))
            try:
                conn.backup(bck)
            finally:
                bck.close()
            os.chmod(dest, 0o600)
        try:
            conn.execute("BEGIN IMMEDIATE")
            # Second guard: skip a version that is already recorded.
            if conn.execute(
                "SELECT 1 FROM schema_migrations WHERE version = ?", (version,)
            ).fetchone():
                conn.rollback()
                continue
            up(conn)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (version, name, datetime.now(timezone.utc).replace(microsecond=0).isoformat()),
            )
            conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        applied.append(version)
    return applied


def rollback_migration(conn: sqlite3.Connection, version: int, db_path: Path | None = None) -> None:
    """Run `down` for one applied migration and forget it. Newest first, one at a time."""
    if db_path is None:
        row = conn.execute("PRAGMA database_list").fetchone()
        db_path = Path(row[2]) if row and row[2] else None
    if db_path is None:
        _rollback_locked(conn, version, None)
        return
    with dblock.migrate_lock(db_path):
        _rollback_locked(conn, version, db_path)


def _rollback_locked(conn: sqlite3.Connection, version: int, db_path: Path | None) -> None:
    done = applied_versions(conn)
    if version not in done:
        raise ValueError(f"Migration {version} is not applied")
    if version != max(done):
        raise ValueError(f"Roll back newer migrations first (latest applied is {max(done)})")
    for v, _name, _up, down in MIGRATIONS:
        if v == version:
            if db_path is not None:
                # Backup first, outside the transaction (backup() inside a write
                # transaction hangs).
                dest = _create_backup_file(db_path.parent / "backups", version, "pre-rollback")
                bck = sqlite3.connect(str(dest))
                try:
                    conn.backup(bck)
                finally:
                    bck.close()
                os.chmod(dest, 0o600)
            try:
                conn.execute("BEGIN IMMEDIATE")
                if not conn.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = ?", (version,)
                ).fetchone():
                    conn.rollback()  # another process already rolled it back
                    return
                down(conn)
                conn.execute("DELETE FROM schema_migrations WHERE version = ?", (version,))
                conn.commit()
            except Exception:
                if conn.in_transaction:
                    conn.rollback()
                raise
            return
    raise ValueError(f"Unknown migration {version}")


class SchemaVersionError(RuntimeError):
    """The database schema does not match this code, and the caller must not migrate it."""


@dataclass(frozen=True)
class SchemaStatus:
    exists: bool
    applied: list[int]
    pending: list[int]
    unknown: list[int]  # applied in the database but not known to this code

    @property
    def code_version(self) -> int:
        return max(m[0] for m in MIGRATIONS)

    @property
    def db_version(self) -> int:
        return max(self.applied, default=0)

    @property
    def ok(self) -> bool:
        return not self.pending and not self.unknown

    def describe(self) -> str:
        if self.unknown:
            return (
                f"schema v{self.db_version} is newer than this code (v{self.code_version}): "
                "run the newer code, or roll the database back with recallkeeper migrate --rollback "
                "from the newer checkout first, before this code is checked out"
            )
        return (
            f"schema v{self.db_version}, code expects v{self.code_version}: "
            "restart the service or run recallkeeper migrate"
        )


def schema_status(db_path: Path) -> SchemaStatus:
    """Report applied, pending and unknown migrations. Opens the file read-only and never
    writes. A missing (or empty) file reports exists=False and every migration pending."""
    known = [m[0] for m in MIGRATIONS]
    db_path = Path(db_path)
    if not db_path.exists() or db_path.stat().st_size == 0:
        return SchemaStatus(False, [], list(known), [])
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        has = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        ).fetchone()
        applied = (
            [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]
            if has
            else []
        )
    finally:
        conn.close()
    return SchemaStatus(
        True,
        applied,
        [v for v in known if v not in applied],
        [v for v in applied if v not in known],
    )
