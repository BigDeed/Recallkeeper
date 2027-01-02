"""Optional Postgres + pgvector storage backend (no mandatory psycopg dependency).

All queries use strict `%s` parameterization and reuse Recallkeeper's central visibility,
scope, classification, provenance, secrets-guard, and hash-chained compliance audit helpers.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import date, datetime
from typing import Any

import numpy as np

from recallkeeper_mcp.bots import author_match_slugs, require_bot
from recallkeeper_mcp.client_policy import owner_level
from recallkeeper_mcp.compliance import (
    GENESIS_HASH,
    _compute_entry_hash,
    _sanitize_detail,
    _utc_now,
    emit_audit_sink,
)
from recallkeeper_mcp.config import RecallFloor
from recallkeeper_mcp.crypto_at_rest import (
    decrypt_content,
    encrypt_content,
    is_encrypted,
    load_keyring,
    should_encrypt_sensitivity,
)
from recallkeeper_mcp.dates import (
    normalize_created_at,
    parse_created_at,
    parse_iso_date,
    resolve_event_date,
)
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.entities import EntityMatcher, memory_haystack
from recallkeeper_mcp.entity_graph import (
    _today_iso,
    extract_relations_for_memory,
    extract_validity_from_tags,
    is_currently_expired_validity,
    is_valid_at,
    normalize_as_of,
    validate_validity,
)
from recallkeeper_mcp.kinds import parse_kind
from recallkeeper_mcp.postgres_ops import PostgresOpsMixin, _json_list, _pg_temporal_sql
from recallkeeper_mcp.postgres_pool import (
    SENSITIVE_DSN_PARAMS,
    PostgresConnectionPool,
    is_connection_error,
    redact_dsn,
    scrub_dsn,
    validate_postgres_dsn,
)
from recallkeeper_mcp.provenance import GOVERNED_KINDS, decide_kind
from recallkeeper_mcp.rejections import (
    REJECTED_SENTENCE,
    RejectedValueError,
    _subjects_differ,
    value_keys,
)
from recallkeeper_mcp.scopes import ScopeError, WriteScope, call_scope, current_call_scope, visibility_now
from recallkeeper_mcp.secrets_guard import check_no_secrets
from recallkeeper_mcp.sensitivity import classify, parse_sensitivity, rank, resolve_viewer
from recallkeeper_mcp.store_locks import content_hash, parse_tags, utc_now_iso
from recallkeeper_mcp.visibility import FLEET_CLIENT_ID, _projects_of, _teams_of, report_scope_for, scope_for

log = logging.getLogger(__name__)

_RRF_K = 60
_AUDIT_LOCK_ID = 72819401

def _validate_vector_dim(vector_dim: int) -> int:
    if isinstance(vector_dim, bool) or not isinstance(vector_dim, int) or vector_dim <= 0:
        raise ValueError(f"vector_dim must be a positive integer, got {vector_dim!r}")
    return vector_dim


def postgres_schema_sql(vector_dim: int = 384) -> str:
    """Build Postgres + pgvector schema DDL for the given embedding dimension."""
    dim = _validate_vector_dim(vector_dim)
    hnsw_index = (
        "CREATE INDEX IF NOT EXISTS idx_memories_embedding_hnsw\n"
        "    ON memories USING hnsw (embedding vector_cosine_ops);"
        if dim <= 2000
        else "-- HNSW index omitted: pgvector vector index supports up to 2000 dimensions."
    )
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('fact','decision','preference','rule','event')),
    source_bot TEXT NOT NULL,
    source_bot_raw TEXT,
    subject TEXT,
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    superseded_by TEXT REFERENCES memories(id),
    forgotten_at TEXT,
    forget_reason TEXT,
    forget_source_bot TEXT,
    forget_source_bot_raw TEXT,
    provenance TEXT NOT NULL DEFAULT 'bot_inferred',
    source_ref TEXT,
    note INTEGER NOT NULL DEFAULT 0,
    requested_kind TEXT,
    event_date TEXT,
    event_date_source TEXT,
    sensitivity TEXT NOT NULL DEFAULT 'normal',
    sensitivity_source TEXT,
    hidden_by TEXT,
    written_by TEXT,
    forget_written_by TEXT,
    scope TEXT NOT NULL DEFAULT 'shared',
    scope_key TEXT,
    expires_at TEXT,
    principal TEXT,
    legal_hold INTEGER NOT NULL DEFAULT 0,
    legal_hold_reason TEXT,
    use_count INTEGER NOT NULL DEFAULT 0,
    last_used_at TEXT,
    valid_from TEXT,
    valid_until TEXT,
    tsv tsvector GENERATED ALWAYS AS (
        to_tsvector(
            'english',
            coalesce(content, '') || ' ' || coalesce(subject, '') || ' ' || coalesce(tags::text, '')
        )
    ) STORED,
    embedding vector({dim})
);

CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    type TEXT NOT NULL CHECK (type IN ('person','thing','org')),
    aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'manual'
);

CREATE TABLE IF NOT EXISTS memory_entities (
    memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    source TEXT NOT NULL DEFAULT 'auto',
    created_at TEXT NOT NULL,
    PRIMARY KEY (memory_id, entity_id)
);

CREATE TABLE IF NOT EXISTS entity_relations (
    id TEXT PRIMARY KEY,
    source_entity TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    relation TEXT NOT NULL,
    target_entity TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    memory_id TEXT REFERENCES memories(id) ON DELETE CASCADE,
    valid_from TEXT,
    valid_until TEXT,
    weight REAL NOT NULL DEFAULT 1.0,
    created_at TEXT NOT NULL,
    UNIQUE(source_entity, relation, target_entity, memory_id)
);

CREATE TABLE IF NOT EXISTS pending_review (
    id BIGSERIAL PRIMARY KEY,
    fingerprint TEXT NOT NULL UNIQUE,
    flag_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    entity_id TEXT,
    memory_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    summary TEXT NOT NULL,
    detail JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    resolved_at TEXT,
    resolved_by TEXT,
    resolution_note TEXT,
    first_run_id BIGINT,
    last_run_id BIGINT
);

CREATE TABLE IF NOT EXISTS audit_runs (
    id BIGSERIAL PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    flags_found INTEGER,
    flags_new INTEGER,
    flags_obsolete INTEGER,
    trigger TEXT
);

CREATE TABLE IF NOT EXISTS ingest_log (
    ref_hash TEXT PRIMARY KEY,
    source_ref TEXT NOT NULL,
    source_bot TEXT NOT NULL,
    memory_id TEXT,
    outcome TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id BIGSERIAL PRIMARY KEY,
    created_at TEXT NOT NULL,
    rating TEXT NOT NULL CHECK (rating IN ('right','wrong','unclear')),
    about TEXT NOT NULL CHECK (about IN ('ask','recall','brief','other')),
    confidence TEXT,
    memory_id TEXT,
    note TEXT,
    written_by TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auto_changes (
    id BIGSERIAL PRIMARY KEY,
    key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    description TEXT NOT NULL,
    memory_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    ref JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    actor TEXT NOT NULL DEFAULT 'system',
    undone_at TEXT,
    undone_by TEXT
);

CREATE TABLE IF NOT EXISTS summary_state (
    scope TEXT PRIMARY KEY,
    signature TEXT NOT NULL,
    built_at TEXT NOT NULL,
    summary_id TEXT,
    disabled INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS rejected_values (
    id BIGSERIAL PRIMARY KEY,
    key TEXT NOT NULL UNIQUE,
    content_hash TEXT NOT NULL,
    subject_key TEXT,
    value_key TEXT,
    memory_id TEXT,
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    written_by TEXT,
    removed_at TEXT,
    removed_by TEXT
);

CREATE TABLE IF NOT EXISTS access_audit_log (
    seq BIGSERIAL PRIMARY KEY,
    ts TEXT NOT NULL,
    action TEXT NOT NULL,
    tool TEXT NOT NULL,
    client_id TEXT NOT NULL,
    principal TEXT,
    actor_bot TEXT,
    scope TEXT,
    scope_key TEXT,
    sensitivity TEXT,
    target_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    detail TEXT NOT NULL DEFAULT '',
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_tsv ON memories USING GIN (tsv);
{hnsw_index}
CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories (kind);
CREATE INDEX IF NOT EXISTS idx_memories_hash ON memories (content_hash);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories (created_at);
CREATE INDEX IF NOT EXISTS idx_memories_superseded ON memories (superseded_by);
CREATE INDEX IF NOT EXISTS idx_memories_forgotten ON memories (forgotten_at);
CREATE INDEX IF NOT EXISTS idx_memories_sensitivity ON memories (sensitivity);
CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories (scope, scope_key);
CREATE INDEX IF NOT EXISTS idx_memories_expires ON memories (expires_at);
CREATE INDEX IF NOT EXISTS idx_memories_principal ON memories (principal);
CREATE INDEX IF NOT EXISTS idx_memories_legal_hold ON memories (legal_hold);
CREATE INDEX IF NOT EXISTS idx_me_entity ON memory_entities (entity_id);
CREATE INDEX IF NOT EXISTS idx_memories_validity ON memories (valid_from, valid_until) WHERE forgotten_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_er_source ON entity_relations (source_entity);
CREATE INDEX IF NOT EXISTS idx_er_target ON entity_relations (target_entity);
CREATE INDEX IF NOT EXISTS idx_er_memory ON entity_relations (memory_id);
CREATE INDEX IF NOT EXISTS idx_review_status ON pending_review (status);
CREATE INDEX IF NOT EXISTS idx_ingest_ref ON ingest_log (source_ref);
CREATE INDEX IF NOT EXISTS idx_access_audit_ts ON access_audit_log (ts);
"""


POSTGRES_SCHEMA_SQL = postgres_schema_sql(384)
_SENSITIVE_DSN_PARAMS = SENSITIVE_DSN_PARAMS
_redact_dsn = redact_dsn
_scrub_dsn = scrub_dsn
_validate_postgres_dsn = validate_postgres_dsn


def _format_vector_literal(vec: Any, *, expected_dim: int | None = None) -> str | None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        raise ValueError("Embedding vector must be non-empty and contain only finite values")
    if expected_dim is not None and int(arr.size) != expected_dim:
        raise ValueError(
            f"Embedding vector dimension {int(arr.size)} does not match expected {expected_dim}"
        )
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if not math.isfinite(norm) or norm == 0.0:
        return None
    return "[" + ",".join(f"{float(x):.8g}" for x in arr) + "]"


def _parse_tags_value(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            return []
        return [str(x) for x in loaded] if isinstance(loaded, list) else []
    return []


def _policy_principal(client_id: str) -> str | None:
    from recallkeeper_mcp.client_policy import get_policy

    try:
        val = getattr(get_policy(client_id), "principal", None)
    except Exception:  # noqa: BLE001 - unconfigured fleet policy defaults to None
        return None
    return val if isinstance(val, str) and val.strip() else None


def _row_to_dict(row: Any, description: Sequence[Any] | None = None) -> dict[str, Any]:
    if isinstance(row, dict):
        return dict(row)
    if hasattr(row, "keys"):
        return {k: row[k] for k in row.keys()}
    if description is not None:
        return {str(col[0]): row[i] for i, col in enumerate(description)}
    raise TypeError(f"Unsupported database row type: {type(row).__name__}")


def _to_pg_placeholders(sql: str) -> str:
    return sql.replace("?", "%s")


def _exact_branch_set(tags: Sequence[str]) -> frozenset[str]:
    return frozenset(
        t.strip().lower() for t in tags if t.strip().lower().startswith("branch:")
    )


def _pg_exact_branch_sql(tags: Sequence[str]) -> tuple[str, list[Any]]:
    btags = sorted(_exact_branch_set(tags))
    if not btags:
        return (
            " AND NOT EXISTS ("
            "SELECT 1 FROM jsonb_array_elements_text(m.tags) t "
            "WHERE LEFT(LOWER(t), 7) = 'branch:')",
            [],
        )
    marks = ",".join("%s" for _ in btags)
    return (
        " AND COALESCE(("
        "SELECT ARRAY_AGG(DISTINCT LOWER(t) ORDER BY LOWER(t)) "
        "FROM jsonb_array_elements_text(m.tags) t "
        "WHERE LEFT(LOWER(t), 7) = 'branch:'"
        f"), ARRAY[]::text[]) = ARRAY[{marks}]::text[]",
        btags,
    )


def _pg_visibility_sql(
    viewer: str | None, client_id: str, *, report: bool = False, alias: str = "m"
) -> tuple[str, list[Any]]:
    vis = report_scope_for(viewer, client_id) if report else scope_for(viewer, client_id)
    sql, params = vis.sql_fragment(alias)
    if vis.rule is not None:
        gate_sql, gate_params = vis.rule.sql_fragment(alias, visibility_now())
        sql += gate_sql
        params = [*params, *gate_params]
    return _to_pg_placeholders(sql), params


class _PooledTxLock:
    """Reentrant write lock that binds one pooled Postgres connection for its outermost span."""

    def __init__(self, store: PostgresMemoryStore) -> None:
        self._store = store
        self._rlock = threading.RLock()
        self._depth = 0
        self._conn: Any = None
        self._owns_conn = False

    def __enter__(self) -> _PooledTxLock:
        self._rlock.acquire()
        if self._depth == 0:
            if self._store._closed:
                self._rlock.release()
                raise RuntimeError("PostgresMemoryStore is closed")
            existing = getattr(self._store._tx_local, "conn", None)
            if existing is not None:
                self._conn = existing
                self._owns_conn = False
            else:
                try:
                    self._conn = self._store.pool.acquire()
                except BaseException:
                    self._rlock.release()
                    raise
                self._store._tx_local.conn = self._conn
                self._owns_conn = True
        self._depth += 1
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        _tb: Any,
    ) -> None:
        self._depth -= 1
        if self._depth == 0:
            conn = self._conn
            owns = self._owns_conn
            self._conn = None
            self._owns_conn = False
            if owns and conn is not None:
                self._store._tx_local.conn = None
                broken = exc is not None and is_connection_error(exc)
                if not broken and exc is not None:
                    try:
                        conn.rollback()
                    except Exception:  # noqa: BLE001 - failed rollback marks conn broken
                        log.debug("Postgres tx-lock rollback failed", exc_info=True)
                        broken = True
                self._store.pool.release(conn, broken=broken)
        self._rlock.release()


class PostgresMemoryStore(PostgresOpsMixin):
    """Optional Postgres + pgvector implementation of StorageBackend."""

    def __init__(
        self,
        dsn: str,
        embeddings: EmbeddingService,
        *,
        connect_fn: Callable[[str], Any] | None = None,
        init_schema: bool = False,
        vector_dim: int = 384,
        pool_max_size: int = 10,
        pool_timeout_s: float = 30.0,
    ) -> None:
        self.vector_dim = _validate_vector_dim(vector_dim)
        validated = _validate_postgres_dsn(dsn)
        self._dsn = validated
        self._safe_dsn = _redact_dsn(validated)
        self.embeddings = embeddings
        self._tx_local = threading.local()
        self._closed = False
        self._close_lock = threading.Lock()
        self.pool = PostgresConnectionPool(
            validated,
            connect_fn=connect_fn,
            max_size=pool_max_size,
            timeout_s=pool_timeout_s,
        )
        self._lock = _PooledTxLock(self)
        # Warm one connection eagerly so bad credentials/DSN fail fast on startup
        # without retaining a stale reference after pool eviction.
        with self.pool.connection():
            pass
        if init_schema:
            self.init_schema()

    def __repr__(self) -> str:
        return f"PostgresMemoryStore(dsn={self._safe_dsn!r}, closed={self._closed})"

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PostgresMemoryStore is closed")

    def _active_conn(self) -> Any:
        self._ensure_open()
        conn = getattr(self._tx_local, "conn", None)
        if conn is None:
            raise RuntimeError(
                "No active Postgres connection; acquire _lock or _acquire_read_conn() first."
            )
        return conn

    @contextmanager
    def _acquire_read_conn(self) -> Iterator[Any]:
        """Borrow a pooled connection for read-only queries without blocking on the write lock."""
        self._ensure_open()
        existing = getattr(self._tx_local, "conn", None)
        if existing is not None:
            yield existing
            return
        with self.pool.connection() as conn:
            self._tx_local.conn = conn
            try:
                yield conn
            finally:
                self._tx_local.conn = None

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        conn = self._active_conn()
        cur = conn.cursor()
        cur.execute(sql, tuple(params))
        return cur

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        self._ensure_open()
        if getattr(self._tx_local, "conn", None) is not None:
            cur = self._execute(sql, params)
            rows = cur.fetchall()
            desc = getattr(cur, "description", None)
            return [_row_to_dict(r, desc) for r in rows]
        with self.pool.connection() as conn:
            cur = conn.cursor()
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()
            desc = getattr(cur, "description", None)
            return [_row_to_dict(r, desc) for r in rows]

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        self._ensure_open()
        if getattr(self._tx_local, "conn", None) is not None:
            cur = self._execute(sql, params)
            row = cur.fetchone()
            if row is None:
                return None
            return _row_to_dict(row, getattr(cur, "description", None))
        with self.pool.connection() as conn:
            cur = conn.cursor()
            cur.execute(sql, tuple(params))
            row = cur.fetchone()
            if row is None:
                return None
            return _row_to_dict(row, getattr(cur, "description", None))

    def _commit(self) -> None:
        self._active_conn().commit()

    def _rollback(self) -> None:
        conn = getattr(self._tx_local, "conn", None)
        if conn is None:
            return
        try:
            conn.rollback()
        except Exception:  # noqa: BLE001 - best-effort rollback
            log.debug("Postgres rollback failed", exc_info=True)

    def init_schema(self) -> None:
        with self._lock:
            try:
                self._execute(postgres_schema_sql(self.vector_dim))
                self._execute(
                    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS use_count INTEGER NOT NULL DEFAULT 0"
                )
                self._execute(
                    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS last_used_at TEXT"
                )
                self._execute(
                    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS valid_from TEXT"
                )
                self._execute(
                    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS valid_until TEXT"
                )
                self._commit()
            except Exception:
                self._rollback()
                raise

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self.pool.close()

    def _can_view(self, row: dict[str, Any], viewer: str | None, client_id: str) -> bool:
        vis = scope_for(viewer, client_id)
        if not vis.allows(str(row.get("sensitivity") or "normal"), row.get("source_bot")):
            return False
        if vis.rule is None:
            return True
        return vis.rule.allows(row, visibility_now())

    def _check_write_scope(self, where: WriteScope, client_id: str) -> None:
        if where.scope == "project":
            allowed = _projects_of(client_id)
            if allowed is not None and where.key not in allowed:
                raise ScopeError(f"This token may not write to project {where.key!r}.")
        elif where.scope == "team":
            allowed_teams = _teams_of(client_id)
            if allowed_teams is not None and where.key not in allowed_teams:
                raise ScopeError(f"This token may not write to team {where.key!r}.")

    @staticmethod
    def _memory_item(
        row: dict[str, Any],
        *,
        score: float | None = None,
        cosine: float | None = None,
        matched_by: str | None = None,
    ) -> dict[str, Any]:
        item: dict[str, Any] = {
            "id": row["id"],
            "content": (
                decrypt_content(str(row["content"]), memory_id=str(row["id"]))
                if isinstance(row.get("content"), str) and is_encrypted(row["content"])
                else row["content"]
            ),
            "kind": "note" if row.get("note") else row["kind"],
            "source_bot": row["source_bot"],
            "subject": row.get("subject"),
            "tags": _parse_tags_value(row.get("tags")),
            "provenance": row.get("provenance", "bot_inferred"),
            "source_ref": row.get("source_ref"),
            "created_at": row["created_at"],
            "event_date": row.get("event_date"),
            "event_date_source": row.get("event_date_source"),
            "sensitivity": row.get("sensitivity", "normal"),
            "superseded": row.get("superseded_by") is not None,
            "scope": row.get("scope") or "shared",
        }
        if item["scope"] == "project" and row.get("scope_key") is not None:
            item["project"] = row["scope_key"]
        if item["scope"] == "team" and row.get("scope_key") is not None:
            item["team"] = row["scope_key"]
        if row.get("expires_at") is not None:
            item["expires_at"] = row["expires_at"]
        if row.get("valid_from") is not None:
            item["valid_from"] = row["valid_from"]
        if row.get("valid_until") is not None:
            item["valid_until"] = row["valid_until"]
        if matched_by is not None:
            item["matched_by"] = matched_by
        if score is not None:
            item["score"] = score
        if cosine is not None:
            item["cosine"] = cosine
        return item

    def _same_scope_sql(self, where: WriteScope, bot: str) -> tuple[str, list[Any]]:
        sql = " AND m.scope = %s AND m.scope_key IS NOT DISTINCT FROM %s"
        params: list[Any] = [where.scope, where.key]
        if where.scope in ("private", "session"):
            slugs = author_match_slugs(bot)
            marks = ",".join("%s" for _ in slugs)
            sql += f" AND m.source_bot IN ({marks})"
            params.extend(slugs)
        return sql, params

    def _resolve_entity_id(self, ref: str) -> str | None:
        from recallkeeper_mcp.entities import norm_text

        cleaned = ref.strip()
        key = norm_text(cleaned)
        if not key:
            return None
        row = self._fetchone(
            "SELECT id FROM entities WHERE id = %s OR LOWER(name) = LOWER(%s) LIMIT 1",
            [cleaned, cleaned],
        )
        if row is not None:
            return str(row["id"])
        for er in self._fetchall("SELECT id, name, aliases FROM entities"):
            eid = str(er["id"])
            names = {
                eid.replace("-", " "),
                str(er.get("name") or ""),
                *_parse_tags_value(er.get("aliases")),
            }
            if key in {norm_text(n) for n in names if norm_text(n)}:
                return eid
        return None

    def _can_view_entity(self, entity_id: str, viewer: str | None, client_id: str) -> bool:
        if client_id == FLEET_CLIENT_ID:
            return True
        vis_sql, vis_params = _pg_visibility_sql(viewer, client_id)
        row = self._fetchone(
            "SELECT 1 FROM memory_entities me JOIN memories m ON m.id = me.memory_id "
            "WHERE me.entity_id = %s AND m.forgotten_at IS NULL "
            "AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
            f"{vis_sql} LIMIT 1",
            [entity_id, *vis_params],
        )
        return row is not None

    @staticmethod
    def _is_higher_authority(
        existing: dict[str, Any], effective_kind: str, new_provenance: str
    ) -> bool:
        old_prov = str(existing.get("provenance") or "bot_inferred")
        old_kind = "note" if existing.get("note") else str(existing.get("kind") or "fact")
        if new_provenance == "owner_words" and old_prov != "owner_words":
            return True
        return effective_kind in GOVERNED_KINDS and old_kind not in GOVERNED_KINDS

    def _writer_may_see_rejection(
        self, cand: dict[str, Any], bot: str | None, client_id: str
    ) -> bool:
        mid = cand.get("memory_id")
        row = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(mid)]) if mid else None
        if row is None:
            return client_id == FLEET_CLIENT_ID and resolve_viewer(bot).privileged
        return self._can_view(row, bot, client_id)

    def _refuse_rejected_pg(
        self,
        content: str,
        ch: str,
        subject: str | None,
        owner_words: bool,
        *,
        bot: str | None,
        client_id: str,
        entities: Sequence[str] = (),
        tags: Sequence[str] = (),
    ) -> None:
        hash_cands = self._fetchall(
            "SELECT * FROM rejected_values WHERE content_hash = %s AND removed_at IS NULL ORDER BY id",
            [ch],
        )
        for cand in hash_cands:
            raw_key = cand.get("subject_key")
            old: dict[str, Any] | None = None
            if raw_key:
                try:
                    parsed = json.loads(raw_key) if isinstance(raw_key, str) else raw_key
                    old = parsed if isinstance(parsed, dict) else None
                except ValueError:
                    old = None
            if old is not None and _subjects_differ(old.get("subject"), subject):
                continue
            if self._writer_may_see_rejection(cand, bot, client_id):
                raise RejectedValueError(REJECTED_SENTENCE)
        if owner_words:
            return
        value_key = value_keys(content, subject)[1]
        if value_key is None:
            return
        val_cands = self._fetchall(
            "SELECT * FROM rejected_values WHERE value_key = %s AND removed_at IS NULL ORDER BY id",
            [value_key],
        )
        if not val_cands:
            return
        ent_rows_raw = self._fetchall("SELECT id, name, aliases FROM entities")
        matcher_rows: list[tuple[str, str, list[str]]] = []
        for er in ent_rows_raw:
            raw_aliases = er.get("aliases")
            if isinstance(raw_aliases, str):
                try:
                    al = [str(a) for a in json.loads(raw_aliases)]
                except ValueError:
                    al = []
            elif isinstance(raw_aliases, list):
                al = [str(a) for a in raw_aliases]
            else:
                al = []
            matcher_rows.append((str(er["id"]), str(er["name"]), al))
        linked = set(entities)
        if matcher_rows:
            linked.update(
                EntityMatcher.from_rows(matcher_rows).match(
                    memory_haystack(content, subject, list(tags))
                )
            )
        new_subject_key = value_keys(content, subject, sorted(linked))[0]
        if new_subject_key is None:
            return
        new_obj = json.loads(new_subject_key)
        for cand in val_cands:
            raw_key = cand.get("subject_key")
            old = None
            if raw_key:
                try:
                    parsed = json.loads(raw_key) if isinstance(raw_key, str) else raw_key
                    old = parsed if isinstance(parsed, dict) else None
                except ValueError:
                    old = None
            if old is None or _subjects_differ(old.get("subject"), new_obj["subject"]):
                continue
            if old.get("words") != new_obj["words"] or old.get("entities", []) != new_obj["entities"]:
                continue
            if self._writer_may_see_rejection(cand, bot, client_id):
                raise RejectedValueError(REJECTED_SENTENCE)

    def remember_detailed(
        self,
        content: str,
        kind: str,
        source_bot: str,
        tags: list[str] | None = None,
        subject: str | None = None,
        supersedes_id: str | None = None,
        created_at: str | None = None,
        entities: list[str] | None = None,
        provenance: str | None = None,
        source_ref: str | None = None,
        enforce: bool = True,
        event_date: str | None = None,
        sensitivity: str | None = None,
        client_id: str = "fleet",
        *,
        vector: Any = None,
        written_by: str | None = None,
        entity_link_source: str = "manual",
        write_scope: WriteScope | None = None,
        principal: str | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
        _inherited_entity_ids: Sequence[str] = (),
        _commit: bool = True,
    ) -> dict[str, Any]:
        from recallkeeper_mcp.store import FUTURE_CREATED_AT_SLACK

        if kind != "note":
            parse_kind(kind)
        bot = require_bot(source_bot)
        where = write_scope or WriteScope()
        self._check_write_scope(where, client_id)
        if event_date:
            event_date = parse_iso_date(event_date)
        tag_list = parse_tags(tags)
        tag_vf, tag_vu = extract_validity_from_tags(tag_list)
        vf, vu = validate_validity(
            valid_from if valid_from is not None else tag_vf,
            valid_until if valid_until is not None else tag_vu,
        )
        ref = source_ref.strip() if source_ref and source_ref.strip() else None
        check_no_secrets(content, subject, " ".join(tag_list))
        check_no_secrets(ref, cards=False)
        decision = decide_kind(kind, provenance, ref, bot, enforce)
        warnings: list[str] = list(decision.warnings)
        asked_sens = parse_sensitivity(sensitivity) if sensitivity else None
        auto_sens = classify(content, subject, [*tag_list, ref] if ref else tag_list)

        sens = asked_sens if asked_sens and rank(asked_sens) > rank(auto_sens) else auto_sens
        sens_source = "explicit" if (asked_sens and sens == asked_sens and rank(asked_sens) > rank(auto_sens)) else "auto"
        if not created_at:
            ts = utc_now_iso()
            event_basis = ts
        else:
            event_basis = parse_created_at(created_at).isoformat()
            ts = normalize_created_at(created_at)
            now_ts = utc_now_iso()
            if datetime.fromisoformat(ts) > datetime.fromisoformat(now_ts) + FUTURE_CREATED_AT_SLACK:
                warnings.append(
                    f"created_at {ts} is in the future, so the row was stored with the time it "
                    f"was written ({now_ts}) instead"
                )
                ts = now_ts
                event_basis = now_ts
        ev_date, ev_src = resolve_event_date(content, event_basis, event_date)
        ch = content_hash(content)
        resolved_principal = principal if principal is not None else _policy_principal(client_id)

        vec_literal: str | None = None
        if vector is None and self.embeddings.enabled:
            vector = self.embeddings.embed_one(content)
        if vector is not None:
            vec_literal = _format_vector_literal(vector, expected_dim=self.vector_dim)

        with self._lock:
            try:
                old: dict[str, Any] | None = None
                if supersedes_id:
                    old = self._fetchone(
                        "SELECT * FROM memories WHERE id = %s FOR UPDATE", [supersedes_id]
                    )
                    if old is None or old.get("forgotten_at") or not self._can_view(old, bot, client_id):
                        raise ValueError(f"Memory not found: {supersedes_id}")
                    if old.get("superseded_by"):
                        raise ValueError(f"Memory already superseded: {supersedes_id}")
                    if old.get("legal_hold"):
                        raise ValueError(
                            f"Memory {supersedes_id} is under legal hold and cannot be superseded"
                        )
                    old_sens = str(old.get("sensitivity") or "normal")
                    if rank(old_sens) > rank(sens):
                        sens = old_sens
                        sens_source = "inherited"

                resolved_entities: list[str] = []
                for ref_ent in entities or ():
                    eid = self._resolve_entity_id(str(ref_ent))
                    if eid is None or not self._can_view_entity(eid, bot, client_id):
                        if client_id == FLEET_CLIENT_ID:
                            vis_ids = [
                                str(r["id"])
                                for r in self._fetchall("SELECT id FROM entities ORDER BY id")
                            ]
                        else:
                            vis_ids = sorted(self._visible_entity_ids(bot, client_id))
                        valid = ", ".join(vis_ids)
                        raise ValueError(
                            f"Unknown entity {ref_ent!r}. Valid entities: {valid}. "
                            "Use add_entity to create one."
                        )
                    if eid not in resolved_entities:
                        resolved_entities.append(eid)

                owner_flag = decision.provenance == "owner_words" and owner_level(client_id)
                self._refuse_rejected_pg(
                    content,
                    ch,
                    subject,
                    owner_flag,
                    bot=bot,
                    client_id=client_id,
                    entities=[*resolved_entities, *(str(e) for e in _inherited_entity_ids)],
                    tags=tag_list,
                )

                cur_scope = current_call_scope()
                with call_scope(
                    where.key if where.scope == "project" else cur_scope.project,
                    where.key if where.scope == "session" else cur_scope.session,
                    where.key if where.scope == "team" else cur_scope.team,
                ):
                    vis_sql, vis_params = _pg_visibility_sql(bot, client_id)
                same_sql, same_params = self._same_scope_sql(where, bot)
                if where.scope == "project" and where.key:
                    branch_dup_sql, branch_dup_params = _pg_exact_branch_sql(tag_list)
                    dup_rows = self._fetchall(
                        "SELECT m.* FROM memories m "
                        "WHERE m.content_hash = %s AND m.forgotten_at IS NULL "
                        "AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
                        f"{vis_sql}{same_sql}{branch_dup_sql} ORDER BY m.created_at, m.id",
                        [ch, *vis_params, *same_params, *branch_dup_params],
                    )
                    want_bset = _exact_branch_set(tag_list)
                    existing = next(
                        (
                            r
                            for r in dup_rows
                            if _exact_branch_set(_json_list(r.get("tags"))) == want_bset
                        ),
                        None,
                    )
                else:
                    existing = self._fetchone(
                        "SELECT m.* FROM memories m "
                        "WHERE m.content_hash = %s AND m.forgotten_at IS NULL "
                        "AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
                        f"{vis_sql}{same_sql} ORDER BY m.created_at, m.id LIMIT 1",
                        [ch, *vis_params, *same_params],
                    )
                replaces: dict[str, Any] | None = None
                if existing is not None and not supersedes_id:
                    higher = self._is_higher_authority(
                        existing, decision.effective_kind, decision.provenance
                    )
                    if higher:
                        if existing.get("legal_hold"):
                            raise ValueError(
                                f"Memory {existing['id']} is under legal hold and cannot be superseded"
                            )
                        replaces = existing
                        old_sens = str(existing.get("sensitivity") or "normal")
                        if rank(old_sens) > rank(sens):
                            sens = old_sens
                            sens_source = "inherited"
                    else:
                        if _commit:
                            self._commit()
                        return {
                            "id": existing["id"],
                            "duplicate": True,
                            "kind": "note" if existing.get("note") else existing["kind"],
                            "provenance": existing.get("provenance", "bot_inferred"),
                            "downgraded_from": existing.get("requested_kind") if existing.get("note") else None,
                            "warnings": [f"already stored as {existing['id']}"],
                            "entities": resolved_entities,
                            "sensitivity": existing.get("sensitivity", "normal"),
                            "event_date": existing.get("event_date"),
                            "event_date_source": existing.get("event_date_source"),
                            "scope": existing.get("scope") or "shared",
                            "expires_at": existing.get("expires_at"),
                        }

                memory_id = str(uuid.uuid4())
                stored_content = (
                    encrypt_content(content, memory_id=memory_id)
                    if should_encrypt_sensitivity(sens)
                    else content
                )
                self._execute(
                    "INSERT INTO memories ("
                    "id, content, kind, source_bot, source_bot_raw, subject, tags, content_hash, "
                    "created_at, provenance, source_ref, note, requested_kind, event_date, "
                    "event_date_source, sensitivity, sensitivity_source, written_by, scope, "
                    "scope_key, expires_at, valid_from, valid_until, principal, embedding"
                    ") VALUES ("
                    "%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s, %s, %s::vector"
                    ")",
                    [
                        memory_id, stored_content, decision.stored_kind, bot, source_bot, subject,
                        json.dumps(tag_list), ch, ts, decision.provenance, ref, decision.note,
                        decision.requested_kind, ev_date, ev_src, sens, sens_source,
                        written_by or client_id, where.scope, where.key, where.expires_at,
                        vf, vu, resolved_principal, vec_literal,
                    ],
                )
                supersede_targets: list[str] = []
                if supersedes_id:
                    supersede_targets.append(supersedes_id)
                if replaces is not None and str(replaces["id"]) != supersedes_id:
                    supersede_targets.append(str(replaces["id"]))
                for target_id in supersede_targets:
                    cur = self._execute(
                        "UPDATE memories SET superseded_by = %s "
                        "WHERE id = %s AND superseded_by IS NULL AND legal_hold = 0",
                        [memory_id, target_id],
                    )
                    rc = getattr(cur, "rowcount", None)
                    if isinstance(rc, int) and rc >= 0 and rc != 1:
                        raise ValueError(f"Failed to supersede memory: {target_id}")
                for eid in resolved_entities:
                    self._execute(
                        "INSERT INTO memory_entities (memory_id, entity_id, source, created_at) "
                        "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                        [memory_id, eid, entity_link_source, ts],
                    )
                for eid in _inherited_entity_ids:
                    self._execute(
                        "INSERT INTO memory_entities (memory_id, entity_id, source, created_at) "
                        "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                        [memory_id, str(eid), "inherited", ts],
                    )
                linked_for_rel = list(dict.fromkeys([*resolved_entities, *(str(e) for e in _inherited_entity_ids)]))
                if len(linked_for_rel) >= 2 or any(t.lower().startswith("rel:") for t in tag_list):
                    raw_ents = self._fetchall("SELECT id, name, aliases FROM entities")
                    mrows = [
                        (str(er["id"]), str(er["name"]), _parse_tags_value(er.get("aliases")))
                        for er in raw_ents
                    ]
                    matcher = EntityMatcher.from_rows(mrows) if mrows else None
                    for src_e, rel_p, tgt_e in extract_relations_for_memory(
                        content, tag_list, linked_for_rel, matcher
                    ):
                        self._execute(
                            "INSERT INTO entity_relations ("
                            "id, source_entity, relation, target_entity, memory_id, "
                            "valid_from, valid_until, weight, created_at"
                            ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                            "ON CONFLICT DO NOTHING",
                            [str(uuid.uuid4()), src_e, rel_p, tgt_e, memory_id, vf, vu, 1.0, ts],
                        )
                if _commit:
                    self._commit()
            except Exception:
                if _commit:
                    self._rollback()
                raise
        all_entities = list(dict.fromkeys([*resolved_entities, *(str(e) for e in _inherited_entity_ids)]))
        result_out: dict[str, Any] = {
            "id": memory_id,
            "duplicate": False,
            "kind": decision.effective_kind,
            "provenance": decision.provenance,
            "downgraded_from": decision.requested_kind if decision.downgraded else None,
            "warnings": warnings,
            "entities": all_entities,
            "sensitivity": sens,
            "event_date": ev_date,
            "event_date_source": ev_src,
            "scope": where.scope,
            "expires_at": where.expires_at,
        }
        if vf is not None:
            result_out["valid_from"] = vf
        if vu is not None:
            result_out["valid_until"] = vu
        return result_out

    def supersede_detailed(
        self,
        old_id: str,
        new_content: str,
        source_bot: str,
        kind: str | None = None,
        tags: list[str] | None = None,
        subject: str | None = None,
        provenance: str | None = None,
        source_ref: str | None = None,
        client_id: str = "fleet",
        *,
        principal: str | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
    ) -> dict[str, Any]:
        bot = require_bot(source_bot)
        with self._lock:
            old = self._fetchone("SELECT * FROM memories WHERE id = %s", [old_id])
            if old is None or old.get("forgotten_at") or not self._can_view(old, bot, client_id):
                raise ValueError(f"Memory not found: {old_id}")
            if old.get("legal_hold"):
                raise ValueError(f"Memory {old_id} is under legal hold and cannot be superseded")
            old_ent_rows = self._fetchall(
                "SELECT entity_id FROM memory_entities WHERE memory_id = %s ORDER BY entity_id",
                [old_id],
            )
        inherited_entities = [str(r["entity_id"]) for r in old_ent_rows]
        old_kind = "note" if old.get("note") else str(old["kind"])
        use_tags = tags if tags is not None else _parse_tags_value(old.get("tags"))
        use_principal = (
            principal if principal is not None else (_policy_principal(client_id) or old.get("principal"))
        )
        return self.remember_detailed(
            new_content,
            kind or old_kind,
            source_bot,
            tags=use_tags,
            subject=subject if subject is not None else old.get("subject"),
            supersedes_id=old_id,
            provenance=provenance,
            source_ref=source_ref,
            sensitivity=str(old.get("sensitivity") or "normal"),
            client_id=client_id,
            write_scope=WriteScope.from_row(old),
            principal=use_principal,
            valid_from=valid_from,
            valid_until=valid_until,
            _inherited_entity_ids=inherited_entities,
        )

    def forget(
        self,
        memory_id: str,
        reason: str,
        source_bot: str,
        client_id: str = "fleet",
        *,
        rejected: bool = False,
    ) -> dict[str, bool]:
        from recallkeeper_mcp.client_policy import owner_level
        from recallkeeper_mcp.rejections import value_keys

        check_no_secrets(reason)
        bot = require_bot(source_bot)
        may_reject = bool(rejected and owner_level(client_id))
        with self._lock:
            try:
                row = self._fetchone("SELECT * FROM memories WHERE id = %s", [memory_id])
                if row is None or not self._can_view(row, bot, client_id):
                    raise ValueError(f"Memory not found: {memory_id}")
                if row.get("legal_hold"):
                    raise ValueError(f"Memory {memory_id} is under legal hold and cannot be deleted")
                now = utc_now_iso()
                if may_reject:
                    raw_c = str(row["content"])
                    plain_c = decrypt_content(raw_c, memory_id=str(memory_id)) if is_encrypted(raw_c) else raw_c
                    ch = str(row.get("content_hash") or content_hash(plain_c))
                    ent_rows = self._fetchall(
                        "SELECT entity_id FROM memory_entities WHERE memory_id = %s ORDER BY entity_id",
                        [memory_id],
                    )
                    subj_key, val_key = value_keys(
                        plain_c,
                        row.get("subject"),
                        [str(r["entity_id"]) for r in ent_rows],
                    )
                    if subj_key is None:
                        subj_key = json.dumps(
                            {"subject": (str(row.get("subject") or "")).strip().lower()},
                            sort_keys=True,
                        )
                    key = f"{ch}:{subj_key}:{val_key or ''}"
                    self._execute(
                        "INSERT INTO rejected_values ("
                        "key, content_hash, subject_key, value_key, memory_id, reason, created_at, "
                        "created_by, written_by"
                        ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                        "ON CONFLICT (key) DO UPDATE SET "
                        "reason = EXCLUDED.reason, removed_at = NULL, removed_by = NULL",
                        [key, ch, subj_key, val_key, memory_id, reason, now, bot, client_id],
                    )
                self._execute(
                    "UPDATE memories SET forgotten_at = %s, forget_reason = %s, "
                    "forget_source_bot = %s, forget_source_bot_raw = %s, "
                    "forget_written_by = %s WHERE id = %s",
                    [now, reason, bot, source_bot, client_id, memory_id],
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {"rejected": may_reject}

    def _filter_sql(
        self,
        kind: str | None = None,
        tags: list[str] | None = None,
        subject: str | None = None,
    ) -> tuple[str, list[Any]]:
        parts: list[str] = []
        params: list[Any] = []
        if kind:
            if kind == "note":
                parts.append(" AND m.note = 1")
            else:
                parse_kind(kind)
                parts.append(" AND m.kind = %s AND m.note = 0")
                params.append(kind)
        if subject and subject.strip():
            parts.append(" AND LOWER(COALESCE(m.subject, '')) = %s")
            params.append(subject.strip().lower())
        for tag in parse_tags(tags):
            parts.append(" AND m.tags @> %s::jsonb")
            params.append(json.dumps([tag]))
        return "".join(parts), params

    @staticmethod
    def _row_matches_filter(
        row: dict[str, Any],
        *,
        kind: str | None = None,
        tags: list[str] | None = None,
        subject: str | None = None,
    ) -> bool:
        if kind:
            if kind == "note":
                if not row.get("note"):
                    return False
            elif row.get("note") or str(row.get("kind") or "") != kind:
                return False
        if subject and subject.strip():
            if str(row.get("subject") or "").strip().lower() != subject.strip().lower():
                return False
        if tags:
            row_tags = {t.lower() for t in _json_list(row.get("tags"))}
            for tag in parse_tags(tags):
                if tag not in row_tags:
                    return False
        return True

    def recall(
        self,
        query: str,
        limit: int = 10,
        kind: str | None = None,
        tags: list[str] | None = None,
        subject: str | None = None,
        include_superseded: bool = False,
        entity: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
        *,
        min_cosine: float | None = None,
        floor: RecallFloor | None = None,
        include_hidden: bool = False,
        as_of: str | date | None = None,
    ) -> list[dict[str, Any]]:
        del floor  # pgvector orders by cosine distance directly with optional min_cosine
        k = max(1, min(int(limit), 100))
        resolved_as_of = normalize_as_of(as_of)
        cleaned_tags: list[str] = []
        for raw_t in tags or []:
            ts_val = str(raw_t).strip()
            if ts_val.lower().startswith("as-of:"):
                parsed_tag = parse_iso_date(ts_val[6:].strip())
                if resolved_as_of is not None and resolved_as_of != parsed_tag:
                    raise ValueError(
                        f"Conflicting as-of dates: {resolved_as_of!r} and {parsed_tag!r}."
                    )
                resolved_as_of = parsed_tag
                continue
            cleaned_tags.append(raw_t)
        as_of_day = resolved_as_of
        today_iso = _today_iso()
        vis_sql, vis_params = _pg_visibility_sql(viewer, client_id)
        user_flt_sql, user_flt_params = self._filter_sql(
            kind=kind, tags=cleaned_tags or None, subject=subject
        )
        flt_sql = user_flt_sql
        flt_params = list(user_flt_params)
        active = "m.forgotten_at IS NULL"
        if not include_hidden:
            active += " AND m.hidden_by IS NULL"
        temp_sql, temp_params = _pg_temporal_sql(
            as_of_day, today_iso, include_superseded=include_superseded
        )

        vec_rows: list[dict[str, Any]] = []
        fts_rows: list[dict[str, Any]] = []
        graph_scores: dict[str, float] = {}
        graph_rows: dict[str, dict[str, Any]] = {}
        qvec: Any = None
        if self.embeddings.enabled and query.strip():
            qvec = self.embeddings.embed_one(query)
        with self._acquire_read_conn():
            resolved_eid: str | None = None
            if entity and entity.strip():
                resolved_eid = self._resolve_entity_id(entity)
                if resolved_eid is None or not self._can_view_entity(
                    resolved_eid, viewer, client_id
                ):
                    raise ValueError(f"Unknown entity {entity!r}")
                flt_sql += (
                    " AND EXISTS (SELECT 1 FROM memory_entities me "
                    "WHERE me.memory_id = m.id AND me.entity_id = %s)"
                )
                flt_params.append(resolved_eid)
            where_sql = f"{active}{temp_sql}{vis_sql}{flt_sql}"
            base_params = [*temp_params, *vis_params, *flt_params]
            if qvec is not None:
                vec_lit = _format_vector_literal(qvec, expected_dim=self.vector_dim)
                if vec_lit is not None:
                    vec_rows = self._fetchall(
                        "SELECT m.*, 1 - (m.embedding <=> %s::vector) AS cosine "
                        f"FROM memories m WHERE {where_sql} AND m.embedding IS NOT NULL "
                        "ORDER BY m.embedding <=> %s::vector LIMIT %s",
                        [vec_lit, *base_params, vec_lit, k * 4],
                    )
            if query.strip():
                fts_rows = self._fetchall(
                    "SELECT m.*, ts_rank_cd(m.tsv, plainto_tsquery('english', %s)) AS rank "
                    f"FROM memories m WHERE {where_sql} "
                    "AND m.tsv @@ plainto_tsquery('english', %s) "
                    "ORDER BY rank DESC, m.created_at DESC LIMIT %s",
                    [query, *base_params, query, k * 4],
                )
                if load_keyring() is not None:
                    import re as _re

                    q_low = " ".join(query.lower().split())
                    q_toks = [tok for tok in _re.findall(r"[a-z0-9_]+", q_low) if len(tok) >= 2]
                    seen_fts = {str(r["id"]) for r in fts_rows}
                    enc_rows = self._fetchall(
                        f"SELECT m.* FROM memories m WHERE {where_sql} "
                        "AND m.content LIKE %s ORDER BY m.created_at DESC, m.id LIMIT %s",
                        [*base_params, "rkenc:v1:%", 500],
                    )
                    for er in enc_rows:
                        emid = str(er["id"])
                        if emid in seen_fts:
                            continue
                        eraw = str(er.get("content") or "")
                        if not is_encrypted(eraw):
                            continue
                        pt_low = decrypt_content(eraw, memory_id=emid).lower()
                        if q_low in pt_low or (q_toks and all(tok in pt_low for tok in q_toks)):
                            fts_rows.append({**er, "rank": 0.5})
                            seen_fts.add(emid)
            if resolved_eid is not None:
                graph_scores = self.graph_candidate_memory_ids(
                    [resolved_eid],
                    hops=2,
                    as_of=as_of_day,
                    viewer=viewer,
                    client_id=client_id,
                    limit=max(20, k * 2),
                )
                for gid in graph_scores:
                    grow = self._fetchone(
                        f"SELECT m.* FROM memories m WHERE m.id = %s{user_flt_sql}",
                        [gid, *user_flt_params],
                    )
                    if (
                        grow is not None
                        and self._can_view(grow, viewer, client_id)
                        and self._row_matches_filter(
                            grow, kind=kind, tags=cleaned_tags or None, subject=subject
                        )
                    ):
                        graph_rows[gid] = grow

            def _pg_row_temporal_ok(r: dict[str, Any]) -> bool:
                if r.get("forgotten_at") is not None:
                    return False
                if not include_hidden and r.get("hidden_by") is not None:
                    return False
                vf = r.get("valid_from")
                vu = r.get("valid_until")
                sup = r.get("superseded_by")
                if as_of_day is None:
                    if not include_superseded and sup is not None:
                        return False
                    if not include_superseded and is_currently_expired_validity(vu, today_iso):
                        return False
                    return True
                if str(r.get("created_at") or "")[:10] > as_of_day:
                    return False
                if sup is not None:
                    succ = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(sup)])
                    if succ is None or str(succ.get("created_at") or "")[:10] <= as_of_day:
                        return False
                return is_valid_at(vf, vu, as_of_day)

            vec_rows = [r for r in vec_rows if _pg_row_temporal_ok(r)]
            fts_rows = [r for r in fts_rows if _pg_row_temporal_ok(r)]
            graph_rows = {gid: r for gid, r in graph_rows.items() if _pg_row_temporal_ok(r)}

        by_id: dict[str, dict[str, Any]] = {}
        rrf: dict[str, float] = {}
        cos_map: dict[str, float] = {}
        match_sets: dict[str, set[str]] = {}
        for rank_idx, row in enumerate(vec_rows, start=1):
            mid = str(row["id"])
            raw_cos = row.get("cosine")
            cos = 0.0 if raw_cos is None else float(raw_cos)
            if not math.isfinite(cos):
                continue
            if min_cosine is not None and cos < min_cosine:
                continue
            by_id.setdefault(mid, row)
            rrf[mid] = rrf.get(mid, 0.0) + 1.0 / (_RRF_K + rank_idx)
            cos_map[mid] = cos
            match_sets.setdefault(mid, set()).add("semantic")
        for rank_idx, row in enumerate(fts_rows, start=1):
            mid = str(row["id"])
            by_id.setdefault(mid, row)
            rrf[mid] = rrf.get(mid, 0.0) + 1.0 / (_RRF_K + rank_idx)
            match_sets.setdefault(mid, set()).add("keyword")
        for gid, gweight in graph_scores.items():
            grow_opt = graph_rows.get(gid)
            if grow_opt is None:
                continue
            by_id.setdefault(gid, grow_opt)
            rrf[gid] = rrf.get(gid, 0.0) + 0.12 * gweight
            match_sets.setdefault(gid, set()).add("graph")

        ordered = sorted(
            rrf,
            key=lambda mid: (rrf[mid], str(by_id[mid].get("created_at") or "")),
            reverse=True,
        )[:k]
        out: list[dict[str, Any]] = []
        for mid in ordered:
            sources = match_sets[mid]
            matched_by = (
                "both"
                if {"semantic", "keyword"} <= sources
                else ("semantic" if "semantic" in sources else ("keyword" if "keyword" in sources else "graph"))
            )
            out.append(
                self._memory_item(
                    by_id[mid],
                    score=round(rrf[mid], 6),
                    cosine=cos_map.get(mid),
                    matched_by=matched_by,
                )
            )
        return out

    def decisions(
        self,
        subject: str | None = None,
        since: str | None = None,
        limit: int = 50,
        only_owner_words: bool = False,
        viewer: str | None = None,
        client_id: str = "fleet",
        *,
        as_of: str | date | None = None,
    ) -> list[dict[str, Any]]:
        k = max(1, min(int(limit), 200))
        as_of_day = normalize_as_of(as_of)
        today_iso = _today_iso()
        vis_sql, vis_params = _pg_visibility_sql(viewer, client_id)
        flt_sql, flt_params = self._filter_sql(subject=subject)
        temp_sql, temp_params = _pg_temporal_sql(as_of_day, today_iso)
        sql = (
            "SELECT m.* FROM memories m "
            "WHERE m.forgotten_at IS NULL AND m.hidden_by IS NULL "
            "AND m.note = 0 AND m.kind IN ('decision', 'rule')"
            f"{temp_sql}{vis_sql}{flt_sql}"
        )
        params: list[Any] = [*temp_params, *vis_params, *flt_params]
        if only_owner_words:
            sql += " AND m.provenance = 'owner_words'"
        if since:
            sql += " AND m.created_at >= %s"
            params.append(normalize_created_at(since))
        sql += " ORDER BY m.created_at DESC, m.id LIMIT %s"
        params.append(k)
        with self._acquire_read_conn():
            rows = self._fetchall(sql, params)
            filtered: list[dict[str, Any]] = []
            for r in rows:
                vf = r.get("valid_from")
                vu = r.get("valid_until")
                sup = r.get("superseded_by")
                if as_of_day is None:
                    if is_currently_expired_validity(vu, today_iso):
                        continue
                else:
                    if str(r.get("created_at") or "")[:10] > as_of_day:
                        continue
                    if sup is not None:
                        succ = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(sup)])
                        if succ is None or str(succ.get("created_at") or "")[:10] <= as_of_day:
                            continue
                    if not is_valid_at(vf, vu, as_of_day):
                        continue
                filtered.append(r)
        return [self._memory_item(r) for r in filtered]

    def history(
        self,
        memory_id: str,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> list[dict[str, Any]]:
        with self._acquire_read_conn():
            start = self._fetchone("SELECT * FROM memories WHERE id = %s", [memory_id])
            if start is None or not self._can_view(start, viewer, client_id):
                raise ValueError(f"Memory not found: {memory_id}")
            chain: dict[str, dict[str, Any]] = {str(start["id"]): start}
            # Walk forward stopping at unreadable rows.
            cur = start
            while cur.get("superseded_by"):
                nxt_id = str(cur["superseded_by"])
                if nxt_id in chain:
                    break
                nxt = self._fetchone("SELECT * FROM memories WHERE id = %s", [nxt_id])
                if nxt is None or not self._can_view(nxt, viewer, client_id):
                    break
                chain[nxt_id] = nxt
                cur = nxt
            # Walk backward stopping at unreadable rows.
            queue = [str(start["id"])]
            while queue:
                tid = queue.pop()
                preds = self._fetchall("SELECT * FROM memories WHERE superseded_by = %s", [tid])
                for pred in preds:
                    pid = str(pred["id"])
                    if pid in chain or not self._can_view(pred, viewer, client_id):
                        continue
                    chain[pid] = pred
                    queue.append(pid)
        ordered = sorted(chain.values(), key=lambda r: (str(r["created_at"]), str(r["id"])))
        out: list[dict[str, Any]] = []
        for r in ordered:
            item = self._memory_item(r)
            succ = r.get("superseded_by")
            item["superseded"] = succ is not None and str(succ) in chain
            out.append(item)
        return out

    def stats(self, viewer: str | None = None, client_id: str = "fleet") -> dict[str, Any]:
        vis_sql, vis_params = _pg_visibility_sql(viewer, client_id, report=True)
        with self._acquire_read_conn():
            row = self._fetchone(
                "SELECT COUNT(*) AS total, "
                "COUNT(*) FILTER (WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL) AS active "
                f"FROM memories m WHERE TRUE{vis_sql}",
                vis_params,
            )
            by_kind_rows = self._fetchall(
                "SELECT CASE WHEN m.note = 1 THEN 'note' ELSE m.kind END AS kind, COUNT(*) AS cnt "
                f"FROM memories m WHERE m.forgotten_at IS NULL{vis_sql} "
                "GROUP BY 1",
                vis_params,
            )
            meta_rows = self._fetchall(
                "SELECT m.source_bot, m.provenance, m.sensitivity, (m.embedding IS NULL) AS no_vec "
                f"FROM memories m WHERE m.forgotten_at IS NULL{vis_sql}",
                vis_params,
            )
            by_bot: dict[str, int] = {}
            by_provenance: dict[str, int] = {}
            by_sensitivity: dict[str, int] = {}
            embeddings_missing = 0
            for mr in meta_rows:
                b_key = str(mr.get("source_bot") or "")
                p_key = str(mr.get("provenance") or "bot_inferred")
                s_key = str(mr.get("sensitivity") or "normal")
                by_bot[b_key] = by_bot.get(b_key, 0) + 1
                by_provenance[p_key] = by_provenance.get(p_key, 0) + 1
                by_sensitivity[s_key] = by_sensitivity.get(s_key, 0) + 1
                if mr.get("no_vec"):
                    embeddings_missing += 1
            pending_rows = self._fetchall("SELECT * FROM pending_review WHERE status = 'pending'")
            pending_count = sum(
                1
                for pr in pending_rows
                if self._flag_visible(
                    json.loads(str(pr.get("memory_ids") or "[]"))
                    if isinstance(pr.get("memory_ids"), str)
                    else list(pr.get("memory_ids") or []),
                    viewer,
                    client_id,
                )
            )
            db_size_bytes: int | None = None
            if client_id == FLEET_CLIENT_ID:
                sz_row = self._fetchone("SELECT pg_database_size(current_database()) AS sz")
                raw_sz = (sz_row or {}).get("sz")
                db_size_bytes = int(raw_sz) if isinstance(raw_sz, (int, float)) else None
            if client_id == FLEET_CLIENT_ID:
                ent_row = self._fetchone("SELECT COUNT(*) AS cnt FROM entities")
                link_row = self._fetchone("SELECT COUNT(*) AS cnt FROM memory_entities")
            else:
                ent_row = self._fetchone(
                    "SELECT COUNT(DISTINCT me.entity_id) AS cnt "
                    "FROM memory_entities me JOIN memories m ON m.id = me.memory_id "
                    f"WHERE m.forgotten_at IS NULL{vis_sql}",
                    vis_params,
                )
                link_row = self._fetchone(
                    "SELECT COUNT(*) AS cnt "
                    "FROM memory_entities me JOIN memories m ON m.id = me.memory_id "
                    f"WHERE TRUE{vis_sql}",
                    vis_params,
                )
        return {
            "backend": "postgres",
            "total": int((row or {}).get("total") or 0),
            "active": int((row or {}).get("active") or 0),
            "by_kind": {str(r["kind"]): int(r["cnt"]) for r in by_kind_rows},
            "by_bot": by_bot,
            "by_provenance": by_provenance,
            "by_sensitivity": by_sensitivity,
            "embeddings_missing": embeddings_missing,
            "pending_review": pending_count,
            "db_size_bytes": db_size_bytes,
            "entities": int((ent_row or {}).get("cnt") or 0),
            "entity_links": int((link_row or {}).get("cnt") or 0),
            "embedding_model": self.embeddings.model_name,
            "embeddings_enabled": self.embeddings.enabled,
            "scoped": client_id != FLEET_CLIENT_ID,
        }

    def record_audit_event(
        self,
        *,
        action: str,
        tool: str,
        client_id: str,
        principal: str | None = None,
        actor_bot: str | None = None,
        scope: str | None = None,
        scope_key: str | None = None,
        sensitivity: str | None = None,
        target_ids: Sequence[str] = (),
        detail: str = "",
        emit_sink: bool = True,
    ) -> dict[str, Any]:
        ts = _utc_now()
        clean_detail = _sanitize_detail(detail)
        ids_list = [str(x) for x in target_ids if x]
        with self._lock:
            try:
                self._execute("SELECT pg_advisory_xact_lock(%s)", [_AUDIT_LOCK_ID])
                head = self._fetchone(
                    "SELECT entry_hash FROM access_audit_log ORDER BY seq DESC LIMIT 1"
                )
                prev_hash = str(head["entry_hash"]) if head is not None else GENESIS_HASH
                entry_hash = _compute_entry_hash(
                    prev_hash=prev_hash,
                    ts=ts,
                    action=action,
                    tool=tool,
                    client_id=client_id,
                    principal=principal,
                    actor_bot=actor_bot,
                    scope=scope,
                    scope_key=scope_key,
                    sensitivity=sensitivity,
                    target_ids=ids_list,
                    detail=clean_detail,
                )
                inserted = self._fetchone(
                    "INSERT INTO access_audit_log ("
                    "ts, action, tool, client_id, principal, actor_bot, scope, scope_key, "
                    "sensitivity, target_ids, detail, prev_hash, entry_hash"
                    ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s) "
                    "RETURNING seq",
                    [
                        ts, action, tool, client_id, principal, actor_bot, scope, scope_key,
                        sensitivity, json.dumps(ids_list), clean_detail, prev_hash, entry_hash,
                    ],
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
        event = {
            "seq": int((inserted or {}).get("seq") or 0),
            "ts": ts,
            "action": action,
            "tool": tool,
            "client_id": client_id,
            "principal": principal,
            "actor_bot": actor_bot,
            "scope": scope,
            "scope_key": scope_key,
            "sensitivity": sensitivity,
            "target_ids": ids_list,
            "detail": clean_detail,
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
        }
        if emit_sink:
            emit_audit_sink(event)
        return event

    def verify_audit_chain(self) -> dict[str, Any]:
        with self._acquire_read_conn():
            rows = self._fetchall("SELECT * FROM access_audit_log ORDER BY seq ASC")
        prev = GENESIS_HASH
        for row in rows:
            seq = int(row["seq"])
            if str(row["prev_hash"]) != prev:
                return {
                    "ok": False,
                    "entries": len(rows),
                    "head_hash": prev,
                    "broken_at_seq": seq,
                    "reason": "prev_hash mismatch",
                }
            raw_ids = row.get("target_ids")
            try:
                parsed_ids = raw_ids if isinstance(raw_ids, list) else json.loads(raw_ids or "[]")
            except (TypeError, json.JSONDecodeError):
                return {
                    "ok": False,
                    "entries": len(rows),
                    "head_hash": prev,
                    "broken_at_seq": seq,
                    "reason": "invalid target_ids JSON",
                }
            if not isinstance(parsed_ids, list) or not all(isinstance(x, str) for x in parsed_ids):
                return {
                    "ok": False,
                    "entries": len(rows),
                    "head_hash": prev,
                    "broken_at_seq": seq,
                    "reason": "invalid target_ids JSON",
                }
            expected = _compute_entry_hash(
                prev_hash=prev,
                ts=str(row["ts"]),
                action=str(row["action"]),
                tool=str(row["tool"]),
                client_id=str(row["client_id"]),
                principal=row.get("principal"),
                actor_bot=row.get("actor_bot"),
                scope=row.get("scope"),
                scope_key=row.get("scope_key"),
                sensitivity=row.get("sensitivity"),
                target_ids=parsed_ids,
                detail=str(row.get("detail") or ""),
            )
            if str(row["entry_hash"]) != expected:
                return {
                    "ok": False,
                    "entries": len(rows),
                    "head_hash": prev,
                    "broken_at_seq": seq,
                    "reason": "entry_hash mismatch",
                }
            prev = expected
        return {
            "ok": True,
            "entries": len(rows),
            "head_hash": prev,
            "broken_at_seq": None,
            "reason": None,
        }
