"""Optional Postgres + pgvector storage backend (no mandatory psycopg dependency).

All queries use strict `%s` parameterization and reuse Recallkeeper's central visibility,
scope, classification, provenance, secrets-guard, and hash-chained compliance audit helpers.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import re
import threading
import urllib.parse
import uuid
from collections.abc import Callable, Sequence
from datetime import date, datetime, timezone, tzinfo
from typing import Any

import numpy as np

from recallkeeper_mcp.bots import author_match_slugs, require_bot
from recallkeeper_mcp.compliance import (
    GENESIS_HASH,
    _compute_entry_hash,
    _sanitize_detail,
    _utc_now,
)
from recallkeeper_mcp.config import RecallFloor
from recallkeeper_mcp.dates import (
    normalize_created_at,
    parse_created_at,
    parse_iso_date,
    resolve_event_date,
)
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.kinds import parse_kind
from recallkeeper_mcp.provenance import GOVERNED_KINDS, decide_kind
from recallkeeper_mcp.scopes import ScopeError, WriteScope, call_scope, current_call_scope, visibility_now
from recallkeeper_mcp.secrets_guard import check_no_secrets
from recallkeeper_mcp.sensitivity import classify, parse_sensitivity, rank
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
CREATE INDEX IF NOT EXISTS idx_memories_embedding_hnsw
    ON memories USING hnsw (embedding vector_cosine_ops);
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
CREATE INDEX IF NOT EXISTS idx_access_audit_ts ON access_audit_log (ts);
"""


POSTGRES_SCHEMA_SQL = postgres_schema_sql(384)
_SENSITIVE_DSN_PARAMS = frozenset({"password", "sslpassword", "passfile"})


def _redact_dsn(dsn: str) -> str:
    """Format a Postgres DSN without credentials or query parameters for logs/errors/repr."""
    try:
        parts = urllib.parse.urlsplit(dsn)
    except ValueError:
        return "<invalid-dsn>"
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    if parts.username or parts.password:
        netloc = f"<redacted>@{netloc}"
    return f"{parts.scheme}://{netloc}{parts.path}"


def _scrub_dsn(message: str, dsn: str) -> str:
    out = message.replace(dsn, _redact_dsn(dsn))
    try:
        parts = urllib.parse.urlsplit(dsn)
        secrets: list[str] = []
        if parts.password:
            out = re.sub(
                r"(?i)(postgres(?:ql)?://[^/@\s]+:)([^@\s]+)(@)",
                r"\1<redacted>\3",
                out,
            )
            secrets.extend([parts.password, urllib.parse.unquote(parts.password)])
        for key, val in urllib.parse.parse_qsl(parts.query, keep_blank_values=True):
            if key.lower() in _SENSITIVE_DSN_PARAMS and val:
                out = re.sub(
                    rf"(?i)({re.escape(key)}=)([^&\s'\"]+)",
                    r"\1<redacted>",
                    out,
                )
                secrets.extend(
                    [val, urllib.parse.unquote(val), urllib.parse.quote(val, safe="")]
                )
        for secret in sorted(set(secrets), key=len, reverse=True):
            if len(secret) >= 4:
                out = out.replace(secret, "<redacted>")
    except ValueError:
        pass
    return out


def _validate_postgres_dsn(dsn: str) -> str:
    cleaned = (dsn or "").strip()
    if not cleaned:
        raise ValueError("Postgres DSN must not be empty")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ValueError("Invalid Postgres DSN: must not contain whitespace or control chars")
    try:
        parts = urllib.parse.urlsplit(cleaned)
        _ = parts.port
    except ValueError:
        raise ValueError("Invalid Postgres DSN") from None
    scheme = parts.scheme.lower()
    if scheme not in ("postgresql", "postgres"):
        raise ValueError(
            f"Invalid Postgres DSN scheme {scheme!r}: expected postgresql or postgres"
        )
    if not parts.hostname:
        raise ValueError(f"Invalid Postgres DSN {_redact_dsn(cleaned)}: missing hostname")
    return cleaned


def _format_vector_literal(vec: Any, *, expected_dim: int | None = None) -> str:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        raise ValueError("Embedding vector must be non-empty and contain only finite values")
    if expected_dim is not None and int(arr.size) != expected_dim:
        raise ValueError(
            f"Embedding vector dimension {int(arr.size)} does not match expected {expected_dim}"
        )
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


class PostgresMemoryStore:
    """Optional Postgres + pgvector implementation of StorageBackend."""

    def __init__(
        self,
        dsn: str,
        embeddings: EmbeddingService,
        *,
        connect_fn: Callable[[str], Any] | None = None,
        init_schema: bool = False,
        vector_dim: int = 384,
    ) -> None:
        self.vector_dim = _validate_vector_dim(vector_dim)
        validated = _validate_postgres_dsn(dsn)
        self._dsn = validated
        self._safe_dsn = _redact_dsn(validated)
        self.embeddings = embeddings
        self._lock = threading.RLock()
        self._closed = False
        if connect_fn is None:
            try:
                psycopg = importlib.import_module("psycopg")
            except ModuleNotFoundError:
                raise RuntimeError(
                    "Postgres backend requires optional package 'psycopg' "
                    "(pip install 'psycopg[binary]')"
                ) from None
            connector: Callable[[str], Any] = psycopg.connect
        else:
            connector = connect_fn
        try:
            self._conn = connector(validated)
        except Exception as exc:  # noqa: BLE001 - never leak DSN password on connect failure
            msg = _scrub_dsn(f"{type(exc).__name__}: {exc}", validated)
            raise RuntimeError(f"Could not connect to Postgres {self._safe_dsn} ({msg})") from None
        if init_schema:
            self.init_schema()

    def __repr__(self) -> str:
        return f"PostgresMemoryStore(dsn={self._safe_dsn!r}, closed={self._closed})"

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PostgresMemoryStore is closed")

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        self._ensure_open()
        cur = self._conn.cursor()
        cur.execute(sql, tuple(params))
        return cur

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        cur = self._execute(sql, params)
        rows = cur.fetchall()
        desc = getattr(cur, "description", None)
        return [_row_to_dict(r, desc) for r in rows]

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        cur = self._execute(sql, params)
        row = cur.fetchone()
        if row is None:
            return None
        return _row_to_dict(row, getattr(cur, "description", None))

    def _commit(self) -> None:
        self._conn.commit()

    def _rollback(self) -> None:
        try:
            self._conn.rollback()
        except Exception:  # noqa: BLE001 - best-effort rollback
            log.debug("Postgres rollback failed", exc_info=True)

    def init_schema(self) -> None:
        with self._lock:
            try:
                self._execute(postgres_schema_sql(self.vector_dim))
                self._commit()
            except Exception:
                self._rollback()
                raise

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001 - best-effort close
                log.debug("Postgres close failed", exc_info=True)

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
            "content": row["content"],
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
        cleaned = ref.strip()
        if not cleaned:
            return None
        row = self._fetchone(
            "SELECT id FROM entities WHERE id = %s OR LOWER(name) = LOWER(%s) LIMIT 1",
            [cleaned, cleaned],
        )
        return str(row["id"]) if row is not None else None

    def _can_view_entity(self, entity_id: str, viewer: str | None, client_id: str) -> bool:
        if client_id == FLEET_CLIENT_ID:
            return True
        vis_sql, vis_params = _pg_visibility_sql(viewer, client_id)
        row = self._fetchone(
            "SELECT 1 FROM memory_entities me JOIN memories m ON m.id = me.memory_id "
            f"WHERE me.entity_id = %s AND m.forgotten_at IS NULL{vis_sql} LIMIT 1",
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
        _inherited_entity_ids: Sequence[str] = (),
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
                    if eid is None:
                        raise ValueError(f"Unknown entity {ref_ent!r}")
                    if eid not in resolved_entities:
                        resolved_entities.append(eid)

                cur_scope = current_call_scope()
                with call_scope(
                    where.key if where.scope == "project" else cur_scope.project,
                    where.key if where.scope == "session" else cur_scope.session,
                    where.key if where.scope == "team" else cur_scope.team,
                ):
                    vis_sql, vis_params = _pg_visibility_sql(bot, client_id)
                same_sql, same_params = self._same_scope_sql(where, bot)
                existing = self._fetchone(
                    "SELECT m.* FROM memories m "
                    "WHERE m.content_hash = %s AND m.forgotten_at IS NULL "
                    "AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
                    f"{vis_sql}{same_sql} ORDER BY m.created_at, m.id LIMIT 1",
                    [ch, *vis_params, *same_params],
                )
                replaces: dict[str, Any] | None = None
                if existing is not None:
                    higher = self._is_higher_authority(
                        existing, decision.effective_kind, decision.provenance
                    )
                    if supersedes_id and existing["id"] != supersedes_id:
                        pass
                    elif higher:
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
                self._execute(
                    "INSERT INTO memories ("
                    "id, content, kind, source_bot, source_bot_raw, subject, tags, content_hash, "
                    "created_at, provenance, source_ref, note, requested_kind, event_date, "
                    "event_date_source, sensitivity, sensitivity_source, written_by, scope, "
                    "scope_key, expires_at, principal, embedding"
                    ") VALUES ("
                    "%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s, %s, %s::vector"
                    ")",
                    [
                        memory_id, content, decision.stored_kind, bot, source_bot, subject,
                        json.dumps(tag_list), ch, ts, decision.provenance, ref, decision.note,
                        decision.requested_kind, ev_date, ev_src, sens, sens_source,
                        written_by or client_id, where.scope, where.key, where.expires_at,
                        resolved_principal, vec_literal,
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
                self._commit()
            except Exception:
                self._rollback()
                raise
        all_entities = list(dict.fromkeys([*resolved_entities, *(str(e) for e in _inherited_entity_ids)]))
        return {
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
                    ch = str(row.get("content_hash") or content_hash(str(row["content"])))
                    ent_rows = self._fetchall(
                        "SELECT entity_id FROM memory_entities WHERE memory_id = %s ORDER BY entity_id",
                        [memory_id],
                    )
                    subj_key, val_key = value_keys(
                        str(row["content"]),
                        row.get("subject"),
                        [str(r["entity_id"]) for r in ent_rows],
                    )
                    key = f"{ch}:{subj_key or ''}:{val_key or ''}"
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
    ) -> list[dict[str, Any]]:
        del floor  # pgvector orders by cosine distance directly with optional min_cosine
        k = max(1, min(int(limit), 100))
        vis_sql, vis_params = _pg_visibility_sql(viewer, client_id)
        flt_sql, flt_params = self._filter_sql(kind=kind, tags=tags, subject=subject)
        active = "m.forgotten_at IS NULL"
        if not include_hidden:
            active += " AND m.hidden_by IS NULL"
        if not include_superseded:
            active += " AND m.superseded_by IS NULL"

        vec_rows: list[dict[str, Any]] = []
        qvec: Any = None
        if self.embeddings.enabled and query.strip():
            qvec = self.embeddings.embed_one(query)
        with self._lock:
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
            where_sql = f"{active}{vis_sql}{flt_sql}"
            base_params = [*vis_params, *flt_params]
            if qvec is not None:
                vec_lit = _format_vector_literal(qvec, expected_dim=self.vector_dim)
                vec_rows = self._fetchall(
                    "SELECT m.*, 1 - (m.embedding <=> %s::vector) AS cosine "
                    f"FROM memories m WHERE {where_sql} AND m.embedding IS NOT NULL "
                    "ORDER BY m.embedding <=> %s::vector LIMIT %s",
                    [vec_lit, *base_params, vec_lit, k * 4],
                )
            fts_rows: list[dict[str, Any]] = []
            if query.strip():
                fts_rows = self._fetchall(
                    "SELECT m.*, ts_rank_cd(m.tsv, plainto_tsquery('english', %s)) AS rank "
                    f"FROM memories m WHERE {where_sql} "
                    "AND m.tsv @@ plainto_tsquery('english', %s) "
                    "ORDER BY rank DESC, m.created_at DESC LIMIT %s",
                    [query, *base_params, query, k * 4],
                )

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

        ordered = sorted(
            rrf,
            key=lambda mid: (rrf[mid], str(by_id[mid].get("created_at") or "")),
            reverse=True,
        )[:k]
        out: list[dict[str, Any]] = []
        for mid in ordered:
            sources = match_sets[mid]
            matched_by = "both" if len(sources) == 2 else next(iter(sources))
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
    ) -> list[dict[str, Any]]:
        k = max(1, min(int(limit), 200))
        vis_sql, vis_params = _pg_visibility_sql(viewer, client_id)
        flt_sql, flt_params = self._filter_sql(subject=subject)
        sql = (
            "SELECT m.* FROM memories m "
            "WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL "
            "AND m.note = 0 AND m.kind IN ('decision', 'rule')"
            f"{vis_sql}{flt_sql}"
        )
        params: list[Any] = [*vis_params, *flt_params]
        if only_owner_words:
            sql += " AND m.provenance = 'owner_words'"
        if since:
            sql += " AND m.created_at >= %s"
            params.append(normalize_created_at(since))
        sql += " ORDER BY m.created_at DESC, m.id LIMIT %s"
        params.append(k)
        with self._lock:
            rows = self._fetchall(sql, params)
        return [self._memory_item(r) for r in rows]

    def history(
        self,
        memory_id: str,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> list[dict[str, Any]]:
        with self._lock:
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

    def ask(
        self,
        question: str,
        entity: str | None = None,
        limit: int = 5,
        viewer: str | None = None,
        client_id: str = "fleet",
        *,
        today: date | None = None,
        tz: tzinfo | None = None,
        denied: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        del today, tz
        if "ask" in denied or "recall" in denied or "decisions" in denied:
            raise ValueError("This token may not use ask (requires recall and decisions).")
        hits = self.recall(question, limit=limit, entity=entity, viewer=viewer, client_id=client_id)
        if not hits:
            return {
                "question": question,
                "confidence": "don't know",
                "current": None,
                "earlier": [],
                "sources": [],
                "warnings": [],
            }
        best = hits[0]
        confidence = "sure" if best.get("matched_by") == "both" else "pretty sure"
        return {
            "question": question,
            "confidence": confidence,
            "current": {"id": best["id"], "text": best["content"], "created_at": best["created_at"]},
            "earlier": [{"id": h["id"], "text": h["content"], "created_at": h["created_at"]} for h in hits[1:]],
            "sources": [h["id"] for h in hits],
            "warnings": [],
        }

    def brief(
        self,
        viewer: str | None = None,
        client_id: str = "fleet",
        topic: str | None = None,
        *,
        now: datetime | None = None,
        tz: tzinfo | None = None,
        denied: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        del now, tz
        if "brief" in denied:
            return {"topic": topic, "rules": [], "recent": [], "warnings": []}
        rules = (
            None
            if "decisions" in denied
            else self.decisions(limit=10, viewer=viewer, client_id=client_id)
        )
        recent = (
            self.recall(topic, limit=10, viewer=viewer, client_id=client_id)
            if topic and "recall" not in denied
            else ([] if "recall" not in denied else None)
        )
        return {"topic": topic, "rules": rules, "recent": recent, "warnings": []}

    def bubble(
        self,
        *,
        project: str,
        topic: str,
        budget: int = 1200,
        viewer: str | None,
        client_id: str,
        denied: frozenset[str] = frozenset(),
        since: str | None = None,
    ) -> dict[str, Any]:
        del budget, since  # bubble's `since` is a 16-hex cursor, not an ISO timestamp
        if "brief" in denied or "bubble" in denied or {"recall", "decisions"} <= denied:
            return {"project": project, "topic": topic, "core": [], "rules": [], "recent": [], "warnings": []}
        with call_scope(project=project):
            rules = [] if "decisions" in denied else self.decisions(limit=10, viewer=viewer, client_id=client_id)
            core = [] if "recall" in denied else self.recall(topic, limit=8, viewer=viewer, client_id=client_id)
        return {"project": project, "topic": topic, "core": core, "rules": rules, "recent": core[:4], "warnings": []}

    def stats(self, viewer: str | None = None, client_id: str = "fleet") -> dict[str, Any]:
        vis_sql, vis_params = _pg_visibility_sql(viewer, client_id, report=True)
        with self._lock:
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
        return {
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

    def verify_audit_chain(self) -> dict[str, Any]:
        with self._lock:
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


def _iso_today() -> date:
    return datetime.now(timezone.utc).date()
