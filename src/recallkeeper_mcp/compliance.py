"""Compliance governance (v0.5.0): hash-chained audit log, legal holds, retention, and subject purge."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recallkeeper_mcp.config import env
from recallkeeper_mcp.entities import resolve_entity
from recallkeeper_mcp.secrets_guard import check_no_secrets, find_secret

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

log = logging.getLogger(__name__)

GENESIS_HASH = "0" * 64
_AUDIT_DETAIL_MAX = 500
_MAX_LIST_LIMIT = 1000
_SINK_LOCK = threading.Lock()
_OWNER_GOVERNED_KINDS = ("rule", "decision", "preference")
_SUMMARY_ROW_SQL = "(source_bot = 'system' AND tags LIKE '%\"summary\"%')"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sanitize_detail(detail: str) -> str:
    flat = " ".join(str(detail or "").split())
    if not flat:
        return ""
    clipped = flat[:_AUDIT_DETAIL_MAX]
    found = find_secret(clipped)
    if found:
        return f"<redacted:{found}>"
    return clipped


def _compute_entry_hash(
    *,
    prev_hash: str,
    ts: str,
    action: str,
    tool: str,
    client_id: str,
    principal: str | None,
    actor_bot: str | None,
    scope: str | None,
    scope_key: str | None,
    sensitivity: str | None,
    target_ids: list[str],
    detail: str,
) -> str:
    payload = {
        "prev_hash": prev_hash,
        "ts": ts,
        "action": action,
        "tool": tool,
        "client_id": client_id,
        "principal": principal,
        "actor_bot": actor_bot,
        "scope": scope,
        "scope_key": scope_key,
        "sensitivity": sensitivity,
        "target_ids": target_ids,
        "detail": detail,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _append_jsonl_sink(event: dict[str, Any]) -> None:
    """Best-effort append to the optional JSONL SIEM sink (looping on partial os.write).

    Callers that run inside an outer `_write_transaction()` invoke `record_audit_event()` as
    their final database statement so rolled-back work is not emitted here.
    """
    raw_path = env("AUDIT_JSONL_PATH")
    if not raw_path:
        return
    path = Path(raw_path)
    line = (json.dumps(event, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _SINK_LOCK:
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                view = memoryview(line)
                sent = 0
                while sent < len(view):
                    written = os.write(fd, view[sent:])
                    if written <= 0:
                        raise OSError("short write to audit JSONL sink")
                    sent += written
            finally:
                os.close(fd)
    except OSError as exc:
        log.warning("Failed to append compliance audit JSONL sink (%s)", type(exc).__name__)


@contextmanager
def _with_conn(
    store_or_conn: MemoryStore | sqlite3.Connection,
    *,
    write: bool = False,
    touches_memories: bool = False,
) -> Iterator[sqlite3.Connection]:
    """Yield a connection safely whether given a MemoryStore or a raw sqlite3.Connection."""
    if isinstance(store_or_conn, sqlite3.Connection):
        if not write:
            yield store_or_conn
            return
        was_in_tx = store_or_conn.in_transaction
        try:
            yield store_or_conn
            if not was_in_tx and store_or_conn.in_transaction:
                store_or_conn.commit()
        except BaseException:
            if not was_in_tx and store_or_conn.in_transaction:
                store_or_conn.rollback()
            raise
        return
    if write:
        with store_or_conn._write_transaction(touches_memories=touches_memories):
            yield store_or_conn._conn
    else:
        with store_or_conn._read_scope():
            yield store_or_conn._conn


def record_audit_event(
    store_or_conn: MemoryStore | sqlite3.Connection,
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
    """Append one hash-chained compliance audit entry to `access_audit_log`."""
    ids_list = [str(mid) for mid in target_ids]
    clean_detail = _sanitize_detail(detail)
    ts = _utc_now()
    with _with_conn(store_or_conn, write=True, touches_memories=False) as conn:
        prev_row = conn.execute(
            "SELECT entry_hash FROM access_audit_log ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        prev_hash = str(prev_row[0]) if prev_row is not None else GENESIS_HASH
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
        cur = conn.execute(
            "INSERT INTO access_audit_log "
            "(ts, action, tool, client_id, principal, actor_bot, scope, scope_key, "
            "sensitivity, target_ids, detail, prev_hash, entry_hash) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ts,
                action,
                tool,
                client_id,
                principal,
                actor_bot,
                scope,
                scope_key,
                sensitivity,
                json.dumps(ids_list, ensure_ascii=True),
                clean_detail,
                prev_hash,
                entry_hash,
            ),
        )
        seq = int(cur.lastrowid or 0)
    event: dict[str, Any] = {
        "seq": seq,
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
    _append_jsonl_sink(event)
    return event


def verify_audit_chain(store_or_conn: MemoryStore | sqlite3.Connection) -> dict[str, Any]:
    """Verify hash linkage and entry digests across `access_audit_log`."""
    expected_prev = GENESIS_HASH
    head_hash = GENESIS_HASH
    count = 0
    with _with_conn(store_or_conn, write=False) as conn:
        rows = conn.execute(
            "SELECT seq, ts, action, tool, client_id, principal, actor_bot, scope, scope_key, "
            "sensitivity, target_ids, detail, prev_hash, entry_hash "
            "FROM access_audit_log ORDER BY seq ASC"
        ).fetchall()
    for r in rows:
        seq = int(r[0])
        prev_hash = str(r[12])
        stored_hash = str(r[13])
        if prev_hash != expected_prev:
            return {
                "ok": False,
                "entries": count,
                "head_hash": head_hash,
                "broken_at_seq": seq,
                "reason": "prev_hash mismatch",
            }
        try:
            parsed_ids = json.loads(r[10])
        except (TypeError, ValueError):
            return {
                "ok": False,
                "entries": count,
                "head_hash": head_hash,
                "broken_at_seq": seq,
                "reason": "invalid target_ids JSON",
            }
        if not isinstance(parsed_ids, list) or not all(isinstance(x, str) for x in parsed_ids):
            return {
                "ok": False,
                "entries": count,
                "head_hash": head_hash,
                "broken_at_seq": seq,
                "reason": "invalid target_ids list",
            }
        expected_hash = _compute_entry_hash(
            prev_hash=prev_hash,
            ts=str(r[1]),
            action=str(r[2]),
            tool=str(r[3]),
            client_id=str(r[4]),
            principal=r[5],
            actor_bot=r[6],
            scope=r[7],
            scope_key=r[8],
            sensitivity=r[9],
            target_ids=parsed_ids,
            detail=str(r[11]),
        )
        if stored_hash != expected_hash:
            return {
                "ok": False,
                "entries": count,
                "head_hash": head_hash,
                "broken_at_seq": seq,
                "reason": "entry_hash mismatch",
            }
        expected_prev = stored_hash
        head_hash = stored_hash
        count += 1
    return {
        "ok": True,
        "entries": count,
        "head_hash": head_hash,
        "broken_at_seq": None,
        "reason": None,
    }


def list_audit_events(
    store_or_conn: MemoryStore | sqlite3.Connection,
    *,
    limit: int = 100,
    action: str | None = None,
    client_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return recent compliance audit events, newest first."""
    capped = max(1, min(int(limit), _MAX_LIST_LIMIT))
    clauses: list[str] = []
    params: list[Any] = []
    if action is not None and action.strip():
        clauses.append("action = ?")
        params.append(action.strip())
    if client_id is not None and client_id.strip():
        clauses.append("client_id = ?")
        params.append(client_id.strip())
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _with_conn(store_or_conn, write=False) as conn:
        rows = conn.execute(
            f"SELECT seq, ts, action, tool, client_id, principal, actor_bot, scope, scope_key, "
            f"sensitivity, target_ids, detail, prev_hash, entry_hash "
            f"FROM access_audit_log {where} ORDER BY seq DESC LIMIT ?",
            (*params, capped),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        try:
            target_ids = json.loads(r[10])
        except (TypeError, ValueError):
            target_ids = []
        out.append(
            {
                "seq": int(r[0]),
                "ts": str(r[1]),
                "action": str(r[2]),
                "tool": str(r[3]),
                "client_id": str(r[4]),
                "principal": r[5],
                "actor_bot": r[6],
                "scope": r[7],
                "scope_key": r[8],
                "sensitivity": r[9],
                "target_ids": target_ids,
                "detail": str(r[11]),
                "prev_hash": str(r[12]),
                "entry_hash": str(r[13]),
            }
        )
    return out


def set_legal_hold(
    store: MemoryStore,
    memory_id: str,
    *,
    hold: bool = True,
    reason: str = "",
    client_id: str = "fleet",
    actor_bot: str = "system",
) -> dict[str, Any]:
    """Place or clear a legal hold on one memory and record a compliance audit event."""
    clean_reason = reason.strip()
    if clean_reason:
        check_no_secrets(clean_reason)
    with store._write_transaction():
        conn = store._conn
        row = conn.execute(
            "SELECT id, sensitivity, source_bot, scope, scope_key, expires_at "
            "FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Memory not found: {memory_id}")
        if not (client_id == "fleet" and actor_bot == "system"):
            viewer = None if actor_bot == "system" else actor_bot
            if not store._can_view(row, viewer, client_id):
                raise ValueError(f"Memory not found: {memory_id}")
        conn.execute(
            "UPDATE memories SET legal_hold = ?, legal_hold_reason = ? WHERE id = ?",
            (1 if hold else 0, clean_reason if hold else (clean_reason or None), memory_id),
        )
        record_audit_event(
            store,
            action="legal_hold_set" if hold else "legal_hold_cleared",
            tool="legal_hold",
            client_id=client_id,
            actor_bot=actor_bot,
            scope=row["scope"],
            scope_key=row["scope_key"],
            sensitivity=row["sensitivity"],
            target_ids=[memory_id],
            detail=clean_reason,
        )
    return {"id": memory_id, "legal_hold": bool(hold), "reason": clean_reason}


def _validate_days(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    days = int(value)
    if days <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return days


def _retention_candidates(
    conn: sqlite3.Connection,
    *,
    note_max_days: int | None,
    event_max_days: int | None,
    ref_date: date,
) -> tuple[list[str], list[str]]:
    note_ids: list[str] = []
    event_ids: list[str] = []
    if note_max_days is not None:
        cutoff = (ref_date - timedelta(days=note_max_days)).isoformat()
        note_ids = [
            str(r[0])
            for r in conn.execute(
                "SELECT id FROM memories "
                "WHERE forgotten_at IS NULL AND superseded_by IS NULL AND legal_hold = 0 "
                f"AND NOT {_SUMMARY_ROW_SQL} "
                "AND (note = 1 OR kind = 'note') "
                "AND NOT (provenance = 'owner_words' "
                "AND COALESCE(requested_kind, '') IN ('rule', 'decision', 'preference')) "
                "AND substr(created_at, 1, 10) <= ? "
                "ORDER BY id",
                (cutoff,),
            ).fetchall()
        ]
    if event_max_days is not None:
        cutoff = (ref_date - timedelta(days=event_max_days)).isoformat()
        event_ids = [
            str(r[0])
            for r in conn.execute(
                "SELECT id FROM memories "
                "WHERE forgotten_at IS NULL AND superseded_by IS NULL AND legal_hold = 0 "
                "AND COALESCE(note, 0) = 0 AND kind = 'event' "
                "AND COALESCE(event_date, substr(created_at, 1, 10)) <= ? "
                "ORDER BY id",
                (cutoff,),
            ).fetchall()
        ]
    return note_ids, event_ids


def apply_retention_policy(
    store: MemoryStore,
    *,
    note_max_days: int | None = None,
    event_max_days: int | None = None,
    dry_run: bool = False,
    today: date | None = None,
) -> dict[str, Any]:
    """Retire active notes and events older than configured retention cutoffs.

    Strictly preserves rows under legal hold, summary notes, and governed owner rules/decisions/
    preferences. Records a `retention_applied` audit event when live rows are retired.
    """
    n_days = _validate_days(note_max_days, "note_max_days")
    e_days = _validate_days(event_max_days, "event_max_days")
    ref_date = today or datetime.now(timezone.utc).date()
    if dry_run:
        with store._read_scope():
            note_ids, event_ids = _retention_candidates(
                store._conn, note_max_days=n_days, event_max_days=e_days, ref_date=ref_date
            )
        return {
            "dry_run": True,
            "notes_would_retire": len(note_ids),
            "events_would_retire": len(event_ids),
            "total": len(note_ids) + len(event_ids),
        }
    stamp = _utc_now()
    with store._write_transaction():
        conn = store._conn
        note_ids, event_ids = _retention_candidates(
            conn, note_max_days=n_days, event_max_days=e_days, ref_date=ref_date
        )
        for ids, reason in (
            (note_ids, f"retention policy: note older than {n_days} days"),
            (event_ids, f"retention policy: event older than {e_days} days"),
        ):
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                marks = ",".join("?" * len(chunk))
                conn.execute(
                    f"UPDATE memories SET forgotten_at = ?, forget_reason = ?, "
                    f"forget_source_bot = 'system', forget_source_bot_raw = 'system', "
                    f"forget_written_by = 'system' "
                    f"WHERE id IN ({marks}) AND forgotten_at IS NULL AND legal_hold = 0",
                    (stamp, reason, *chunk),
                )
        retired = sorted(set(note_ids) | set(event_ids))
        if retired:
            record_audit_event(
                store,
                action="retention_applied",
                tool="upkeep",
                client_id="system",
                actor_bot="system",
                target_ids=retired,
                detail=f"notes={len(note_ids)} events={len(event_ids)}",
            )
    return {
        "dry_run": False,
        "notes_retired": len(note_ids),
        "events_retired": len(event_ids),
        "total": len(retired),
    }


def _subject_matches(
    conn: sqlite3.Connection, *, entity_id: str | None, principal: str | None
) -> list[sqlite3.Row]:
    clauses: list[str] = []
    params: list[Any] = []
    if entity_id is not None:
        clauses.append(
            "EXISTS (SELECT 1 FROM memory_entities me WHERE me.memory_id = m.id AND me.entity_id = ?)"
        )
        params.append(entity_id)
    if principal is not None:
        clauses.append("m.principal = ?")
        params.append(principal)
    if not clauses:
        return []
    return conn.execute(
        f"SELECT m.id, m.legal_hold FROM memories m WHERE {' OR '.join(clauses)} ORDER BY m.id",
        params,
    ).fetchall()


def _subject_hash(*, entity_id: str | None, principal: str | None) -> str:
    canonical = json.dumps(
        {"entity": entity_id, "principal": principal},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def purge_subject(
    store: MemoryStore,
    *,
    entity: str | None = None,
    principal: str | None = None,
    dry_run: bool = True,
    client_id: str = "fleet",
) -> dict[str, Any]:
    """Hard-delete memories linked to an entity and/or written by a principal.

    Refuses the entire operation if any matching memory is under legal hold. Records an
    anonymized `subject_purged` audit event (SHA-256 hash only, never raw identifiers).
    """
    from recallkeeper_mcp.audit import flag_memory_ids

    ent_ref = entity.strip() if entity and entity.strip() else None
    prin_ref = principal.strip() if principal and principal.strip() else None
    if ent_ref is None and prin_ref is None:
        raise ValueError("Specify at least one of entity or principal.")

    def _check_holds(rows: list[sqlite3.Row]) -> None:
        held_count = sum(1 for r in rows if r["legal_hold"])
        if held_count:
            noun = "memory is" if held_count == 1 else "memories are"
            raise ValueError(f"Cannot purge subject: {held_count} matching {noun} under legal hold.")

    if dry_run:
        with store._read_scope():
            conn = store._conn
            ent_row = resolve_entity(conn, ent_ref) if ent_ref is not None else None
            entity_id = str(ent_row["id"]) if ent_row is not None else (ent_ref.lower() if ent_ref else None)
            rows = _subject_matches(conn, entity_id=entity_id, principal=prin_ref)
            _check_holds(rows)
            digest = _subject_hash(entity_id=entity_id, principal=prin_ref)
        return {
            "dry_run": True,
            "matched": len(rows),
            "purged": 0,
            "entity_deleted": ent_row is not None,
            "subject_hash": digest,
        }

    entity_deleted = False
    purged_ids: list[str] = []
    with store._hold_write_lock():
        prior_secure = store._conn.execute("PRAGMA secure_delete").fetchone()[0]
        store._conn.execute("PRAGMA secure_delete = ON")
        try:
            with store._write_transaction():
                conn = store._conn
                ent_row = resolve_entity(conn, ent_ref) if ent_ref is not None else None
                entity_id = str(ent_row["id"]) if ent_row is not None else (ent_ref.lower() if ent_ref else None)
                rows = _subject_matches(conn, entity_id=entity_id, principal=prin_ref)
                _check_holds(rows)
                purged_ids = [str(r["id"]) for r in rows]
                id_set = set(purged_ids)
                if purged_ids:
                    for start in range(0, len(purged_ids), 500):
                        chunk = purged_ids[start : start + 500]
                        marks = ",".join("?" * len(chunk))
                        conn.execute(
                            f"UPDATE memories SET superseded_by = NULL WHERE superseded_by IN ({marks})",
                            chunk,
                        )
                        conn.execute(
                            f"UPDATE memories SET hidden_by = NULL WHERE hidden_by IN ({marks})",
                            chunk,
                        )
                        conn.execute(
                            f"UPDATE ingest_log SET memory_id = NULL WHERE memory_id IN ({marks})",
                            chunk,
                        )
                        conn.execute(f"DELETE FROM memory_use WHERE memory_id IN ({marks})", chunk)
                        conn.execute(
                            f"DELETE FROM memory_embeddings WHERE memory_id IN ({marks})", chunk
                        )
                        conn.execute(
                            f"DELETE FROM memory_entities WHERE memory_id IN ({marks})", chunk
                        )
                    for flag in conn.execute("SELECT id, memory_ids, detail FROM pending_review").fetchall():
                        named = flag_memory_ids(json.loads(flag["memory_ids"]), json.loads(flag["detail"]))
                        if id_set.intersection(named):
                            conn.execute("DELETE FROM pending_review WHERE id = ?", (flag["id"],))
                    for mid in purged_ids:
                        store._vec_queue.append(("remove", mid))
                    for start in range(0, len(purged_ids), 500):
                        chunk = purged_ids[start : start + 500]
                        marks = ",".join("?" * len(chunk))
                        conn.execute(f"DELETE FROM memories WHERE id IN ({marks})", chunk)
                if ent_row is not None:
                    conn.execute("DELETE FROM memory_entities WHERE entity_id = ?", (entity_id,))
                    conn.execute("DELETE FROM entities WHERE id = ?", (entity_id,))
                    entity_deleted = True
                digest = _subject_hash(entity_id=entity_id, principal=prin_ref)
                record_audit_event(
                    store,
                    action="subject_purged",
                    tool="purge_subject",
                    client_id=client_id,
                    actor_bot="system",
                    target_ids=[],
                    detail=f"subject_hash={digest} purged={len(purged_ids)} entity_deleted={int(entity_deleted)}",
                )
            if purged_ids:
                try:
                    with store._write_transaction():
                        store._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('optimize')")
                except sqlite3.Error:
                    log.exception("FTS optimize after subject purge failed")
        finally:
            store._conn.execute(f"PRAGMA secure_delete = {int(prior_secure)}")
    if purged_ids or entity_deleted:
        try:
            with store._hold_write_lock():
                store._conn.execute("VACUUM")
        except sqlite3.Error:
            log.exception("VACUUM after subject purge failed")
        store.checkpoint("TRUNCATE")
    return {
        "dry_run": False,
        "matched": len(purged_ids),
        "purged": len(purged_ids),
        "entity_deleted": entity_deleted,
        "subject_hash": digest,
    }
