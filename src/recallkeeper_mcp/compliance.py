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
    found = find_secret(flat)
    if found:
        return f"<redacted:{found}>"
    return flat[:_AUDIT_DETAIL_MAX]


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
            fd = os.open(
                str(path),
                os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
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


def emit_audit_sink(event: dict[str, Any]) -> None:
    """Append a committed compliance audit event to the optional JSONL SIEM sink."""
    _append_jsonl_sink(event)


def _is_non_sqlite_backend(store_or_conn: Any) -> bool:
    return (
        not isinstance(store_or_conn, sqlite3.Connection)
        and getattr(store_or_conn, "db_path", None) is None
    )


def _like_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _in_outer_tx(store_or_conn: MemoryStore | sqlite3.Connection) -> bool:
    if isinstance(store_or_conn, sqlite3.Connection):
        return bool(store_or_conn.in_transaction)
    return int(getattr(store_or_conn, "_tx_depth", 0)) > 0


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
            if not was_in_tx:
                store_or_conn.execute("BEGIN IMMEDIATE")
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
    emit_sink: bool = True,
) -> dict[str, Any]:
    """Append one hash-chained compliance audit entry to `access_audit_log`.

    When called inside an outer transaction, JSONL sink emission is skipped so rolled-back
    work is never emitted; callers should invoke `emit_audit_sink(event)` after commit.
    """
    if _is_non_sqlite_backend(store_or_conn):
        backend: Any = store_or_conn
        return dict(
            backend.record_audit_event(
                action=action,
                tool=tool,
                client_id=client_id,
                principal=principal,
                actor_bot=actor_bot,
                scope=scope,
                scope_key=scope_key,
                sensitivity=sensitivity,
                target_ids=target_ids,
                detail=detail,
                emit_sink=emit_sink,
            )
        )
    ids_list = [str(mid) for mid in target_ids]
    clean_detail = _sanitize_detail(detail)
    outer_tx = _in_outer_tx(store_or_conn)
    with _with_conn(store_or_conn, write=True, touches_memories=False) as conn:
        ts = _utc_now()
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
    if emit_sink and not outer_tx:
        _append_jsonl_sink(event)
    return event


def verify_audit_chain(store_or_conn: MemoryStore | sqlite3.Connection) -> dict[str, Any]:
    """Verify hash linkage and entry digests across `access_audit_log`."""
    if _is_non_sqlite_backend(store_or_conn):
        backend: Any = store_or_conn
        return dict(backend.verify_audit_chain())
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
    if _is_non_sqlite_backend(store_or_conn):
        backend: Any = store_or_conn
        return list(backend.list_audit_events(limit=limit, action=action, client_id=client_id))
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
    if _is_non_sqlite_backend(store):
        backend: Any = store
        return dict(
            backend.set_legal_hold(
                memory_id,
                hold,
                reason=reason,
                client_id=client_id,
                actor_bot=actor_bot,
            )
        )
    from recallkeeper_mcp.client_policy import get_policy, owner_level

    clean_reason = reason.strip()
    if clean_reason:
        check_no_secrets(clean_reason)
    if client_id != "fleet":
        policy = get_policy(client_id)
        if not policy.write or not (policy.role == "admin" or owner_level(client_id)):
            raise PermissionError(
                "Placing or clearing legal holds requires fleet, owner-level, or admin write authority."
            )
    audit_event: dict[str, Any] | None = None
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
        audit_event = record_audit_event(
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
            emit_sink=False,
        )
    if audit_event is not None:
        emit_audit_sink(audit_event)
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
                "AND hidden_by IS NULL "
                f"AND NOT {_SUMMARY_ROW_SQL} "
                "AND (note = 1 OR kind = 'note') "
                "AND NOT (provenance = 'owner_words' "
                "AND (kind IN ('rule', 'decision', 'preference') "
                "OR COALESCE(requested_kind, '') IN ('rule', 'decision', 'preference'))) "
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
    if _is_non_sqlite_backend(store):
        backend: Any = store
        return dict(
            backend.apply_retention_policy(
                note_days=n_days,
                event_days=e_days,
                dry_run=dry_run,
                today=today,
            )
        )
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
    audit_event: dict[str, Any] | None = None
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
            audit_event = record_audit_event(
                store,
                action="retention_applied",
                tool="upkeep",
                client_id="system",
                actor_bot="system",
                target_ids=retired,
                detail=f"notes={len(note_ids)} events={len(event_ids)}",
                emit_sink=False,
            )
    if audit_event is not None:
        emit_audit_sink(audit_event)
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
        f"SELECT m.id, m.legal_hold, m.superseded_by, m.hidden_by "
        f"FROM memories m WHERE {' OR '.join(clauses)} ORDER BY m.id",
        params,
    ).fetchall()


def _parse_json_safe(raw: Any, fallback: Any) -> Any:
    if raw is None:
        return fallback
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return fallback


def _affected_summary_rows(
    conn: sqlite3.Connection, matched_rows: list[sqlite3.Row]
) -> list[sqlite3.Row]:
    """Find summary rows that folded any matched memory (directly, via receipts, or chains)."""
    matched_ids = {str(r["id"]) for r in matched_rows}
    if not matched_ids:
        return []
    candidate_ids: set[str] = {
        str(r["hidden_by"]) for r in matched_rows if r["hidden_by"] is not None
    }
    for ac in conn.execute(
        "SELECT memory_ids, ref FROM auto_changes WHERE kind IN ('summary_built', 'summary_unfolded')"
    ).fetchall():
        ref_obj = _parse_json_safe(ac["ref"], {})
        if not isinstance(ref_obj, dict):
            continue
        folded = ref_obj.get("folded")
        unfolded = ref_obj.get("unfolded")
        named: set[str] = set()
        if isinstance(folded, list):
            named.update(str(x) for x in folded)
        if isinstance(unfolded, list):
            named.update(str(x) for x in unfolded)
        if matched_ids.intersection(named):
            sid = ref_obj.get("summary_id")
            if isinstance(sid, str) and sid:
                candidate_ids.add(sid)
    candidate_ids -= matched_ids
    if not candidate_ids:
        return []
    found: dict[str, sqlite3.Row] = {}
    frontier = sorted(candidate_ids)
    while frontier:
        next_frontier: list[str] = []
        for start in range(0, len(frontier), 500):
            chunk = frontier[start : start + 500]
            marks = ",".join("?" * len(chunk))
            for row in conn.execute(
                f"SELECT id, legal_hold, superseded_by, hidden_by FROM memories "
                f"WHERE id IN ({marks}) AND {_SUMMARY_ROW_SQL}",
                chunk,
            ).fetchall():
                rid = str(row["id"])
                if rid in found or rid in matched_ids:
                    continue
                found[rid] = row
                succ = row["superseded_by"]
                if isinstance(succ, str) and succ and succ not in found and succ not in matched_ids:
                    next_frontier.append(succ)
        frontier = sorted(set(next_frontier))
    return [found[k] for k in sorted(found)]


def _relink_supersede_chains(
    conn: sqlite3.Connection, all_delete_rows: list[sqlite3.Row]
) -> None:
    """Re-point surviving predecessors across deleted middle nodes (matching hard_purge_detailed)."""
    sup_map: dict[str, str | None] = {
        str(r["id"]): (str(r["superseded_by"]) if r["superseded_by"] is not None else None)
        for r in all_delete_rows
    }
    delete_ids = set(sup_map)
    for mid in sorted(delete_ids):
        succ = sup_map[mid]
        seen = {mid}
        while succ is not None and succ in delete_ids:
            if succ in seen:
                succ = None
                break
            seen.add(succ)
            succ = sup_map.get(succ)
        conn.execute(
            "UPDATE memories SET superseded_by = ? WHERE superseded_by = ? AND id != ?",
            (succ, mid, mid),
        )
        conn.execute(
            "UPDATE memories SET superseded_by = NULL WHERE id = ? AND superseded_by = id",
            (mid,),
        )


def _scrub_subject_aux_tables(
    conn: sqlite3.Connection,
    *,
    delete_ids: set[str],
    entity_id: str | None,
    entity_name_keys: Sequence[str] = (),
    entity_deleted: bool,
    scrub_rejected: bool = True,
) -> None:
    """Remove residual references to purged memories/entities from auxiliary tables."""
    if delete_ids:
        sorted_ids = sorted(delete_ids)
        for start in range(0, len(sorted_ids), 500):
            chunk = sorted_ids[start : start + 500]
            marks = ",".join("?" * len(chunk))
            conn.execute(f"DELETE FROM feedback WHERE memory_id IN ({marks})", chunk)
            if scrub_rejected:
                conn.execute(f"DELETE FROM rejected_values WHERE memory_id IN ({marks})", chunk)
            conn.execute(f"DELETE FROM summary_state WHERE summary_id IN ({marks})", chunk)
    if entity_deleted and entity_id is not None:
        esc_eid = _like_escape(entity_id)
        conn.execute(
            "DELETE FROM summary_state WHERE scope = ? "
            "OR scope LIKE ? ESCAPE '\\' "
            "OR scope LIKE ? ESCAPE '\\' "
            "OR scope LIKE ? ESCAPE '\\'",
            (
                f"series:{entity_id}",
                f"series:{esc_eid}:%",
                f"project:%:series:{esc_eid}",
                f"project:%:series:{esc_eid}:%",
            ),
        )
        for name_key in {entity_id.strip().lower(), *(k.strip().lower() for k in entity_name_keys if k)}:
            conn.execute("DELETE FROM summary_state WHERE scope = ?", (f"entity:{name_key}",))
        for rv in conn.execute("SELECT id, subject_key FROM rejected_values").fetchall():
            subj = _parse_json_safe(rv["subject_key"], None)
            if isinstance(subj, dict):
                ents = subj.get("entities")
                if isinstance(ents, list) and entity_id in {str(x) for x in ents}:
                    conn.execute("DELETE FROM rejected_values WHERE id = ?", (rv["id"],))
        conn.execute("DELETE FROM pending_review WHERE entity_id = ?", (entity_id,))
    for ac in conn.execute("SELECT id, memory_ids, ref FROM auto_changes").fetchall():
        ac_mids = _parse_json_safe(ac["memory_ids"], [])
        hit = isinstance(ac_mids, list) and bool(delete_ids.intersection(str(x) for x in ac_mids))
        if not hit:
            raw_ref = ac["ref"]
            if entity_deleted and entity_id is not None and raw_ref == entity_id:
                hit = True
            else:
                ref_obj = _parse_json_safe(raw_ref, None)
                if isinstance(ref_obj, dict):
                    ref_ids: set[str] = set()
                    for k in ("summary_id", "memory_id", "kept", "replaced"):
                        val = ref_obj.get(k)
                        if isinstance(val, str):
                            ref_ids.add(val)
                    for k in ("folded", "unfolded", "retired", "memory_ids"):
                        val = ref_obj.get(k)
                        if isinstance(val, list):
                            ref_ids.update(str(x) for x in val)
                    if delete_ids.intersection(ref_ids):
                        hit = True
                    elif entity_deleted and entity_id is not None and ref_obj.get("entity_id") == entity_id:
                        hit = True
        if hit:
            conn.execute("DELETE FROM auto_changes WHERE id = ?", (ac["id"],))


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

    Refuses the entire operation if any matching memory or affected summary is under legal hold.
    Unfolds/deletes affected summaries, relinks supersede chains, cleans residual auxiliary
    tables, and records an anonymized `subject_purged` audit event (SHA-256 hash only).
    """
    from recallkeeper_mcp.audit import flag_memory_ids

    if _is_non_sqlite_backend(store):
        backend: Any = store
        return dict(
            backend.purge_subject(
                entity=entity,
                principal=principal,
                dry_run=dry_run,
                client_id=client_id,
            )
        )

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
            summary_rows = _affected_summary_rows(conn, rows)
            _check_holds([*rows, *summary_rows])
            digest = _subject_hash(entity_id=entity_id, principal=prin_ref)
        return {
            "dry_run": True,
            "matched": len(rows),
            "summaries_affected": len(summary_rows),
            "purged": 0,
            "entity_deleted": ent_row is not None,
            "subject_hash": digest,
        }

    entity_deleted = False
    purged_ids: list[str] = []
    summary_ids: list[str] = []
    audit_event: dict[str, Any] | None = None
    with store._hold_write_lock():
        prior_secure = store._conn.execute("PRAGMA secure_delete").fetchone()[0]
        store._conn.execute("PRAGMA secure_delete = ON")
        try:
            with store._write_transaction():
                conn = store._conn
                ent_row = resolve_entity(conn, ent_ref) if ent_ref is not None else None
                entity_id = str(ent_row["id"]) if ent_row is not None else (ent_ref.lower() if ent_ref else None)
                rows = _subject_matches(conn, entity_id=entity_id, principal=prin_ref)
                summary_rows = _affected_summary_rows(conn, rows)
                all_delete_rows = [*rows, *summary_rows]
                _check_holds(all_delete_rows)
                matched_ids = [str(r["id"]) for r in rows]
                summary_ids = [str(r["id"]) for r in summary_rows]
                purged_ids = sorted(set(matched_ids) | set(summary_ids))
                id_set = set(purged_ids)
                if purged_ids:
                    _relink_supersede_chains(conn, all_delete_rows)
                    for start in range(0, len(purged_ids), 500):
                        chunk = purged_ids[start : start + 500]
                        marks = ",".join("?" * len(chunk))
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
                        named = flag_memory_ids(
                            _parse_json_safe(flag["memory_ids"], []),
                            _parse_json_safe(flag["detail"], {}),
                        )
                        if id_set.intersection(named):
                            conn.execute("DELETE FROM pending_review WHERE id = ?", (flag["id"],))
                    for mid in purged_ids:
                        store._vec_queue.append(("remove", mid))
                    for start in range(0, len(purged_ids), 500):
                        chunk = purged_ids[start : start + 500]
                        marks = ",".join("?" * len(chunk))
                        conn.execute(f"DELETE FROM memories WHERE id IN ({marks})", chunk)
                entity_name_keys: list[str] = []
                if ent_row is not None:
                    raw_name = ent_row["name"]
                    if isinstance(raw_name, str) and raw_name.strip():
                        entity_name_keys.append(raw_name)
                    conn.execute("DELETE FROM memory_entities WHERE entity_id = ?", (entity_id,))
                    conn.execute("DELETE FROM entities WHERE id = ?", (entity_id,))
                    entity_deleted = True
                _scrub_subject_aux_tables(
                    conn,
                    delete_ids=id_set,
                    entity_id=entity_id,
                    entity_name_keys=entity_name_keys,
                    entity_deleted=entity_deleted,
                )
                digest = _subject_hash(entity_id=entity_id, principal=prin_ref)
                audit_event = record_audit_event(
                    store,
                    action="subject_purged",
                    tool="purge_subject",
                    client_id=client_id,
                    actor_bot="system",
                    target_ids=[],
                    detail=(
                        f"subject_hash={digest} purged={len(purged_ids)} "
                        f"summaries={len(summary_ids)} entity_deleted={int(entity_deleted)}"
                    ),
                    emit_sink=False,
                )
            if purged_ids:
                try:
                    with store._write_transaction():
                        store._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('optimize')")
                except sqlite3.Error:
                    log.exception("FTS optimize after subject purge failed")
        finally:
            store._conn.execute(f"PRAGMA secure_delete = {int(prior_secure)}")
    if audit_event is not None:
        emit_audit_sink(audit_event)
    if purged_ids or entity_deleted:
        try:
            with store._hold_write_lock():
                store._conn.execute("VACUUM")
        except sqlite3.Error:
            log.exception("VACUUM after subject purge failed")
        store.checkpoint("TRUNCATE")
    return {
        "dry_run": False,
        "matched": len(matched_ids),
        "summaries_purged": len(summary_ids),
        "purged": len(purged_ids),
        "entity_deleted": entity_deleted,
        "subject_hash": digest,
    }
