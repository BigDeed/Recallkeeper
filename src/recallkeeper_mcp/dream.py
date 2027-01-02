"""Deterministic, zero-LLM sleep-time consolidation (`dream`) for Recallkeeper.

Three strictly scoped, idempotent passes run inside identical `(scope, scope_key, sensitivity)`
buckets and never create, promote, modify, or supersede `owner_words` memories:
  1. Scoped near-duplicate review surfacing (`pending_review`, `flag_type="dream_duplicate"`).
  2. Co-occurrence entity relation discovery (`related_to`, tied to a backing `memory_id` in
     the same bucket so non-oracle `_can_view` isolation is always preserved).
  3. Draft playbook proposals (`kind="note"`, `provenance="bot_inferred"`, `enforce=True`,
     tagged `["playbook-draft", "dream-proposed", "draft-for:..."]`), checked against DLP
     secrets and `rejected_values` tombstones, with an `auto_changes` receipt compatible with
     `store.undo()`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from recallkeeper_mcp import receipts
from recallkeeper_mcp.bots import valid_ids
from recallkeeper_mcp.rejections import RejectedValueError, matching_rejection
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.secrets_guard import SecretFound, check_no_secrets
from recallkeeper_mcp.site_profile import OWNER_ENTITY, current_profile

DUPLICATE_JACCARD_THRESHOLD = 0.72
DUPLICATE_FLAG_TYPE = "dream_duplicate"
DRAFT_TAGS = ("playbook-draft", "dream-proposed")
FIX_TAGS = frozenset({"current-state", "fix", "resolution", "resolved"})
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SNIPPET_MAX = 240
_DRAFT_SCOPE_PREFIX = "dream_draft:"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _parse_json_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
        except ValueError:
            return []
        if isinstance(loaded, list):
            return [str(x) for x in loaded]
    return []


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(text.lower()))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return (len(a & b) / union) if union else 0.0


def _snippet(text: str, limit: int = _SNIPPET_MAX) -> str:
    clean = " ".join(str(text).split())
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 3)].rstrip() + "..."


def _content_hash(text: str) -> str:
    norm = " ".join(str(text).lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _is_pg_store(store: Any) -> bool:
    return (
        callable(getattr(store, "_fetchall", None))
        and callable(getattr(store, "_fetchone", None))
        and callable(getattr(store, "_execute", None))
        and callable(getattr(store, "_commit", None))
    )


def _row_dict(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return dict(row)
    return {k: row[k] for k in row.keys()}


def _bucket_of(row: dict[str, Any]) -> tuple[str, str, str]:
    scope = str(row.get("scope") or "shared")
    scope_key = str(row.get("scope_key") or "")
    sens = str(row.get("sensitivity") or "normal")
    return scope, scope_key, sens


def _bucket_label(bucket: tuple[str, str, str]) -> str:
    scope, scope_key, sens = bucket
    return f"{scope}:{scope_key}:{sens}"


def _write_scope_for(bucket: tuple[str, str, str]) -> WriteScope:
    scope, scope_key, _sens = bucket
    if scope in ("project", "team") and scope_key:
        return WriteScope(scope, scope_key)
    if scope == "private":
        return WriteScope("private")
    return WriteScope("shared")


def _table_exists_sqlite(conn: Any, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None


def _load_active_rows(
    store: Any, project: str | None, *, is_pg: bool
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    cols = (
        "id, content, kind, note, provenance, subject, tags, scope, scope_key, "
        "sensitivity, source_bot, created_at"
    )
    if is_pg:
        if project is not None:
            raw_rows = store._fetchall(
                f"SELECT {cols} FROM memories "
                "WHERE forgotten_at IS NULL AND superseded_by IS NULL AND hidden_by IS NULL "
                "AND scope = 'project' AND scope_key = %s "
                "ORDER BY created_at, id",
                [project],
            )
        else:
            raw_rows = store._fetchall(
                f"SELECT {cols} FROM memories "
                "WHERE forgotten_at IS NULL AND superseded_by IS NULL AND hidden_by IS NULL "
                "ORDER BY created_at, id",
            )
        rows = [_row_dict(r) for r in raw_rows]
        if project is not None:
            rows = [
                r
                for r in rows
                if str(r.get("scope") or "shared") == "project"
                and str(r.get("scope_key") or "") == project
            ]
        entity_map: dict[str, set[str]] = defaultdict(set)
        try:
            me_rows = store._fetchall("SELECT memory_id, entity_id FROM memory_entities")
        except Exception:  # noqa: BLE001 - optional table in minimal fake-PG cursors
            me_rows = []
        active_ids = {str(r["id"]) for r in rows}
        for mr in me_rows:
            mid = str(mr["memory_id"])
            if mid in active_ids:
                entity_map[mid].add(str(mr["entity_id"]))
        return rows, {k: sorted(v) for k, v in entity_map.items()}

    conn = store._conn
    if project is not None:
        raw_rows = conn.execute(
            f"SELECT {cols} FROM memories "
            "WHERE forgotten_at IS NULL AND superseded_by IS NULL AND hidden_by IS NULL "
            "AND scope = 'project' AND scope_key = ? "
            "ORDER BY created_at, id",
            (project,),
        ).fetchall()
    else:
        raw_rows = conn.execute(
            f"SELECT {cols} FROM memories "
            "WHERE forgotten_at IS NULL AND superseded_by IS NULL AND hidden_by IS NULL "
            "ORDER BY created_at, id",
        ).fetchall()
    rows = [_row_dict(r) for r in raw_rows]
    entity_map = defaultdict(set)
    if rows:
        active_ids = {str(r["id"]) for r in rows}
        for mid, eid in conn.execute("SELECT memory_id, entity_id FROM memory_entities").fetchall():
            smid = str(mid)
            if smid in active_ids:
                entity_map[smid].add(str(eid))
    return rows, {k: sorted(v) for k, v in entity_map.items()}


def _load_existing_relations(
    store: Any,
    active_rows: list[dict[str, Any]],
    *,
    is_pg: bool,
) -> tuple[bool, set[tuple[str, str]], dict[tuple[str, str, str], set[tuple[str, str]]]]:
    """Return `(has_relations, global_unlinked_pairs, pairs_by_bucket)`.

    Bucketed edges are keyed by their backing memory's `(scope, scope_key, sensitivity)` so one
    bucket's edge never suppresses or reveals another bucket's co-occurrence pair.
    """
    if not callable(getattr(store, "add_entity_relation", None)):
        return False, set(), {}
    global_pairs: set[tuple[str, str]] = set()
    bucket_pairs: dict[tuple[str, str, str], set[tuple[str, str]]] = defaultdict(set)

    if is_pg:
        try:
            er_rows = store._fetchall(
                "SELECT source_entity, target_entity, memory_id FROM entity_relations"
            )
        except Exception:  # noqa: BLE001 - tolerate pre-v12/minimal fake-PG cursor
            return False, set(), {}
        mem_buckets: dict[str, tuple[str, str, str]] = {
            str(r["id"]): _bucket_of(r) for r in active_rows
        }
        missing_ids = {
            str(r["memory_id"])
            for r in er_rows
            if r.get("memory_id") is not None and str(r["memory_id"]) not in mem_buckets
        }
        if missing_ids:
            try:
                for mr in store._fetchall(
                    "SELECT id, scope, scope_key, sensitivity FROM memories"
                ):
                    mid = str(mr["id"])
                    if mid in missing_ids:
                        mem_buckets[mid] = _bucket_of(_row_dict(mr))
            except Exception:  # noqa: BLE001 - keep minimal fake-PG cursors working
                pass
        for r in er_rows:
            a, b = str(r["source_entity"]), str(r["target_entity"])
            pair = (a, b) if a <= b else (b, a)
            mid_raw = r.get("memory_id")
            if mid_raw is None:
                global_pairs.add(pair)
            else:
                bkt = mem_buckets.get(str(mid_raw))
                if bkt is not None:
                    bucket_pairs[bkt].add(pair)
        return True, global_pairs, bucket_pairs

    conn = store._conn
    if not _table_exists_sqlite(conn, "entity_relations"):
        return False, set(), {}
    query = (
        "SELECT er.source_entity, er.target_entity, er.memory_id, "
        "m.id AS mem_exists, m.scope, m.scope_key, m.sensitivity "
        "FROM entity_relations er "
        "LEFT JOIN memories m ON m.id = er.memory_id"
    )
    for row in conn.execute(query).fetchall():
        a, b = str(row["source_entity"]), str(row["target_entity"])
        pair = (a, b) if a <= b else (b, a)
        if row["memory_id"] is None:
            global_pairs.add(pair)
        elif row["mem_exists"] is not None:
            bkt = (
                str(row["scope"] or "shared"),
                str(row["scope_key"] or ""),
                str(row["sensitivity"] or "normal"),
            )
            bucket_pairs[bkt].add(pair)
    return True, global_pairs, bucket_pairs


def _load_disabled_scopes(store: Any, *, is_pg: bool) -> set[str]:
    if is_pg:
        try:
            rows = store._fetchall(
                "SELECT scope FROM summary_state WHERE disabled = 1 AND scope LIKE %s",
                [_DRAFT_SCOPE_PREFIX + "%"],
            )
            return {str(r["scope"]) for r in rows}
        except Exception:  # noqa: BLE001 - minimal fake-PG cursors may omit summary_state
            return set()
    conn = store._conn
    if not _table_exists_sqlite(conn, "summary_state"):
        return set()
    return {
        str(r[0])
        for r in conn.execute(
            "SELECT scope FROM summary_state WHERE disabled = 1 AND scope LIKE ?",
            (_DRAFT_SCOPE_PREFIX + "%",),
        ).fetchall()
    }


def _duplicate_fingerprint(id_a: str, id_b: str) -> str:
    lo, hi = (id_a, id_b) if id_a <= id_b else (id_b, id_a)
    payload = f"{DUPLICATE_FLAG_TYPE}\x00{lo}\x00{hi}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def _flag_duplicate(
    store: Any,
    *,
    id_a: str,
    id_b: str,
    bucket: tuple[str, str, str],
    jaccard: float,
    now: str,
    dry_run: bool,
    is_pg: bool,
) -> bool:
    fp = _duplicate_fingerprint(id_a, id_b)
    mids = sorted([id_a, id_b])
    summary = "Two similar notes in the same scope may be duplicates."
    detail_json = json.dumps(
        {
            "bucket": _bucket_label(bucket),
            "jaccard": round(jaccard, 4),
            "source": "dream",
        },
        sort_keys=True,
    )
    if is_pg:
        existing = store._fetchone(
            "SELECT id FROM pending_review WHERE fingerprint = %s",
            [fp],
        )
        if existing is not None:
            return False
        if dry_run:
            return True
        with store._lock:
            try:
                existing = store._fetchone(
                    "SELECT id FROM pending_review WHERE fingerprint = %s",
                    [fp],
                )
                if existing is not None:
                    return False
                store._execute(
                    "INSERT INTO pending_review ("
                    "fingerprint, flag_type, severity, entity_id, memory_ids, summary, detail, "
                    "status, created_at, last_seen_at"
                    ") VALUES (%s, %s, %s, NULL, %s::jsonb, %s, %s::jsonb, 'pending', %s, %s)",
                    [fp, DUPLICATE_FLAG_TYPE, "low", json.dumps(mids), summary, detail_json, now, now],
                )
                store._commit()
            except Exception:
                store._rollback()
                raise
        return True

    conn = store._conn
    if not _table_exists_sqlite(conn, "pending_review"):
        return False
    existing = conn.execute(
        "SELECT id FROM pending_review WHERE fingerprint = ?",
        (fp,),
    ).fetchone()
    if existing is not None:
        return False
    if dry_run:
        return True
    with store._write_transaction(touches_memories=False):
        existing = conn.execute(
            "SELECT id FROM pending_review WHERE fingerprint = ?",
            (fp,),
        ).fetchone()
        if existing is not None:
            return False
        conn.execute(
            "INSERT INTO pending_review ("
            "fingerprint, flag_type, severity, entity_id, memory_ids, summary, detail, "
            "status, created_at, last_seen_at"
            ") VALUES (?, ?, ?, NULL, ?, ?, ?, 'pending', ?, ?)",
            (fp, DUPLICATE_FLAG_TYPE, "low", json.dumps(mids), summary, detail_json, now, now),
        )
    return True


def _write_draft_receipt(
    store: Any,
    *,
    draft_id: str,
    fail_id: str,
    fix_id: str,
    disabled_scope: str,
    now: str,
    is_pg: bool,
) -> str | None:
    description = "Recallkeeper drafted a playbook note from a failed attempt and fix."
    memory_ids = sorted({draft_id, fail_id, fix_id})
    ref = {
        "summary_id": draft_id,
        "scope": disabled_scope,
        "source": "dream",
        "source_ids": sorted([fail_id, fix_id]),
    }
    if is_pg:
        key = receipts.new_key(f"receipt\x00summary_built\x00{draft_id}")
        with store._lock:
            try:
                store._execute(
                    "INSERT INTO auto_changes ("
                    "key, created_at, kind, description, memory_ids, ref, actor"
                    ") VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)",
                    [
                        key,
                        now,
                        "summary_built",
                        description,
                        json.dumps(memory_ids),
                        json.dumps(ref, sort_keys=True),
                        "dream",
                    ],
                )
                store._commit()
            except Exception:
                store._rollback()
                raise
        return key
    with store._write_transaction(touches_memories=False):
        return receipts.write_receipt(
            store,
            "summary_built",
            description,
            memory_ids=memory_ids,
            ref=ref,
            actor="dream",
            now=now,
        )


def _format_draft_content(topic_label: str, fail_text: str, fix_text: str) -> str:
    return (
        f"Draft playbook: {topic_label}\n"
        f"Trigger: {topic_label}\n"
        "Steps:\n"
        f"- Review failed attempt: {_snippet(fail_text)}\n"
        f"- Apply fix: {_snippet(fix_text)}\n"
        f"Verification: Confirm {topic_label} resolves the issue."
    )


def _is_rejected_sqlite(
    store: Any,
    *,
    content: str,
    subject: str | None,
    bot: str,
    client_id: str,
    entities: list[str],
    tags: list[str],
) -> bool:
    if not _table_exists_sqlite(store._conn, "rejected_values"):
        return False
    return (
        matching_rejection(
            store,
            _content_hash(content),
            content,
            subject,
            owner_words=False,
            bot=bot,
            client_id=client_id,
            entities=entities,
            tags=tags,
        )
        is not None
    )


def _pick_draft_bot(row: dict[str, Any], owner_id: str) -> str:
    cand = str(row.get("source_bot") or "").strip()
    if cand and cand in valid_ids():
        return cand
    return owner_id


def run_dream(
    store: Any,
    *,
    project: str | None = None,
    client_id: str = "fleet",
    dry_run: bool = False,
    max_proposals: int = 20,
) -> dict[str, Any]:
    """Run deterministic sleep-time consolidation across isolated scope/sensitivity buckets."""
    cap = max(0, int(max_proposals))
    is_pg = _is_pg_store(store)
    owner_id = current_profile().owner_id
    viewer = owner_id if client_id == "fleet" else None
    now = _utc_now()
    can_view = getattr(store, "_can_view", None)

    rows, entity_map = _load_active_rows(store, project, is_pg=is_pg)
    if callable(can_view):
        rows = [r for r in rows if bool(can_view(r, viewer, client_id))]

    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[_bucket_of(row)].append(row)

    has_relations, global_rel_pairs, bucket_rel_pairs = _load_existing_relations(
        store, rows, is_pg=is_pg
    )
    disabled_scopes = _load_disabled_scopes(store, is_pg=is_pg)

    duplicates_flagged = 0
    relations_proposed = 0
    playbook_drafts = 0
    skipped_secrets = 0
    skipped_rejected = 0
    last_receipt_key: str | None = None

    def _remaining() -> int:
        return cap - (duplicates_flagged + relations_proposed + playbook_drafts)

    for bucket in sorted(buckets):
        if _remaining() <= 0:
            break
        bucket_rows = buckets[bucket]

        # 1) Scoped near-duplicate review surfacing (non-owner_words only).
        dup_candidates = [
            r for r in bucket_rows if str(r.get("provenance") or "") != "owner_words"
        ]
        tok_cache = [(_tokens(str(r.get("content") or "")), r) for r in dup_candidates]
        for i in range(len(tok_cache)):
            if _remaining() <= 0:
                break
            tok_a, row_a = tok_cache[i]
            if not tok_a:
                continue
            for j in range(i + 1, len(tok_cache)):
                if _remaining() <= 0:
                    break
                tok_b, row_b = tok_cache[j]
                if not tok_b:
                    continue
                score = _jaccard(tok_a, tok_b)
                if score < DUPLICATE_JACCARD_THRESHOLD:
                    continue
                if _flag_duplicate(
                    store,
                    id_a=str(row_a["id"]),
                    id_b=str(row_b["id"]),
                    bucket=bucket,
                    jaccard=score,
                    now=now,
                    dry_run=dry_run,
                    is_pg=is_pg,
                ):
                    duplicates_flagged += 1

        # 2) Co-occurrence entity relation discovery strictly inside this bucket.
        if has_relations and _remaining() > 0:
            existing_bucket_pairs = bucket_rel_pairs[bucket]
            pair_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for row in bucket_rows:
                ents = entity_map.get(str(row["id"]), [])
                if len(ents) < 2:
                    continue
                for i in range(len(ents)):
                    for j in range(i + 1, len(ents)):
                        a, b = ents[i], ents[j]
                        if a == b:
                            continue
                        pair = (a, b) if a <= b else (b, a)
                        pair_rows[pair].append(row)
            ranked_pairs = sorted(
                pair_rows.items(),
                key=lambda item: (-len(item[1]), item[0][0], item[0][1]),
            )
            for (src_ent, tgt_ent), supporting in ranked_pairs:
                if _remaining() <= 0:
                    break
                if (
                    len(supporting) < 2
                    or (src_ent, tgt_ent) in existing_bucket_pairs
                    or (src_ent, tgt_ent) in global_rel_pairs
                ):
                    continue
                non_owner = [
                    r for r in supporting if str(r.get("provenance") or "") != "owner_words"
                ]
                backing = non_owner[0] if non_owner else supporting[0]
                if dry_run:
                    existing_bucket_pairs.add((src_ent, tgt_ent))
                    relations_proposed += 1
                    continue
                try:
                    store.add_entity_relation(
                        src_ent,
                        "related_to",
                        tgt_ent,
                        memory_id=str(backing["id"]),
                        viewer=viewer,
                        client_id=client_id,
                    )
                    existing_bucket_pairs.add((src_ent, tgt_ent))
                    relations_proposed += 1
                except ValueError:
                    continue

        # 3) Draft playbook proposals from non-owner_words failed-attempt + fix pairs.
        if _remaining() <= 0:
            break
        existing_subjects: set[str] = set()
        existing_entities: set[str] = set()
        existing_draft_for: set[str] = set()
        fails: list[dict[str, Any]] = []
        fixes: list[dict[str, Any]] = []

        for row in bucket_rows:
            tags_lower = {t.strip().lower() for t in _parse_json_list(row.get("tags"))}
            subj = str(row.get("subject") or "").strip().lower()
            ents = [e for e in entity_map.get(str(row["id"]), []) if e != OWNER_ENTITY]
            if "playbook" in tags_lower or "playbook-draft" in tags_lower:
                if subj:
                    existing_subjects.add(subj)
                existing_entities.update(ents)
                for tag in tags_lower:
                    if tag.startswith("draft-for:"):
                        existing_draft_for.add(tag[len("draft-for:") :])
                continue
            if str(row.get("provenance") or "") == "owner_words":
                continue
            if "failed-attempt" in tags_lower:
                fails.append(row)
            elif tags_lower & FIX_TAGS:
                fixes.append(row)

        if not fails or not fixes:
            continue

        b_label = _bucket_label(bucket)
        write_scope = _write_scope_for(bucket)
        bucket_sens = bucket[2]

        for fail_row in fails:
            if _remaining() <= 0:
                break
            fail_id = str(fail_row["id"])
            fail_subj = str(fail_row.get("subject") or "").strip().lower()
            fail_ents = {
                e for e in entity_map.get(fail_id, []) if e != OWNER_ENTITY
            }
            for fix_row in fixes:
                if _remaining() <= 0:
                    break
                fix_id = str(fix_row["id"])
                if fix_id == fail_id:
                    continue
                fix_subj = str(fix_row.get("subject") or "").strip().lower()
                fix_ents = {
                    e for e in entity_map.get(fix_id, []) if e != OWNER_ENTITY
                }
                shared_ents = sorted(fail_ents & fix_ents)
                if fail_subj and fix_subj and fail_subj == fix_subj:
                    topic_key = f"subject:{fail_subj}"
                    topic_label = str(fail_row.get("subject") or fail_subj).strip()
                    draft_subject: str | None = topic_label
                    covered = fail_subj in existing_subjects
                elif shared_ents:
                    topic_key = f"entity:{shared_ents[0]}"
                    topic_label = shared_ents[0]
                    draft_subject = str(
                        fail_row.get("subject") or fix_row.get("subject") or shared_ents[0]
                    ).strip()
                    covered = shared_ents[0] in existing_entities
                else:
                    continue

                disabled_scope = f"{_DRAFT_SCOPE_PREFIX}{b_label}:{topic_key}"
                if (
                    covered
                    or topic_key in existing_draft_for
                    or disabled_scope in disabled_scopes
                ):
                    continue

                draft_tags = [*DRAFT_TAGS, f"draft-for:{topic_key}"]
                draft_content = _format_draft_content(
                    topic_label,
                    str(fail_row.get("content") or ""),
                    str(fix_row.get("content") or ""),
                )
                try:
                    check_no_secrets(
                        draft_content,
                        draft_subject,
                        " ".join(draft_tags),
                        str(fail_row.get("content") or ""),
                        str(fix_row.get("content") or ""),
                    )
                except SecretFound:
                    skipped_secrets += 1
                    existing_draft_for.add(topic_key)
                    continue

                draft_bot = (
                    owner_id
                    if bucket[0] == "private"
                    else _pick_draft_bot(fix_row, owner_id)
                )
                if not is_pg and (
                    _is_rejected_sqlite(
                        store,
                        content=draft_content,
                        subject=draft_subject,
                        bot=draft_bot,
                        client_id=client_id,
                        entities=shared_ents,
                        tags=draft_tags,
                    )
                    or _is_rejected_sqlite(
                        store,
                        content=str(fail_row.get("content") or ""),
                        subject=str(fail_row.get("subject") or "") or None,
                        bot=draft_bot,
                        client_id=client_id,
                        entities=sorted(fail_ents),
                        tags=_parse_json_list(fail_row.get("tags")),
                    )
                    or _is_rejected_sqlite(
                        store,
                        content=str(fix_row.get("content") or ""),
                        subject=str(fix_row.get("subject") or "") or None,
                        bot=draft_bot,
                        client_id=client_id,
                        entities=sorted(fix_ents),
                        tags=_parse_json_list(fix_row.get("tags")),
                    )
                ):
                    skipped_rejected += 1
                    existing_draft_for.add(topic_key)
                    continue

                if dry_run:
                    existing_draft_for.add(topic_key)
                    playbook_drafts += 1
                    break

                try:
                    out = store.remember_detailed(
                        draft_content,
                        "note",
                        draft_bot,
                        tags=draft_tags,
                        subject=draft_subject,
                        entities=shared_ents or None,
                        provenance="bot_inferred",
                        enforce=True,
                        sensitivity=bucket_sens,
                        client_id=client_id,
                        write_scope=write_scope,
                    )
                except SecretFound:
                    skipped_secrets += 1
                    existing_draft_for.add(topic_key)
                    continue
                except RejectedValueError:
                    skipped_rejected += 1
                    existing_draft_for.add(topic_key)
                    continue

                existing_draft_for.add(topic_key)
                if out.get("duplicate"):
                    continue
                draft_id = str(out["id"])
                rkey = _write_draft_receipt(
                    store,
                    draft_id=draft_id,
                    fail_id=fail_id,
                    fix_id=fix_id,
                    disabled_scope=disabled_scope,
                    now=now,
                    is_pg=is_pg,
                )
                if rkey is not None:
                    last_receipt_key = rkey
                playbook_drafts += 1
                break

    return {
        "dry_run": bool(dry_run),
        "duplicates_flagged": duplicates_flagged,
        "relations_proposed": relations_proposed,
        "playbook_drafts": playbook_drafts,
        "skipped_secrets": skipped_secrets,
        "skipped_rejected": skipped_rejected,
        "receipt_key": last_receipt_key,
    }
