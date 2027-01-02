"""Full 26-tool, governance, and runtime parity mixin for PostgresMemoryStore.

All SQL queries use strict ``%s`` parameterization and reuse Recallkeeper's central
visibility, scope, BubbleV1, secrets-guard, sensitivity, provenance, and audit helpers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import secrets
import uuid
from collections import Counter, deque
from collections.abc import Sequence
from contextlib import AbstractContextManager
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Protocol

from recallkeeper_mcp.ask import (
    CONFIDENCE_LEVELS,
    UNAVAILABLE,
    how_lines,
    unavailable_ask,
    unavailable_brief,
)
from recallkeeper_mcp.bots import canonical_bot, require_bot
from recallkeeper_mcp.bubbles import (
    BUBBLE_PRIORITY_TAGS,
    DEFAULT_BUDGET,
    BubbleItem,
    BubbleV1,
    clamp_budget,
    empty_bubble,
    item_from_row,
    pack_bubble,
    parse_since,
    prune_stale_next_steps,
    unchanged_bubble,
)
from recallkeeper_mcp.client_policy import get_policy, may_replace_owner_rules, owner_level
from recallkeeper_mcp.crypto_at_rest import (
    Keyring,
    decrypt_content,
    encrypt_content,
    is_encrypted,
    load_keyring,
    should_encrypt_sensitivity,
)
from recallkeeper_mcp.dates import normalize_created_at, parse_created_at, parse_iso_date
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.entities import (
    ENTITY_TYPES,
    EntityMatcher,
    memory_haystack,
    norm_text,
    slugify,
)
from recallkeeper_mcp.entity_graph import (
    _hop_weight,
    _today_iso,
    is_currently_expired_validity,
    is_valid_at,
    normalize_as_of,
    normalize_relation,
    validate_validity,
)
from recallkeeper_mcp.ingest import ref_hash as ingest_ref_hash
from recallkeeper_mcp.kinds import parse_kind
from recallkeeper_mcp.policy_enforcement import strip_owner_words_if_needed
from recallkeeper_mcp.provenance import GOVERNED_KINDS, decide_kind, default_provenance
from recallkeeper_mcp.rejections import RejectedValueError
from recallkeeper_mcp.scopes import WriteScope, call_scope, visibility_now
from recallkeeper_mcp.secrets_guard import SecretFound, check_no_secrets
from recallkeeper_mcp.sensitivity import classify, parse_sensitivity, privileged_listing, rank, resolve_viewer
from recallkeeper_mcp.site_profile import current_profile
from recallkeeper_mcp.store_locks import content_hash, normalize_content, parse_tags, utc_now_iso
from recallkeeper_mcp.visibility import FLEET_CLIENT_ID, _projects_of, _teams_of, report_scope_for, scope_for

log = logging.getLogger(__name__)

_MAX_INGEST_BATCH = 200
_FEEDBACK_NOTE_CHARS = 300
_RECEIPTS_MAX = 100
_MAX_CARDS = 50
_MAX_AUDIT_LIMIT = 500
_BUBBLE_CORE_LIMIT = 64
_BUBBLE_DETAIL_LIMIT = 64
_SUMMARY_TAG = "summary"
_SUMMARY_BOT = "system"
_SINGLETON_BRANCH_TAGS = frozenset({"goal", "current-state", "next-step"})
_PROMOTE_SINGLETON_TAGS = frozenset({"goal", "current-state"})
_BRANCH_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._/\-]{0,63}$")
_PLAYBOOK_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._\-]{1,}")
_PLAYBOOK_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "how", "what",
        "when", "why", "into", "about", "are", "was", "were", "have", "has",
        "not", "but", "you", "your", "our", "all", "can", "will",
    }
)


def _split_project_branch_local(project: str) -> tuple[str, str | None]:
    try:
        from recallkeeper_mcp import bubbles as _bubbles_mod

        fn = getattr(_bubbles_mod, "split_project_branch", None)
    except ImportError:
        fn = None
    if fn is not None:
        return fn(project)
    raw = (project or "").strip()
    if "@" not in raw:
        clean = _norm_project_key(raw)
        if not clean:
            raise ValueError("Project name must not be empty.")
        return clean, None
    base, branch = raw.split("@", 1)
    clean_base = _norm_project_key(base)
    clean_branch = branch.strip().lower()
    if not clean_base:
        raise ValueError("Project name must not be empty.")
    if (
        not clean_branch
        or ".." in clean_branch
        or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in clean_branch)
        or not _BRANCH_NAME_RE.fullmatch(clean_branch)
    ):
        raise ValueError(f"Invalid branch name {branch!r}.")
    return clean_base, clean_branch


def _pg_branch_sql(branch: str | None) -> tuple[str, list[Any]]:
    if branch is None:
        return (
            " AND NOT EXISTS ("
            "SELECT 1 FROM jsonb_array_elements_text(m.tags) t "
            "WHERE LEFT(LOWER(t), 7) = 'branch:')",
            [],
        )
    return (
        " AND ("
        "NOT EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.tags) t WHERE LEFT(LOWER(t), 7) = 'branch:')"
        " OR EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.tags) t WHERE LOWER(t) = %s)"
        ")",
        [f"branch:{branch.lower()}"],
    )


def _row_matches_branch(tags: Sequence[str], branch: str | None) -> bool:
    btags = [t.strip().lower()[7:] for t in tags if t.strip().lower().startswith("branch:")]
    if not btags:
        return True
    if branch is None:
        return False
    return branch.lower() in btags


def _row_has_branch_tag(tags: Sequence[str], branch: str) -> bool:
    needle = f"branch:{branch.lower()}"
    return any(t.strip().lower() == needle for t in tags)


def _playbook_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _PLAYBOOK_TOKEN_RE.findall((text or "").lower())
        if len(tok) >= 3 and tok not in _PLAYBOOK_STOPWORDS
    }


def _plain_pg_text(row: dict[str, Any]) -> str:
    raw = str(row.get("content") or "")
    return decrypt_content(raw, memory_id=str(row["id"])) if is_encrypted(raw) else raw


def _plain_pg_row(row: dict[str, Any]) -> dict[str, Any]:
    raw = row.get("content")
    if isinstance(raw, str) and is_encrypted(raw):
        out = dict(row)
        out["content"] = decrypt_content(raw, memory_id=str(row["id"]))
        return out
    return row


def _playbook_match_key(
    row: dict[str, Any], tags: Sequence[str], topic_low: str, topic_tokens: set[str]
) -> tuple[int, int] | None:
    triggers = [
        t.strip().lower()[8:].strip()
        for t in tags
        if t.strip().lower().startswith("trigger:") and t.strip().lower()[8:].strip()
    ]
    exact_hit = 0
    best_overlap = 0
    for trig in triggers:
        if trig in topic_low or (len(topic_low) >= 4 and topic_low in trig):
            exact_hit = 1
        ov = len(_playbook_tokens(trig) & topic_tokens)
        if ov > best_overlap:
            best_overlap = ov
    content_low = _plain_pg_text(row).lower()
    if not exact_hit and topic_low and len(topic_low) >= 4 and topic_low in content_low:
        exact_hit = 1
    first_line = content_low.splitlines()[0] if content_low else ""
    text_ov = len(_playbook_tokens(first_line) & topic_tokens)
    if text_ov > best_overlap:
        best_overlap = text_ov
    if exact_hit == 0 and best_overlap == 0:
        content_ov = len(_playbook_tokens(content_low) & topic_tokens)
        if content_ov > best_overlap:
            best_overlap = content_ov
    if exact_hit == 0 and best_overlap == 0:
        return None
    return (exact_hit, best_overlap)


def _pg_feedback_counts(host: _PgHost, memory_ids: Sequence[str]) -> dict[str, dict[str, int]]:
    ids = sorted({str(m) for m in memory_ids if m})
    out: dict[str, dict[str, int]] = {
        mid: {"right": 0, "wrong": 0, "unclear": 0} for mid in ids
    }
    if not ids:
        return out
    marks = ",".join("%s" for _ in ids)
    rows = host._fetchall(
        f"SELECT memory_id, rating, COUNT(*) AS cnt FROM feedback "
        f"WHERE memory_id IN ({marks}) GROUP BY memory_id, rating",
        ids,
    )
    for r in rows:
        mid = str(r.get("memory_id") or "")
        rating = str(r.get("rating") or "").strip().lower()
        if mid in out and rating in ("right", "wrong", "unclear"):
            out[mid][rating] = int(r.get("cnt") or 0)
    return out


def _apply_blocked_by_readiness(
    detail_candidates: list[tuple[str, BubbleItem, str | None]],
    unresolved_ids: set[str],
    *,
    extra_candidates: Sequence[tuple[str, BubbleItem, str | None]] = (),
) -> list[tuple[str, BubbleItem, str | None]]:
    blocker_map: dict[str, set[str]] = {}
    step_map: dict[str, set[str]] = {}
    for mid, item, subj in (*extra_candidates, *detail_candidates):
        low_tags = {t.strip().lower() for t in item["tags"]}
        if "blocker" in low_tags:
            blocker_map.setdefault(mid[:8].lower(), set()).add(mid)
            if subj and str(subj).strip():
                norm_subj = " ".join(str(subj).strip().lower().split())
                blocker_map.setdefault(norm_subj, set()).add(mid)
            for t in low_tags:
                if t.startswith("blocker:") and t[8:].strip():
                    blocker_map.setdefault(t[8:].strip(), set()).add(mid)
                elif t.startswith("step:") and t[5:].strip():
                    blocker_map.setdefault(t[5:].strip(), set()).add(mid)
        if "next-step" in low_tags:
            for t in low_tags:
                if t.startswith("step:") and t[5:].strip():
                    step_map.setdefault(t[5:].strip(), set()).add(mid)

    next_indices: list[int] = []
    unblocked_next: list[tuple[str, BubbleItem, str | None]] = []
    blocked_next: list[tuple[str, BubbleItem, str | None]] = []
    for idx, entry in enumerate(detail_candidates):
        mid, item, _subj = entry
        low_tags = {t.strip().lower() for t in item["tags"]}
        if "next-step" not in low_tags:
            continue
        deps = [
            t[11:].strip()
            for t in low_tags
            if t.startswith("blocked-by:") and t[11:].strip()
        ]
        is_blocked = any(
            any(other != mid for other in blocker_map.get(dep, ()))
            or any(other != mid for other in step_map.get(dep, ()))
            for dep in deps
        )
        next_indices.append(idx)
        if is_blocked:
            unresolved_ids.add(mid)
            blocked_next.append(entry)
        else:
            unblocked_next.append(entry)

    if not next_indices:
        return detail_candidates
    out = list(detail_candidates)
    for pos, entry in zip(next_indices, [*unblocked_next, *blocked_next], strict=True):
        out[pos] = entry
    return out


def _pg_temporal_sql(
    as_of_day: str | None,
    today_iso: str,
    *,
    include_superseded: bool = False,
    alias: str = "m",
) -> tuple[str, list[Any]]:
    """Build Postgres WHERE predicates for active expiry or point-in-time as_of."""
    if as_of_day is None:
        if include_superseded:
            return "", []
        return (
            f" AND {alias}.superseded_by IS NULL"
            f" AND (NULLIF({alias}.valid_until, '') IS NULL"
            f" OR SUBSTRING({alias}.valid_until, 1, 10) >= %s)",
            [today_iso],
        )
    return (
        f" AND SUBSTRING({alias}.created_at, 1, 10) <= %s"
        f" AND (NULLIF({alias}.valid_from, '') IS NULL"
        f" OR SUBSTRING({alias}.valid_from, 1, 10) <= %s)"
        f" AND (NULLIF({alias}.valid_until, '') IS NULL"
        f" OR SUBSTRING({alias}.valid_until, 1, 10) >= %s)"
        f" AND ({alias}.superseded_by IS NULL"
        " OR EXISTS (SELECT 1 FROM memories succ"
        f" WHERE succ.id = {alias}.superseded_by"
        " AND SUBSTRING(succ.created_at, 1, 10) > %s))",
        [as_of_day, as_of_day, as_of_day, as_of_day],
    )


class _PgHost(Protocol):
    vector_dim: int
    embeddings: EmbeddingService
    @property
    def _lock(self) -> AbstractContextManager[Any]: ...
    _closed: bool

    def _acquire_read_conn(self) -> AbstractContextManager[Any]: ...
    def _ensure_open(self) -> None: ...
    def _execute(self, sql: str, params: Sequence[Any] = ()) -> Any: ...
    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None: ...
    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]: ...
    def _commit(self) -> None: ...
    def _rollback(self) -> None: ...
    def _can_view(self, row: dict[str, Any], viewer: str | None, client_id: str) -> bool: ...
    def _resolve_entity_id(self, ref: str) -> str | None: ...
    def _can_view_entity(self, entity_id: str, viewer: str | None, client_id: str) -> bool: ...
    def _visible_entity_ids(self, viewer: str | None, client_id: str) -> set[str]: ...
    def _flag_visible(
        self, memory_ids: Sequence[str], viewer: str | None, client_id: str
    ) -> bool: ...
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
    ) -> None: ...
    def metrics_gauges(self) -> tuple[int, int]: ...
    def review_cards(
        self,
        limit: int = 5,
        include_info: bool = False,
        viewer: str | None = None,
        client_id: str = "fleet",
        with_last_run: bool = True,
    ) -> dict[str, Any]: ...
    @staticmethod
    def _memory_item(
        row: dict[str, Any],
        *,
        score: float | None = None,
        cosine: float | None = None,
        matched_by: str | None = None,
    ) -> dict[str, Any]: ...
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
    ) -> dict[str, Any]: ...
    def add_entity(
        self,
        name: str,
        etype: str = "thing",
        aliases: list[str] | None = None,
        description: str = "",
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]: ...
    def add_entity_relation(
        self,
        source_entity: str,
        relation: str,
        target_entity: str,
        *,
        memory_id: str | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
        weight: float = 1.0,
        created_at: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> str: ...
    def _pg_relation_visible(
        self,
        edge: dict[str, Any],
        *,
        as_of_day: str | None,
        today_iso: str,
        viewer: str | None,
        client_id: str,
    ) -> bool: ...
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
        floor: Any = None,
        include_hidden: bool = False,
        as_of: str | date | None = None,
    ) -> list[dict[str, Any]]: ...
    def decisions(
        self,
        subject: str | None = None,
        since: str | None = None,
        limit: int = 50,
        only_owner_words: bool = False,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> list[dict[str, Any]]: ...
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
    ) -> dict[str, Any]: ...


def _json_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            return []
        return [str(x) for x in loaded] if isinstance(loaded, list) else []
    return []


def _json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return dict(loaded) if isinstance(loaded, dict) else {}
    return {}


def _entity_dict(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "name": str(row["name"]),
        "type": str(row["type"]),
        "aliases": _json_list(row.get("aliases")),
        "description": str(row.get("description") or ""),
        "created_at": str(row.get("created_at") or ""),
        "source": str(row.get("source") or "manual"),
    }


def _vis_sql(
    viewer: str | None, client_id: str, *, report: bool = False, alias: str = "m"
) -> tuple[str, list[Any]]:
    vis = report_scope_for(viewer, client_id) if report else scope_for(viewer, client_id)
    sql, params = vis.sql_fragment(alias)
    if vis.rule is not None:
        gate_sql, gate_params = vis.rule.sql_fragment(alias, visibility_now())
        sql += gate_sql
        params = [*params, *gate_params]
    return sql.replace("?", "%s"), params


def _is_summary_row(row: dict[str, Any]) -> bool:
    tags = {t.lower() for t in _json_list(row.get("tags"))}
    return str(row.get("source_bot") or "") == _SUMMARY_BOT and _SUMMARY_TAG in tags


def _is_governed_row(row: dict[str, Any]) -> bool:
    if str(row.get("provenance") or "") == "owner_words":
        return True
    kind = str(row.get("kind") or "")
    req = str(row.get("requested_kind") or "")
    return kind in GOVERNED_KINDS or req in GOVERNED_KINDS


def _fingerprint(flag_type: str, memory_ids: Sequence[str]) -> str:
    payload = f"{flag_type}:{','.join(sorted(str(x) for x in memory_ids))}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _like_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _parse_json_any(raw: Any, fallback: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return fallback
    return fallback


def _scrub_pg_aux_tables(
    host: _PgHost,
    *,
    delete_ids: set[str],
    entity_id: str | None = None,
    entity_name_keys: Sequence[str] = (),
    entity_deleted: bool = False,
    scrub_rejected: bool = True,
) -> None:
    """Mirror compliance._scrub_subject_aux_tables for Postgres backends."""
    for mid in sorted(delete_ids):
        host._execute("DELETE FROM feedback WHERE memory_id = %s", [mid])
        if scrub_rejected:
            host._execute("DELETE FROM rejected_values WHERE memory_id = %s", [mid])
        host._execute("DELETE FROM summary_state WHERE summary_id = %s", [mid])
        host._execute("DELETE FROM entity_relations WHERE memory_id = %s", [mid])
    if entity_deleted and entity_id is not None:
        host._execute(
            "DELETE FROM entity_relations WHERE source_entity = %s OR target_entity = %s",
            [entity_id, entity_id],
        )
    if entity_deleted and entity_id is not None:
        esc_eid = _like_escape(entity_id)
        host._execute(
            "DELETE FROM summary_state WHERE scope = %s "
            "OR scope LIKE %s ESCAPE '\\' "
            "OR scope LIKE %s ESCAPE '\\' "
            "OR scope LIKE %s ESCAPE '\\'",
            [
                f"series:{entity_id}",
                f"series:{esc_eid}:%",
                f"project:%:series:{esc_eid}",
                f"project:%:series:{esc_eid}:%",
            ],
        )
        for name_key in {
            entity_id.strip().lower(),
            *(k.strip().lower() for k in entity_name_keys if k and k.strip()),
        }:
            host._execute("DELETE FROM summary_state WHERE scope = %s", [f"entity:{name_key}"])
        for rv in host._fetchall("SELECT id, subject_key FROM rejected_values"):
            subj = _parse_json_any(rv.get("subject_key"), None)
            if isinstance(subj, dict):
                ents = subj.get("entities")
                if isinstance(ents, list) and entity_id in {str(x) for x in ents}:
                    host._execute("DELETE FROM rejected_values WHERE id = %s", [rv["id"]])
    for fl in host._fetchall("SELECT id, entity_id, memory_ids FROM pending_review"):
        fids = set(_json_list(fl.get("memory_ids")))
        if (fids & delete_ids) or (entity_deleted and entity_id and fl.get("entity_id") == entity_id):
            host._execute("DELETE FROM pending_review WHERE id = %s", [int(fl["id"])])
    for ac in host._fetchall("SELECT id, memory_ids, ref FROM auto_changes"):
        ac_mids = _parse_json_any(ac.get("memory_ids"), [])
        hit = isinstance(ac_mids, list) and bool(delete_ids.intersection(str(x) for x in ac_mids))
        if not hit:
            raw_ref = ac.get("ref")
            if entity_deleted and entity_id is not None and raw_ref == entity_id:
                hit = True
            else:
                ref_obj = _parse_json_any(raw_ref, None)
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
                    elif (
                        entity_deleted
                        and entity_id is not None
                        and ref_obj.get("entity_id") == entity_id
                    ):
                        hit = True
        if hit:
            host._execute("DELETE FROM auto_changes WHERE id = %s", [int(ac["id"])])


def _subject_hash(entity_id: str | None, principal: str | None) -> str:
    canonical = json.dumps(
        {"entity": entity_id, "principal": principal},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _audit_partition(row: dict[str, Any]) -> tuple[str, str, str]:
    sc = str(row.get("scope") or "shared")
    sk = str(row.get("scope_key") or "")
    author = (
        (canonical_bot(str(row.get("source_bot") or "")) or "")
        if sc in ("private", "session")
        else ""
    )
    return (sc, sk, author)


def _norm_project_key(raw: str) -> str:
    return raw.strip().lower()


def _tag_applies_to(tags: Sequence[str], project: str) -> bool:
    needle = f"applies-to-{_norm_project_key(project)}"
    return any(t.strip().lower() == needle for t in tags)


def _pg_priority_sql() -> tuple[str, str, list[Any]]:
    lowered = [t.lower() for t in BUBBLE_PRIORITY_TAGS]
    likes = " OR ".join(
        "EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.tags) t WHERE LOWER(t) = %s)"
        for _ in lowered
    )
    order = (
        "CASE "
        + " ".join(
            f"WHEN EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.tags) t WHERE LOWER(t) = %s) THEN {i}"
            for i in range(len(lowered))
        )
        + f" ELSE {len(lowered)} END"
    )
    return likes, order, lowered


def _narrowest_replace_scope(mem_rows: Sequence[dict[str, Any]]) -> WriteScope:
    scopes = [WriteScope.from_row(r) for r in mem_rows]
    priv_authors = {
        canonical_bot(str(r.get("source_bot") or ""))
        for r, sc in zip(mem_rows, scopes, strict=True)
        if sc.scope == "private"
    }
    if len(priv_authors) > 1:
        raise ValueError("Cannot replace private memories from different authors.")
    sessions = {sc.key for sc in scopes if sc.scope == "session"}
    if len(sessions) > 1:
        raise ValueError("Cannot replace memories from different session scopes.")
    projects = {sc.key for sc in scopes if sc.scope == "project"}
    if len(projects) > 1:
        raise ValueError("Cannot replace memories from different project scopes.")
    teams = {sc.key for sc in scopes if sc.scope == "team"}
    if len(teams) > 1:
        raise ValueError("Cannot replace memories from different team scopes.")
    if projects and teams:
        raise ValueError("Cannot replace memories from incompatible project and team scopes.")
    expiries = [str(sc.expires_at) for sc in scopes if sc.expires_at is not None]
    min_exp = min(expiries) if expiries else None
    if priv_authors:
        return WriteScope("private", None, expires_at=min_exp)
    if sessions:
        return WriteScope("session", next(iter(sessions)), expires_at=min_exp)
    if projects:
        return WriteScope("project", next(iter(projects)), expires_at=min_exp)
    if teams:
        return WriteScope("team", next(iter(teams)), expires_at=min_exp)
    return WriteScope("shared", None, expires_at=min_exp)


def _priority_rank(tags: Sequence[str]) -> int:
    lowered = {t.strip().lower() for t in tags}
    for idx, tag in enumerate(BUBBLE_PRIORITY_TAGS):
        if tag in lowered:
            return idx
    return len(BUBBLE_PRIORITY_TAGS)


def _safe_int_vec(vec: Any, expected_dim: int) -> str | None:
    from recallkeeper_mcp.postgres_backend import _format_vector_literal

    return _format_vector_literal(vec, expected_dim=expected_dim)


def _iso_day(value: str | None, fallback: date | None = None) -> date | None:
    if not value:
        return fallback
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return fallback


class PostgresOpsMixin:
    """Mixin implementing the full 26-tool, compliance, and runtime contract for Postgres."""

    @property
    def db_path(self) -> Path | None:
        return None

    def database_present(self: _PgHost) -> bool:
        return not self._closed

    def probe_ready(self: _PgHost) -> bool:
        if self._closed:
            return False
        try:
            with self._acquire_read_conn():
                row = self._fetchone("SELECT 1 AS ok")
                return row is not None
        except Exception:  # noqa: BLE001 - readiness probe reports unhealthy cleanly
            return False

    def metrics_gauges(self: _PgHost) -> tuple[int, int]:
        with self._acquire_read_conn():
            row = self._fetchone(
                "SELECT "
                "COUNT(*) FILTER (WHERE forgotten_at IS NULL) AS active, "
                "COUNT(*) FILTER (WHERE forgotten_at IS NULL AND embedding IS NULL) AS missing "
                "FROM memories"
            )
        if row is None:
            return (0, 0)
        return (int(row.get("active") or 0), int(row.get("missing") or 0))

    def unregistered_author_count(self: _PgHost) -> int:
        with self._acquire_read_conn():
            rows = self._fetchall("SELECT DISTINCT source_bot FROM memories")
        return sum(1 for r in rows if canonical_bot(str(r.get("source_bot") or "")) is None)

    def note_use(self: _PgHost, ids: Sequence[str], *, now: str | None = None) -> None:
        clean = list(dict.fromkeys(str(i) for i in ids if i))
        if not clean or self._closed:
            return
        stamp = now or utc_now_iso()
        marks = ",".join("%s" for _ in clean)
        with self._lock:
            try:
                self._execute(
                    f"UPDATE memories SET use_count = use_count + 1, last_used_at = %s "
                    f"WHERE id IN ({marks})",
                    [stamp, *clean],
                )
                self._commit()
            except Exception:  # noqa: BLE001 - use tracking is best-effort
                self._rollback()
                log.debug("Postgres note_use failed", exc_info=True)

    def start_embedding_maintenance(self, allow_download: bool = True) -> None:
        del allow_download

    def stop_embedding_maintenance(self) -> None:
        return None

    def start_use_flush(self) -> None:
        return None

    def checkpoint(self, mode: str = "TRUNCATE") -> Any:
        del mode
        return None

    # ------------------------------------------------------------------ entities, about, timeline

    def _visible_entity_ids(self: _PgHost, viewer: str | None, client_id: str) -> set[str]:
        vis_sql, vis_params = _vis_sql(viewer, client_id)
        rows = self._fetchall(
            "SELECT DISTINCT me.entity_id FROM memory_entities me "
            "JOIN memories m ON m.id = me.memory_id "
            "WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
            f"{vis_sql}",
            vis_params,
        )
        return {str(r["entity_id"]) for r in rows}

    def list_entities(
        self: _PgHost, viewer: str | None = None, client_id: str = "fleet"
    ) -> list[dict[str, Any]]:
        vis_sql, vis_params = _vis_sql(viewer, client_id, report=True)
        with self._acquire_read_conn():
            allowed = (
                None if client_id == FLEET_CLIENT_ID else self._visible_entity_ids(viewer, client_id)
            )
            rows = self._fetchall("SELECT * FROM entities ORDER BY type, id")
            out: list[dict[str, Any]] = []
            for row in rows:
                eid = str(row["id"])
                if allowed is not None and eid not in allowed:
                    continue
                cnt_row = self._fetchone(
                    "SELECT COUNT(*) AS cnt FROM memory_entities me "
                    "JOIN memories m ON m.id = me.memory_id "
                    "WHERE me.entity_id = %s AND m.forgotten_at IS NULL "
                    "AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
                    f"{vis_sql}",
                    [eid, *vis_params],
                )
                item = _entity_dict(row)
                item["memories"] = int((cnt_row or {}).get("cnt") or 0)
                out.append(item)
        return out

    def add_entity(
        self: _PgHost,
        name: str,
        etype: str = "thing",
        aliases: list[str] | None = None,
        description: str = "",
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Entity name must not be empty")
        if etype not in ENTITY_TYPES:
            raise ValueError(f"Invalid entity type {etype!r}: expected one of {sorted(ENTITY_TYPES)}")
        alias_list = [a.strip() for a in (aliases or []) if a and a.strip()]
        check_no_secrets(clean_name, description, *alias_list)
        eid = slugify(clean_name)
        now = utc_now_iso()
        with self._lock:
            try:
                existing_id = self._resolve_entity_id(clean_name)
                if existing_id is None:
                    existing = self._fetchone("SELECT * FROM entities WHERE id = %s", [eid])
                    if existing is not None:
                        existing_id = str(existing["id"])
                if existing_id is not None:
                    if not self._can_view_entity(existing_id, viewer, client_id):
                        raise ValueError("Entity name is unavailable.")
                    raise ValueError(f"Entity already exists: {existing_id}")
                self._execute(
                    "INSERT INTO entities (id, name, type, aliases, description, created_at, source) "
                    "VALUES (%s, %s, %s, %s::jsonb, %s, %s, 'manual')",
                    [eid, clean_name, etype, json.dumps(alias_list), description.strip(), now],
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {
            "id": eid,
            "name": clean_name,
            "type": etype,
            "aliases": alias_list,
            "description": description.strip(),
            "created_at": now,
            "source": "manual",
            "linked": 0,
            "scoped": client_id != FLEET_CLIENT_ID,
        }

    def update_entity(
        self: _PgHost,
        entity: str,
        *,
        name: str | None = None,
        description: str | None = None,
        add_aliases: list[str] | None = None,
        remove_aliases: list[str] | None = None,
        dry_run: bool = False,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        check_no_secrets(name, description, *(add_aliases or []), *(remove_aliases or []))
        with self._lock:
            eid = self._resolve_entity_id(entity)
            if eid is None or not self._can_view_entity(eid, viewer, client_id):
                raise ValueError(f"Unknown entity {entity!r}")
            row = self._fetchone("SELECT * FROM entities WHERE id = %s", [eid])
            if row is None:
                raise ValueError(f"Unknown entity {entity!r}")
            new_name = (name or "").strip() if name is not None else str(row["name"])
            if not new_name:
                raise ValueError("Entity name must not be empty")
            if name is not None:
                existing_id = self._resolve_entity_id(new_name)
                if existing_id is not None and existing_id != eid:
                    if not self._can_view_entity(existing_id, viewer, client_id):
                        raise ValueError("Entity name is unavailable.")
                    raise ValueError(
                        f"Entity name {new_name!r} already belongs to entity {existing_id!r}."
                    )
            new_desc = description.strip() if description is not None else str(row.get("description") or "")
            aliases = _json_list(row.get("aliases"))
            rem_keys = {norm_text(a) for a in (remove_aliases or []) if a and norm_text(a)}
            updated_aliases = [a for a in aliases if norm_text(a) not in rem_keys]
            existing_keys = {norm_text(a) for a in updated_aliases}
            to_add: list[str] = []
            for raw_alias in add_aliases or []:
                alias = raw_alias.strip()
                if not alias:
                    continue
                akey = norm_text(alias)
                if not akey:
                    raise ValueError(f"Invalid alias {raw_alias!r}: must contain at least one letter or digit.")
                if akey in existing_keys:
                    continue
                other_id = self._resolve_entity_id(alias)
                if other_id is not None and other_id != eid:
                    if not self._can_view_entity(other_id, viewer, client_id):
                        raise ValueError(f"Alias {alias!r} is unavailable.")
                    raise ValueError(f"Alias {alias!r} already belongs to entity {other_id!r}.")
                updated_aliases.append(alias)
                to_add.append(alias)
                existing_keys.add(akey)
            matching_changed = (
                (name is not None and norm_text(new_name) != norm_text(str(row["name"])))
                or bool(to_add)
                or len(updated_aliases) != len(aliases)
            )
            links_added: list[dict[str, str]] = []
            links_removed: list[dict[str, str]] = []
            try:
                if matching_changed:
                    all_ents = self._fetchall("SELECT id, name, aliases FROM entities")
                    matcher_rows = [
                        (
                            str(er["id"]),
                            new_name if str(er["id"]) == eid else str(er["name"]),
                            updated_aliases if str(er["id"]) == eid else _json_list(er.get("aliases")),
                        )
                        for er in all_ents
                    ]
                    matcher = EntityMatcher.from_rows(matcher_rows)
                    mem_rows = self._fetchall(
                        "SELECT * FROM memories "
                        "WHERE forgotten_at IS NULL AND superseded_by IS NULL AND hidden_by IS NULL"
                    )
                    now = utc_now_iso()
                    for mr in mem_rows:
                        mid = str(mr["id"])
                        if not self._can_view(mr, viewer, client_id):
                            continue
                        hay = memory_haystack(
                            _plain_pg_text(mr),
                            mr.get("subject"),
                            _json_list(mr.get("tags")),
                        )
                        wants = eid in matcher.match(hay)
                        cur_links = self._fetchall(
                            "SELECT entity_id, source FROM memory_entities WHERE memory_id = %s",
                            [mid],
                        )
                        cur_entry = next((cl for cl in cur_links if str(cl["entity_id"]) == eid), None)
                        if wants and cur_entry is None:
                            links_added.append({"memory_id": mid, "entity_id": eid})
                            if not dry_run:
                                self._execute(
                                    "INSERT INTO memory_entities (memory_id, entity_id, source, created_at) "
                                    "VALUES (%s, %s, 'auto', %s) ON CONFLICT DO NOTHING",
                                    [mid, eid, now],
                                )
                        elif not wants and cur_entry is not None and str(cur_entry.get("source") or "") == "auto":
                            links_removed.append({"memory_id": mid, "entity_id": eid})
                            if not dry_run:
                                self._execute(
                                    "DELETE FROM memory_entities "
                                    "WHERE memory_id = %s AND entity_id = %s AND source = 'auto'",
                                    [mid, eid],
                                )
                if not dry_run:
                    self._execute(
                        "UPDATE entities SET name = %s, description = %s, aliases = %s::jsonb "
                        "WHERE id = %s",
                        [new_name, new_desc, json.dumps(updated_aliases), eid],
                    )
                    self._commit()
            except Exception:
                self._rollback()
                raise
        ent_out = {
            **_entity_dict(row),
            "name": new_name,
            "description": new_desc,
            "aliases": updated_aliases,
        }
        affected = sorted({x["memory_id"] for x in (*links_added, *links_removed)})
        return {
            "entity": ent_out,
            "dry_run": bool(dry_run),
            "links_added": links_added,
            "links_removed": links_removed,
            "links_added_count": len(links_added),
            "links_removed_count": len(links_removed),
            "affected_memory_ids": affected,
        }

    def about(
        self: _PgHost,
        entity: str,
        viewer: str | None = None,
        limit: int = 20,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        k = max(1, min(int(limit), 100))
        vis_sql, vis_params = _vis_sql(viewer, client_id)
        with self._acquire_read_conn():
            eid = self._resolve_entity_id(entity)
            if eid is None or not self._can_view_entity(eid, viewer, client_id):
                raise ValueError(f"Unknown entity {entity!r}")
            ent = self._fetchone("SELECT * FROM entities WHERE id = %s", [eid])
            if ent is None:
                raise ValueError(f"Unknown entity {entity!r}")
            rows = self._fetchall(
                "SELECT m.* FROM memories m JOIN memory_entities me ON me.memory_id = m.id "
                "WHERE me.entity_id = %s AND m.forgotten_at IS NULL "
                "AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
                f"{vis_sql} ORDER BY m.created_at DESC, m.id DESC",
                [eid, *vis_params],
            )
        items = [self._memory_item(r) for r in rows]
        shown = items[:k]
        by_kind = Counter(str(d["kind"]) for d in items)
        by_bot = Counter(str(d["source_bot"]) for d in items)
        summary_lines = [f"{ent['name']} ({ent['type']}): {len(items)} active memories."]
        for d in shown[:10]:
            summary_lines.append(f"- [{d['kind']}] {d['content']}")
        return {
            "entity": _entity_dict(ent),
            "summary": "\n".join(summary_lines),
            "counts": {"active": len(items), "by_kind": dict(by_kind), "by_bot": dict(by_bot)},
            "memories": shown,
            "sources": [
                {
                    "memory_id": d["id"],
                    "source_bot": d["source_bot"],
                    "source_ref": d.get("source_ref"),
                    "created_at": d["created_at"],
                }
                for d in shown
            ],
            "truncated": len(items) > len(shown),
        }

    def timeline(
        self: _PgHost,
        subject: str | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        viewer: str | None = None,
        limit: int = 100,
        include_superseded: bool = False,
        client_id: str = "fleet",
        *,
        as_of: str | date | None = None,
    ) -> dict[str, Any]:
        k = max(1, min(int(limit), 200))
        start = parse_iso_date(from_date) if from_date else None
        end = parse_iso_date(to_date) if to_date else None
        as_of_day = normalize_as_of(as_of)
        today_iso = _today_iso()
        vis_sql, vis_params = _vis_sql(viewer, client_id)
        where = "m.forgotten_at IS NULL AND m.hidden_by IS NULL"
        temp_sql, temp_params = _pg_temporal_sql(
            as_of_day, today_iso, include_superseded=include_superseded
        )
        where += temp_sql
        params: list[Any] = list(temp_params)
        match = "all"
        with self._acquire_read_conn():
            if subject and subject.strip():
                eid = self._resolve_entity_id(subject)
                if eid is not None and not self._can_view_entity(eid, viewer, client_id):
                    eid = None
                if eid is not None:
                    where += (
                        " AND EXISTS (SELECT 1 FROM memory_entities me "
                        "WHERE me.memory_id = m.id AND me.entity_id = %s)"
                    )
                    params.append(eid)
                    match = "entity"
                else:
                    where += " AND LOWER(COALESCE(m.subject, '')) = LOWER(%s)"
                    params.append(subject.strip())
                    match = "subject"
            if start is not None:
                where += " AND COALESCE(m.event_date, SUBSTRING(m.created_at, 1, 10)) >= %s"
                params.append(start)
            if end is not None:
                where += " AND COALESCE(m.event_date, SUBSTRING(m.created_at, 1, 10)) <= %s"
                params.append(end)
            params.extend(vis_params)
            raw_rows = self._fetchall(
                f"SELECT m.* FROM memories m WHERE {where}{vis_sql} "
                "ORDER BY COALESCE(m.event_date, SUBSTRING(m.created_at, 1, 10)) ASC, m.created_at ASC, m.id ASC",
                params,
            )
            rows: list[dict[str, Any]] = []
            for r in raw_rows:
                vf = r.get("valid_from")
                vu = r.get("valid_until")
                sup = r.get("superseded_by")
                if as_of_day is None:
                    if not include_superseded and is_currently_expired_validity(vu, today_iso):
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
                rows.append(r)
        shown = rows[:k]
        return {
            "subject": subject,
            "match": match,
            "from_date": start,
            "to_date": end,
            "count": len(rows),
            "truncated": len(rows) > len(shown),
            "events": [self._memory_item(r) for r in shown],
        }

    # ------------------------------------------------------------------ bi-temporal entity graph

    def _pg_relation_visible(
        self: _PgHost,
        edge: dict[str, Any],
        *,
        as_of_day: str | None,
        today_iso: str,
        viewer: str | None,
        client_id: str,
    ) -> bool:
        mid = edge.get("memory_id")
        evf = edge.get("valid_from")
        evu = edge.get("valid_until")
        if mid is not None:
            mem = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(mid)])
            if mem is None or not self._can_view(mem, viewer, client_id):
                return False
            if mem.get("forgotten_at") is not None or mem.get("hidden_by") is not None:
                return False
            sup = mem.get("superseded_by")
            if as_of_day is None:
                if sup is not None:
                    return False
                if is_currently_expired_validity(mem.get("valid_until"), today_iso):
                    return False
                return not is_currently_expired_validity(evu, today_iso)
            if str(mem.get("created_at") or "")[:10] > as_of_day:
                return False
            if sup is not None:
                succ = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(sup)])
                if succ is None or str(succ.get("created_at") or "")[:10] <= as_of_day:
                    return False
            return is_valid_at(mem.get("valid_from"), mem.get("valid_until"), as_of_day) and is_valid_at(
                evf, evu, as_of_day
            )
        src = str(edge["source_entity"])
        tgt = str(edge["target_entity"])
        if not (
            self._can_view_entity(src, viewer, client_id)
            and self._can_view_entity(tgt, viewer, client_id)
        ):
            return False
        if as_of_day is None:
            return not is_currently_expired_validity(evu, today_iso)
        if str(edge.get("created_at") or "")[:10] > as_of_day:
            return False
        return is_valid_at(evf, evu, as_of_day)

    def add_entity_relation(
        self: _PgHost,
        source_entity: str,
        relation: str,
        target_entity: str,
        *,
        memory_id: str | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
        weight: float = 1.0,
        created_at: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> str:
        rel = normalize_relation(relation)
        vf, vu = validate_validity(valid_from, valid_until)
        w = float(weight)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"weight must be a positive finite number, got {weight!r}")
        stamp = created_at or utc_now_iso()
        with self._lock:
            try:
                src_id = self._resolve_entity_id(source_entity)
                if src_id is None or not self._can_view_entity(src_id, viewer, client_id):
                    raise ValueError(f"Unknown entity {source_entity!r}")
                tgt_id = self._resolve_entity_id(target_entity)
                if tgt_id is None or not self._can_view_entity(tgt_id, viewer, client_id):
                    raise ValueError(f"Unknown entity {target_entity!r}")
                if src_id == tgt_id:
                    raise ValueError("source_entity and target_entity must differ")
                if memory_id is not None:
                    mem = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(memory_id)])
                    if mem is None or not self._can_view(mem, viewer, client_id):
                        raise ValueError(f"Memory not found: {memory_id}")
                    existing = self._fetchone(
                        "SELECT id FROM entity_relations "
                        "WHERE source_entity = %s AND relation = %s "
                        "AND target_entity = %s AND memory_id = %s LIMIT 1",
                        [src_id, rel, tgt_id, str(memory_id)],
                    )
                else:
                    existing = self._fetchone(
                        "SELECT id FROM entity_relations "
                        "WHERE source_entity = %s AND relation = %s "
                        "AND target_entity = %s AND memory_id IS NULL LIMIT 1",
                        [src_id, rel, tgt_id],
                    )
                if existing is not None:
                    eid = str(existing["id"])
                    if memory_id is None:
                        self._execute(
                            "UPDATE entity_relations SET valid_from = COALESCE(%s, valid_from), "
                            "valid_until = COALESCE(%s, valid_until), weight = %s WHERE id = %s",
                            [vf, vu, w, eid],
                        )
                        self._commit()
                    return eid
                edge_id = str(uuid.uuid4())
                self._execute(
                    "INSERT INTO entity_relations ("
                    "id, source_entity, relation, target_entity, memory_id, "
                    "valid_from, valid_until, weight, created_at"
                    ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT DO NOTHING",
                    [edge_id, src_id, rel, tgt_id, memory_id, vf, vu, w, stamp],
                )
                self._commit()
                return edge_id
            except Exception:
                self._rollback()
                raise

    def entity_neighbors(
        self: _PgHost,
        entity_ref: str,
        *,
        hops: int = 2,
        as_of: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> list[dict[str, Any]]:
        max_hops = max(1, min(int(hops), 3))
        as_of_day = normalize_as_of(as_of)
        today_iso = _today_iso()
        out: list[dict[str, Any]] = []
        with self._acquire_read_conn():
            start = self._resolve_entity_id(entity_ref)
            if start is None or not self._can_view_entity(start, viewer, client_id):
                return []
            visited = {start}
            seen_edges: set[str] = set()
            queue: deque[tuple[str, int]] = deque([(start, 0)])
            while queue:
                cur, depth = queue.popleft()
                if depth >= max_hops:
                    continue
                edges = self._fetchall(
                    "SELECT * FROM entity_relations "
                    "WHERE source_entity = %s OR target_entity = %s "
                    "ORDER BY created_at, id",
                    [cur, cur],
                )
                for edge in edges:
                    edge_id = str(edge["id"])
                    if edge_id in seen_edges:
                        continue
                    if not self._pg_relation_visible(
                        edge,
                        as_of_day=as_of_day,
                        today_iso=today_iso,
                        viewer=viewer,
                        client_id=client_id,
                    ):
                        continue
                    seen_edges.add(edge_id)
                    src = str(edge["source_entity"])
                    tgt = str(edge["target_entity"])
                    nbr, direction = (tgt, "outgoing") if src == cur else (src, "incoming")
                    next_hop = depth + 1
                    out.append(
                        {
                            "entity": nbr,
                            "relation": str(edge["relation"]),
                            "direction": direction,
                            "from": cur,
                            "hop": next_hop,
                            "weight": round(_hop_weight(next_hop) * float(edge.get("weight") or 1.0), 4),
                            "memory_id": edge.get("memory_id"),
                            "valid_from": edge.get("valid_from"),
                            "valid_until": edge.get("valid_until"),
                        }
                    )
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append((nbr, next_hop))
        return out

    def graph_candidate_memory_ids(
        self: _PgHost,
        seed_entities: Sequence[str],
        *,
        hops: int = 2,
        as_of: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
        limit: int = 40,
    ) -> dict[str, float]:
        cap = max(0, int(limit))
        if cap == 0 or not seed_entities:
            return {}
        max_hops = max(1, min(int(hops), 3))
        as_of_day = normalize_as_of(as_of)
        today_iso = _today_iso()
        scores: dict[str, float] = {}
        with self._acquire_read_conn():
            seeds: list[str] = []
            for ref in seed_entities:
                eid = self._resolve_entity_id(str(ref))
                if eid is not None and self._can_view_entity(eid, viewer, client_id) and eid not in seeds:
                    seeds.append(eid)
            if not seeds:
                return {}
            visited_depth = {s: 0 for s in seeds}
            seen_edges: set[str] = set()
            queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
            while queue:
                cur, depth = queue.popleft()
                if depth >= max_hops:
                    continue
                edges = self._fetchall(
                    "SELECT * FROM entity_relations "
                    "WHERE source_entity = %s OR target_entity = %s "
                    "ORDER BY created_at, id",
                    [cur, cur],
                )
                for edge in edges:
                    edge_id = str(edge["id"])
                    if edge_id in seen_edges:
                        continue
                    if not self._pg_relation_visible(
                        edge,
                        as_of_day=as_of_day,
                        today_iso=today_iso,
                        viewer=viewer,
                        client_id=client_id,
                    ):
                        continue
                    seen_edges.add(edge_id)
                    next_hop = depth + 1
                    w = round(_hop_weight(next_hop) * float(edge.get("weight") or 1.0), 4)
                    mid = edge.get("memory_id")
                    if mid is not None:
                        ms = str(mid)
                        if w > scores.get(ms, 0.0):
                            scores[ms] = w
                    src = str(edge["source_entity"])
                    tgt = str(edge["target_entity"])
                    nbr = tgt if src == cur else src
                    if nbr not in visited_depth:
                        visited_depth[nbr] = next_hop
                        queue.append((nbr, next_hop))
                        hw = _hop_weight(next_hop)
                        linked_rows = self._fetchall(
                            "SELECT m.* FROM memories m JOIN memory_entities me ON me.memory_id = m.id "
                            "WHERE me.entity_id = %s",
                            [nbr],
                        )
                        for mr in linked_rows:
                            if not self._can_view(mr, viewer, client_id):
                                continue
                            if mr.get("forgotten_at") is not None or mr.get("hidden_by") is not None:
                                continue
                            sup = mr.get("superseded_by")
                            if as_of_day is None:
                                if sup is not None or is_currently_expired_validity(mr.get("valid_until"), today_iso):
                                    continue
                            else:
                                if str(mr.get("created_at") or "")[:10] > as_of_day:
                                    continue
                                if sup is not None:
                                    succ = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(sup)])
                                    if succ is None or str(succ.get("created_at") or "")[:10] <= as_of_day:
                                        continue
                                if not is_valid_at(mr.get("valid_from"), mr.get("valid_until"), as_of_day):
                                    continue
                            lm = str(mr["id"])
                            if hw > scores.get(lm, 0.0):
                                scores[lm] = hw
        return dict(sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:cap])

    def export_jsonl(self: _PgHost) -> list[str]:
        from recallkeeper_mcp.jsonl_io import EXPORT_VERSION, _dumps_line

        out: list[str] = []
        with self._acquire_read_conn():
            mems = self._fetchall("SELECT * FROM memories ORDER BY created_at, id")
            for r in mems:
                rec = dict(r)
                rec.pop("tsv", None)
                rec.pop("embedding", None)
                if isinstance(rec.get("content"), str) and is_encrypted(rec["content"]):
                    rec["content"] = decrypt_content(rec["content"], memory_id=str(rec["id"]))
                rec["export_version"] = EXPORT_VERSION
                rec["tags"] = _json_list(rec.get("tags"))
                rec["note"] = int(rec.get("note") or 0)
                rec["legal_hold"] = int(rec.get("legal_hold") or 0)
                erows = self._fetchall(
                    "SELECT me.source, me.created_at AS link_created_at, e.* "
                    "FROM memory_entities me JOIN entities e ON e.id = me.entity_id "
                    "WHERE me.memory_id = %s ORDER BY e.id",
                    [str(r["id"])],
                )
                rec["entities"] = [
                    {
                        "id": er["id"],
                        "source": er["source"],
                        "entity_source": er.get("source", "manual"),
                        "name": er["name"],
                        "type": er["type"],
                        "aliases": _json_list(er.get("aliases")),
                        "description": str(er.get("description") or ""),
                        "created_at": str(er.get("created_at") or ""),
                        "link_created_at": str(er.get("link_created_at") or ""),
                    }
                    for er in erows
                ]
                out.append(_dumps_line(rec))
            rels = self._fetchall("SELECT * FROM entity_relations ORDER BY created_at, id")
            for rr in rels:
                out.append(
                    _dumps_line(
                        {
                            "export_version": EXPORT_VERSION,
                            "record_type": "entity_relation",
                            "id": rr["id"],
                            "source_entity": rr["source_entity"],
                            "relation": rr["relation"],
                            "target_entity": rr["target_entity"],
                            "memory_id": rr.get("memory_id"),
                            "valid_from": rr.get("valid_from"),
                            "valid_until": rr.get("valid_until"),
                            "weight": float(rr.get("weight") or 1.0),
                            "created_at": str(rr.get("created_at") or ""),
                        }
                    )
                )
        return out

    def import_jsonl(self: _PgHost, lines: Any) -> dict[str, int]:
        from recallkeeper_mcp.jsonl_io import EXPORT_VERSION

        entity_objs: list[dict[str, Any]] = []
        memory_objs: list[dict[str, Any]] = []
        relation_objs: list[dict[str, Any]] = []
        for raw in lines:
            text = str(raw).strip()
            if not text:
                continue
            obj = json.loads(text)
            if obj.get("export_version") == EXPORT_VERSION and obj.get("record_type") == "entity_relation":
                normalize_relation(str(obj["relation"]))
                validate_validity(obj.get("valid_from"), obj.get("valid_until"))
                w = float(obj.get("weight") if obj.get("weight") is not None else 1.0)
                if not math.isfinite(w) or w <= 0.0:
                    raise ValueError(f"weight must be a positive finite number, got {obj.get('weight')!r}")
                relation_objs.append(obj)
            elif obj.get("record_type") == "entity":
                entity_objs.append(obj)
            else:
                memory_objs.append(obj)

        def _ensure_entity_mapped(ent: dict[str, Any], entity_id_map: dict[str, str]) -> str | None:
            name = str(ent.get("name") or "").strip()
            if not name:
                return None
            with self._acquire_read_conn():
                existing_id = self._resolve_entity_id(name)
            if existing_id is None:
                try:
                    created = self.add_entity(
                        name,
                        str(ent.get("type") or "thing"),
                        aliases=list(ent.get("aliases") or []),
                        description=str(ent.get("description") or ""),
                    )
                    existing_id = str(created["id"])
                except ValueError:
                    with self._acquire_read_conn():
                        existing_id = self._resolve_entity_id(name)
            if existing_id is not None and ent.get("id") is not None:
                entity_id_map[str(ent["id"])] = existing_id
            return existing_id

        imported = 0
        skipped = 0
        relations = 0
        id_map: dict[str, str] = {}
        entity_id_map: dict[str, str] = {}
        for obj in entity_objs:
            for ent in obj.get("entities") or []:
                if isinstance(ent, dict):
                    _ensure_entity_mapped(ent, entity_id_map)
        for obj in memory_objs:
            linked_eids: list[str] = []
            for ent in obj.get("entities") or []:
                if isinstance(ent, dict):
                    mapped_eid = _ensure_entity_mapped(ent, entity_id_map)
                    if mapped_eid is not None and mapped_eid not in linked_eids:
                        linked_eids.append(mapped_eid)
            out = self.remember_detailed(
                str(obj["content"]),
                "note" if obj.get("note") else str(obj.get("kind") or "fact"),
                str(obj.get("source_bot") or "import"),
                tags=list(obj.get("tags") or []),
                subject=obj.get("subject"),
                created_at=obj.get("created_at"),
                entities=linked_eids or None,
                provenance=obj.get("provenance"),
                source_ref=obj.get("source_ref"),
                event_date=obj.get("event_date"),
                sensitivity=obj.get("sensitivity"),
                valid_from=obj.get("valid_from"),
                valid_until=obj.get("valid_until"),
                enforce=False,
            )
            if obj.get("id") is not None and out.get("id") is not None:
                id_map[str(obj["id"])] = str(out["id"])
            if out.get("duplicate"):
                skipped += 1
            else:
                imported += 1
        for obj in relation_objs:
            raw_src = str(obj["source_entity"])
            raw_tgt = str(obj["target_entity"])
            src_id = entity_id_map.get(raw_src, raw_src)
            tgt_id = entity_id_map.get(raw_tgt, raw_tgt)
            raw_mid = obj.get("memory_id")
            mapped_mid: str | None = None
            with self._acquire_read_conn():
                if (
                    self._fetchone("SELECT * FROM entities WHERE id = %s", [src_id]) is None
                    or self._fetchone("SELECT * FROM entities WHERE id = %s", [tgt_id]) is None
                ):
                    continue
                if raw_mid is not None:
                    mapped_mid = id_map.get(str(raw_mid))
                    if mapped_mid is None:
                        existing_mem = self._fetchone(
                            "SELECT * FROM memories WHERE id = %s", [str(raw_mid)]
                        )
                        if existing_mem is None:
                            continue
                        mapped_mid = str(existing_mem["id"])
            self.add_entity_relation(
                src_id,
                str(obj["relation"]),
                tgt_id,
                memory_id=mapped_mid,
                valid_from=obj.get("valid_from"),
                valid_until=obj.get("valid_until"),
                weight=float(obj.get("weight") if obj.get("weight") is not None else 1.0),
                created_at=obj.get("created_at"),
            )
            relations += 1
        return {"imported": imported, "skipped": skipped, "relations": relations}

    # ------------------------------------------------------------------ ask, brief, bubble

    def ask(
        self: _PgHost,
        question: str,
        entity: str | None = None,
        limit: int = 5,
        viewer: str | None = None,
        client_id: str = "fleet",
        *,
        today: date | None = None,
        tz: tzinfo | None = None,
        denied: frozenset[str] = frozenset(),
        as_of: str | date | None = None,
    ) -> dict[str, Any]:
        del today, tz
        if "ask" in denied or "recall" in denied or "decisions" in denied:
            raise ValueError("This token may not use ask (requires recall and decisions).")
        try:
            hits = self.recall(
                question,
                limit=limit,
                entity=entity,
                viewer=viewer,
                client_id=client_id,
                as_of=as_of,
            )
            if not hits:
                return {
                    "status": "ok",
                    "answer": None,
                    "confidence": "don't know",
                    "why": "No matching memories found.",
                    "disputed": False,
                    "dispute": None,
                    "answered": False,
                    "said_by": None,
                    "when": None,
                    "source": None,
                    "current": None,
                    "earlier": [],
                    "earlier_total": 0,
                    "also": [],
                    "related": [],
                    "sources": None,
                    "searched": {"entity": entity, "range": None},
                    "warnings": [],
                }
            best = hits[0]
            earlier_hits = hits[1:]
            if not self.embeddings.enabled:
                confidence = "not sure"
            elif best.get("matched_by") == "both":
                confidence = "sure"
            else:
                confidence = "fairly sure"
            disputed = False
            dispute_note: str | None = None
            if "review_cards" not in denied:
                with self._acquire_read_conn():
                    flags = self._fetchall(
                        "SELECT id, memory_ids, summary FROM pending_review "
                        "WHERE status = 'pending' AND flag_type = 'conflict'"
                    )
                    for fl in flags:
                        fids = set(_json_list(fl.get("memory_ids")))
                        if best["id"] in fids and self._flag_visible(
                            sorted(fids), viewer, client_id
                        ):
                            disputed = True
                            dispute_note = str(fl.get("summary") or "Open conflict pending review.")
                            confidence = CONFIDENCE_LEVELS[
                                max(1, CONFIDENCE_LEVELS.index(confidence) - 1)
                            ]
                            break
            return {
                "status": "ok",
                "answer": best["content"],
                "confidence": confidence,
                "why": None,
                "disputed": disputed,
                "dispute": dispute_note,
                "answered": True,
                "said_by": best.get("source_bot"),
                "when": best.get("created_at"),
                "source": best.get("source_ref"),
                "current": {
                    "id": best["id"],
                    "text": best["content"],
                    "created_at": best["created_at"],
                },
                "earlier": [
                    {"id": h["id"], "text": h["content"], "created_at": h["created_at"]}
                    for h in earlier_hits
                ],
                "earlier_total": len(earlier_hits),
                "related": earlier_hits[:3],
                "also": [],
                "sources": [h["id"] for h in hits],
                "searched": {"entity": entity, "range": None},
                "warnings": [],
            }
        except ValueError:
            raise
        except Exception:  # noqa: BLE001 - frozen unavailable response without leaking DB text
            log.exception("Postgres ask failed")
            out = unavailable_ask()
            out["warnings"] = []
            return out

    def brief(
        self: _PgHost,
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
            return {
                "status": "ok",
                "why": None,
                "text": "",
                "rules": [],
                "recent": [],
                "open": [],
                "open_cards": [],
                "how": list(how_lines()),
                "warnings": [],
            }
        try:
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
            open_cards: list[dict[str, Any]] | None = None
            if "review_cards" not in denied:
                open_cards = self.review_cards(
                    limit=5, viewer=viewer, client_id=client_id, with_last_run=False
                )["cards"]
            lines: list[str] = []
            if rules:
                lines.append(f"Rules ({len(rules)}):")
                lines.extend(f"- {r['content']}" for r in rules[:5])
            if recent:
                lines.append(f"Recent ({len(recent)}):")
                lines.extend(f"- {r['content']}" for r in recent[:5])
            return {
                "status": "ok",
                "why": None,
                "text": "\n".join(lines),
                "topic": topic,
                "rules": rules,
                "recent": recent,
                "open": open_cards,
                "open_cards": open_cards,
                "how": list(how_lines()),
                "warnings": [],
            }
        except ValueError:
            raise
        except Exception:  # noqa: BLE001 - frozen unavailable response without leaking DB text
            log.exception("Postgres brief failed")
            out = unavailable_brief(topic)
            out["open_cards"] = None
            out["warnings"] = []
            return out

    def feedback_counts(
        self: _PgHost, memory_ids: Sequence[str]
    ) -> dict[str, dict[str, int]]:
        """Aggregate right/wrong/unclear feedback counts per memory id."""
        if not memory_ids:
            return {}
        with self._acquire_read_conn():
            return _pg_feedback_counts(self, memory_ids)

    def promote_branch(
        self: _PgHost,
        *,
        project: str,
        branch: str,
        source_bot: str,
        client_id: str = "fleet",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Promote active visible `branch:<branch>` memories in `project` to base scope."""
        base_proj, inline_branch = _split_project_branch_local(project)
        raw_branch = (branch or inline_branch or "").strip()
        if not raw_branch:
            raise ValueError("branch must not be empty.")
        _, clean_branch_opt = _split_project_branch_local(f"{base_proj}@{raw_branch}")
        assert clean_branch_opt is not None
        clean_branch = clean_branch_opt
        bot = require_bot(source_bot)
        allowed_projects = _projects_of(client_id)
        if allowed_projects is not None and base_proj not in allowed_projects:
            allowed = ", ".join(sorted(allowed_projects)) or "none"
            raise ValueError(
                f"Token client {client_id!r} may not use project {base_proj!r}; "
                f"allowed projects: {allowed}."
            )
        branch_tag = f"branch:{clean_branch}"
        now = utc_now_iso()
        active = "m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
        with self._lock:
            try:
                with call_scope(project=base_proj):
                    pvis_sql, pvis_params = _vis_sql(bot, client_id)
                branch_sql, branch_params = _pg_branch_sql(clean_branch)
                proj_rows = self._fetchall(
                    f"SELECT m.* FROM memories m WHERE {active}{pvis_sql}"
                    " AND m.scope = 'project' AND m.scope_key = %s"
                    " AND (m.expires_at IS NULL OR m.expires_at > %s)"
                    f"{branch_sql} ORDER BY m.created_at ASC, m.id ASC",
                    [*pvis_params, base_proj, now, *branch_params],
                )
                to_promote: list[dict[str, Any]] = []
                base_candidates: list[dict[str, Any]] = []
                for row in proj_rows:
                    if not self._can_view(row, bot, client_id):
                        continue
                    rtags = _json_list(row.get("tags"))
                    low_tags = {t.strip().lower() for t in rtags}
                    if branch_tag in low_tags:
                        to_promote.append(row)
                    elif not any(t.startswith("branch:") for t in low_tags):
                        base_candidates.append(row)
                promoted_singletons: set[str] = set()
                for row in to_promote:
                    low_tags = {t.strip().lower() for t in _json_list(row.get("tags"))}
                    promoted_singletons.update(low_tags & _PROMOTE_SINGLETON_TAGS)
                conflicting_base: list[dict[str, Any]] = []
                skipped_legal_hold: list[str] = []
                for row in base_candidates:
                    rtags_low = {t.strip().lower() for t in _json_list(row.get("tags"))}
                    if not (rtags_low & promoted_singletons):
                        continue
                    if row.get("legal_hold"):
                        skipped_legal_hold.append(str(row["id"]))
                    else:
                        conflicting_base.append(row)
                if dry_run:
                    return {
                        "project": base_proj,
                        "branch": clean_branch,
                        "dry_run": True,
                        "promoted": len(to_promote),
                        "superseded_base": len(conflicting_base),
                        "skipped_legal_hold": skipped_legal_hold,
                        "items": [
                            {
                                "old_id": str(r["id"]),
                                "new_id": None,
                                "tags": [
                                    t
                                    for t in _json_list(r.get("tags"))
                                    if t.strip().lower() != branch_tag
                                ],
                            }
                            for r in to_promote
                        ],
                        "receipt_key": None,
                    }
                if not to_promote:
                    return {
                        "project": base_proj,
                        "branch": clean_branch,
                        "dry_run": False,
                        "promoted": 0,
                        "superseded_base": 0,
                        "skipped_legal_hold": skipped_legal_hold,
                        "items": [],
                        "receipt_key": None,
                    }

                promoted_ids: list[str] = []
                promoted_items: list[dict[str, Any]] = []
                superseded_branch_ids: list[str] = []
                singleton_winner: dict[str, str] = {}
                for row in to_promote:
                    old_id = str(row["id"])
                    old_tags = _json_list(row.get("tags"))
                    new_tags = [t for t in old_tags if t.strip().lower() != branch_tag]
                    linked = [
                        str(er["entity_id"])
                        for er in self._fetchall(
                            "SELECT entity_id FROM memory_entities WHERE memory_id = %s",
                            [old_id],
                        )
                    ]
                    row_kind = "note" if row.get("note") else str(row.get("kind") or "fact")
                    row_bot = str(row.get("source_bot") or bot)
                    res = self.remember_detailed(
                        _plain_pg_text(row),
                        row_kind,
                        row_bot,
                        tags=new_tags,
                        subject=row.get("subject"),
                        supersedes_id=old_id,
                        entities=linked or None,
                        provenance=row.get("provenance"),
                        source_ref=row.get("source_ref"),
                        enforce=True,
                        event_date=row.get("event_date"),
                        sensitivity=str(row.get("sensitivity") or "normal"),
                        client_id=client_id,
                        written_by=client_id,
                        write_scope=WriteScope("project", base_proj, expires_at=row.get("expires_at")),
                        valid_from=row.get("valid_from"),
                        valid_until=row.get("valid_until"),
                        _commit=False,
                    )
                    new_id = str(res["id"])
                    promoted_ids.append(new_id)
                    superseded_branch_ids.append(old_id)
                    promoted_items.append({"old_id": old_id, "new_id": new_id, "tags": new_tags})
                    low_new = {t.strip().lower() for t in new_tags}
                    for stag in low_new & _PROMOTE_SINGLETON_TAGS:
                        singleton_winner[stag] = new_id

                superseded_base_ids: list[str] = []
                for brow in conflicting_base:
                    btags = {t.strip().lower() for t in _json_list(brow.get("tags"))}
                    winner_id: str | None = None
                    for stag in sorted(btags & singleton_winner.keys()):
                        winner_id = singleton_winner[stag]
                        break
                    if winner_id is None:
                        continue
                    bid = str(brow["id"])
                    cur = self._execute(
                        "UPDATE memories SET superseded_by = %s "
                        "WHERE id = %s AND superseded_by IS NULL AND forgotten_at IS NULL AND legal_hold = 0",
                        [winner_id, bid],
                    )
                    rc = getattr(cur, "rowcount", None)
                    if isinstance(rc, int) and rc == 0:
                        continue
                    superseded_base_ids.append(bid)

                receipt_key = secrets.token_hex(8)
                all_ids = sorted(set([*promoted_ids, *superseded_branch_ids, *superseded_base_ids]))
                ref = {
                    "project": base_proj,
                    "branch": clean_branch,
                    "promoted": promoted_items,
                    "promoted_ids": promoted_ids,
                    "superseded_base": superseded_base_ids,
                    "superseded_branch_ids": superseded_branch_ids,
                    "superseded_base_ids": superseded_base_ids,
                }
                desc = (
                    f"Promoted {len(promoted_ids)} memory item(s) from branch "
                    f"'{clean_branch}' into project '{base_proj}'."
                )
                self._execute(
                    "INSERT INTO auto_changes "
                    "(key, created_at, kind, description, memory_ids, ref, actor) "
                    "VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)",
                    [
                        receipt_key,
                        now,
                        "branch_promoted",
                        desc,
                        json.dumps(all_ids),
                        json.dumps(ref, sort_keys=True),
                        bot,
                    ],
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {
            "project": base_proj,
            "branch": clean_branch,
            "dry_run": False,
            "promoted": len(promoted_items),
            "superseded_base": len(superseded_base_ids),
            "skipped_legal_hold": skipped_legal_hold,
            "items": promoted_items,
            "receipt_key": receipt_key,
        }

    def bubble(
        self: _PgHost,
        *,
        project: str,
        topic: str,
        budget: int = DEFAULT_BUDGET,
        viewer: str | None,
        client_id: str,
        denied: frozenset[str] = frozenset(),
        since: str | None = None,
    ) -> BubbleV1:
        cap = clamp_budget(budget)
        if "brief" in denied or "bubble" in denied or {"recall", "decisions"} <= denied:
            return empty_bubble("unavailable")
        clean_proj, branch = _split_project_branch_local(project)
        cursor_project = f"{clean_proj}@{branch}" if branch is not None else clean_proj
        clean_topic = (topic or "").strip()
        allowed_projects = _projects_of(client_id)
        if allowed_projects is not None and clean_proj not in allowed_projects:
            allowed = ", ".join(sorted(allowed_projects)) or "none"
            raise ValueError(
                f"Token client {client_id!r} may not use project {clean_proj!r}; "
                f"allowed projects: {allowed}."
            )
        allowed_teams = _teams_of(client_id)
        owning_teams = tuple(
            t
            for t in current_profile().teams_for_project(clean_proj)
            if allowed_teams is None or t in allowed_teams
        )
        can_read_any_project = allowed_projects is None
        other_allowed = None if allowed_projects is None else sorted(allowed_projects - {clean_proj})
        foreign_permitted = can_read_any_project or bool(other_allowed)
        now_sec = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        prior_cursor = parse_since(since)
        core_entries: list[tuple[str, BubbleItem]] = []
        core_is_branch: list[bool] = []
        core_subjects: dict[str, str | None] = {}
        detail_candidates: list[tuple[str, BubbleItem, str | None]] = []
        detail_is_branch: list[bool] = []
        seen_core: set[str] = set()
        seen_core_content: set[str] = set()
        seen_details: set[str] = set()
        seen_detail_content: set[str] = set()
        unresolved_ids: set[str] = set()
        has_review_card = False
        incomplete = False
        active = "m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
        governed = "m.provenance = 'owner_words' AND m.kind IN ('rule', 'decision') AND COALESCE(m.note, 0) = 0"
        core_order = (
            " ORDER BY CASE WHEN m.kind = 'rule' THEN 0 ELSE 1 END,"
            " m.created_at ASC, m.id ASC LIMIT %s"
        )
        team_clause = ""
        team_params: list[Any] = []
        if owning_teams:
            t_marks = ",".join("%s" for _ in owning_teams)
            team_clause = f" OR (m.scope = 'team' AND m.scope_key IN ({t_marks}) AND {governed})"
            team_params = list(owning_teams)
        eligible_sql = (
            " AND m.sensitivity = 'normal'"
            f" AND ((m.scope = 'shared' AND {governed}){team_clause}"
            " OR (m.scope = 'project' AND m.scope_key = %s))"
            " AND (m.expires_at IS NULL OR m.expires_at > %s)"
        )
        branch_sql, branch_params = _pg_branch_sql(branch)

        with self._acquire_read_conn():
            with call_scope(project=clean_proj):
                pvis_sql, pvis_params = _vis_sql(viewer, client_id)
            base_where = f"{active}{pvis_sql}{eligible_sql}"
            base_params: list[Any] = [*pvis_params, *team_params, clean_proj, now_sec]
            proj_branch_where = f"{base_where} AND m.scope = 'project'{branch_sql}"
            proj_branch_params: list[Any] = [*base_params, *branch_params]

            incoming_where = ""
            incoming_params: list[Any] = []
            if foreign_permitted:
                sens_sql_raw, sens_params_raw = scope_for(viewer, client_id).sql_fragment("m")
                sens_sql = sens_sql_raw.replace("?", "%s")
                if can_read_any_project:
                    foreign_scope_sql = " AND m.scope = 'project' AND m.scope_key <> %s"
                    foreign_scope_params: list[Any] = [clean_proj]
                else:
                    marks = ",".join("%s" for _ in (other_allowed or ()))
                    foreign_scope_sql = f" AND m.scope = 'project' AND m.scope_key IN ({marks})"
                    foreign_scope_params = list(other_allowed or ())
                incoming_where = (
                    f"{active}{sens_sql} AND m.sensitivity = 'normal'"
                    " AND (m.expires_at IS NULL OR m.expires_at > %s)"
                    f"{foreign_scope_sql}"
                    " AND EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.tags) t"
                    " WHERE LOWER(t) = %s)"
                )
                incoming_params = [
                    *sens_params_raw,
                    now_sec,
                    *foreign_scope_params,
                    f"applies-to-{clean_proj}",
                ]

            if "decisions" not in denied:
                project_rows = [
                    r
                    for r in self._fetchall(
                        f"SELECT m.* FROM memories m WHERE {proj_branch_where} AND {governed}{core_order}",
                        [*proj_branch_params, _BUBBLE_CORE_LIMIT + 1],
                    )
                    if _row_matches_branch(_json_list(r.get("tags")), branch)
                ]
                team_rows: list[dict[str, Any]] = []
                if owning_teams:
                    team_rows = self._fetchall(
                        f"SELECT m.* FROM memories m WHERE {base_where} AND {governed}"
                        f" AND m.scope = 'team'{core_order}",
                        [*base_params, _BUBBLE_CORE_LIMIT + 1],
                    )
                in_core_rows: list[dict[str, Any]] = []
                if foreign_permitted:
                    in_core_rows = [
                        r
                        for r in self._fetchall(
                            f"SELECT m.* FROM memories m WHERE {incoming_where} AND {governed}{core_order}",
                            [*incoming_params, _BUBBLE_CORE_LIMIT + 1],
                        )
                        if _row_matches_branch(_json_list(r.get("tags")), None)
                    ]
                relevance = (
                    " AND (LOWER(TRIM(COALESCE(m.subject, ''))) = %s"
                    " OR LOWER(TRIM(COALESCE(m.subject, ''))) = %s"
                    " OR EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.tags) t"
                    " WHERE LOWER(t) IN (%s, 'global')))"
                )
                relevance_params = [clean_proj, " ".join(clean_topic.lower().split()), clean_proj]
                shared_rows = self._fetchall(
                    f"SELECT m.* FROM memories m WHERE {base_where} AND {governed}"
                    f" AND m.scope = 'shared'{relevance}{core_order}",
                    [*base_params, *relevance_params, _BUBBLE_CORE_LIMIT + 1],
                )
                incomplete = (
                    len(project_rows) > _BUBBLE_CORE_LIMIT
                    or len(team_rows) > _BUBBLE_CORE_LIMIT
                    or len(in_core_rows) > _BUBBLE_CORE_LIMIT
                    or len(shared_rows) > _BUBBLE_CORE_LIMIT
                )
                for row in (
                    *project_rows[:_BUBBLE_CORE_LIMIT],
                    *team_rows[:_BUBBLE_CORE_LIMIT],
                    *in_core_rows[:_BUBBLE_CORE_LIMIT],
                    *shared_rows[:_BUBBLE_CORE_LIMIT],
                ):
                    mid = str(row["id"])
                    prow = _plain_pg_row(row)
                    norm_c = normalize_content(str(prow.get("content") or ""))
                    if mid in seen_core or norm_c in seen_core_content:
                        continue
                    seen_core.add(mid)
                    seen_core_content.add(norm_c)
                    rtags = _json_list(row.get("tags"))
                    core_entries.append((mid, item_from_row(prow)))
                    core_is_branch.append(branch is not None and _row_has_branch_tag(rtags, branch))
                    core_subjects[mid] = row.get("subject")

            if "recall" not in denied:
                prio_filter, prio_order, prio_tags = _pg_priority_sql()
                proj_where = proj_branch_where
                if "decisions" in denied:
                    proj_where += f" AND NOT ({governed})"
                proj_rows = [
                    r
                    for r in self._fetchall(
                        f"SELECT m.* FROM memories m WHERE {proj_where} AND ({prio_filter})"
                        f" ORDER BY {prio_order}, m.created_at DESC, m.id ASC LIMIT %s",
                        [*proj_branch_params, *prio_tags, *prio_tags, _BUBBLE_DETAIL_LIMIT + 1],
                    )
                    if _row_matches_branch(_json_list(r.get("tags")), branch)
                ]
                incomplete = incomplete or len(proj_rows) > _BUBBLE_DETAIL_LIMIT
                in_detail_rows: list[dict[str, Any]] = []
                if foreign_permitted:
                    in_detail_where = incoming_where + (
                        f" AND NOT ({governed})" if "decisions" in denied else ""
                    )
                    in_detail_rows = [
                        r
                        for r in self._fetchall(
                            f"SELECT m.* FROM memories m WHERE {in_detail_where}"
                            f" ORDER BY {prio_order}, m.created_at DESC, m.id ASC LIMIT %s",
                            [*incoming_params, *prio_tags, _BUBBLE_DETAIL_LIMIT + 1],
                        )
                        if _row_matches_branch(_json_list(r.get("tags")), None)
                    ]
                    incomplete = incomplete or len(in_detail_rows) > _BUBBLE_DETAIL_LIMIT

                promoted_pb_details: list[tuple[str, BubbleItem, str | None, bool]] = []
                promoted_pb_core: list[tuple[str, BubbleItem, bool]] = []
                demoted_pb_ids: set[str] = set()
                if clean_topic:
                    topic_low = clean_topic.lower()
                    topic_tokens = _playbook_tokens(clean_topic)
                    pb_sql = (
                        " AND EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.tags) t "
                        "WHERE LOWER(t) = 'playbook')"
                    )
                    pb_proj_rows = [
                        r
                        for r in self._fetchall(
                            f"SELECT m.* FROM memories m WHERE {proj_where}{pb_sql}"
                            " ORDER BY m.created_at DESC, m.id ASC LIMIT %s",
                            [*proj_branch_params, _BUBBLE_DETAIL_LIMIT],
                        )
                        if _row_matches_branch(_json_list(r.get("tags")), branch)
                        and "playbook" in {t.strip().lower() for t in _json_list(r.get("tags"))}
                    ]
                    pb_shared_rows = [
                        r
                        for r in self._fetchall(
                            f"SELECT m.* FROM memories m WHERE {active}{pvis_sql}"
                            " AND m.sensitivity = 'normal' AND m.scope = 'shared'"
                            " AND (m.expires_at IS NULL OR m.expires_at > %s)"
                            f"{pb_sql}"
                            " AND EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.tags) t "
                            "WHERE LOWER(t) = %s)"
                            " ORDER BY m.created_at DESC, m.id ASC LIMIT %s",
                            [*pvis_params, now_sec, f"applies-to-{clean_proj}", _BUBBLE_DETAIL_LIMIT],
                        )
                        if str(r.get("scope") or "shared") == "shared"
                        and _row_matches_branch(_json_list(r.get("tags")), None)
                        and "playbook" in {t.strip().lower() for t in _json_list(r.get("tags"))}
                        and f"applies-to-{clean_proj}" in {t.strip().lower() for t in _json_list(r.get("tags"))}
                    ]
                    pb_candidates: dict[str, tuple[dict[str, Any], list[str], tuple[int, int]]] = {}
                    for prow in (*pb_proj_rows, *pb_shared_rows):
                        pid = str(prow["id"])
                        ptags = _json_list(prow.get("tags"))
                        mkey = _playbook_match_key(prow, ptags, topic_low, topic_tokens)
                        if mkey is not None and pid not in pb_candidates:
                            pb_candidates[pid] = (prow, ptags, mkey)
                    if pb_candidates:
                        fb_map = _pg_feedback_counts(self, list(pb_candidates.keys()))
                        scored_pbs: list[tuple[tuple[int, int, float, str], dict[str, Any], list[str]]] = []
                        for pid, (prow, ptags, mkey) in pb_candidates.items():
                            stats = fb_map.get(pid, {"right": 0, "wrong": 0, "unclear": 0})
                            if stats["wrong"] > stats["right"] + 1:
                                demoted_pb_ids.add(pid)
                                continue
                            win_rate = (stats["right"] + 1.0) / (stats["right"] + stats["wrong"] + 2.0)
                            scored_pbs.append(
                                ((mkey[0], mkey[1], win_rate, str(prow.get("created_at") or "")), prow, ptags)
                            )
                        scored_pbs.sort(key=lambda item: item[0], reverse=True)
                        for _score, prow, ptags in scored_pbs:
                            pid = str(prow["id"])
                            is_br = branch is not None and _row_has_branch_tag(ptags, branch)
                            is_gov = (
                                str(prow.get("provenance") or "") == "owner_words"
                                and str(prow.get("kind") or "") in ("rule", "decision")
                                and not prow.get("note")
                            )
                            if is_gov and "decisions" not in denied:
                                promoted_pb_core.append((pid, item_from_row(_plain_pg_row(prow)), is_br))
                                core_subjects[pid] = prow.get("subject")
                            else:
                                promoted_pb_details.append((pid, item_from_row(_plain_pg_row(prow)), prow.get("subject"), is_br))

                for pid, pitem, is_br in promoted_pb_core:
                    norm_c = normalize_content(pitem["text"])
                    if pid in seen_core or norm_c in seen_core_content:
                        continue
                    seen_core.add(pid)
                    seen_core_content.add(norm_c)
                    core_entries.append((pid, pitem))
                    core_is_branch.append(is_br)

                for pid, pitem, psubj, is_br in promoted_pb_details:
                    norm_c = normalize_content(pitem["text"])
                    if pid in seen_core or pid in seen_details or norm_c in seen_core_content or norm_c in seen_detail_content:
                        continue
                    seen_details.add(pid)
                    seen_detail_content.add(norm_c)
                    detail_candidates.append((pid, pitem, psubj))
                    detail_is_branch.append(is_br)
                for row in (*proj_rows[:_BUBBLE_DETAIL_LIMIT], *in_detail_rows[:_BUBBLE_DETAIL_LIMIT]):
                    mid = str(row["id"])
                    if mid in demoted_pb_ids:
                        continue
                    prow = _plain_pg_row(row)
                    norm_c = normalize_content(str(prow.get("content") or ""))
                    if mid in seen_core or mid in seen_details or norm_c in seen_core_content or norm_c in seen_detail_content:
                        continue
                    rtags = _json_list(row.get("tags"))
                    seen_details.add(mid)
                    seen_detail_content.add(norm_c)
                    detail_candidates.append(
                        (mid, item_from_row(prow), row.get("subject"))
                    )
                    detail_is_branch.append(branch is not None and _row_has_branch_tag(rtags, branch))
                if clean_topic:
                    with call_scope(project=clean_proj):
                        topic_hits = self.recall(
                            clean_topic,
                            limit=_BUBBLE_DETAIL_LIMIT,
                            viewer=viewer,
                            client_id=client_id,
                        )
                    kept_topic = 0
                    for hit in topic_hits:
                        if kept_topic >= 12:
                            break
                        if str(hit.get("sensitivity") or "normal") != "normal":
                            continue
                        if str(hit.get("scope") or "shared") != "project":
                            continue
                        if str(hit.get("project") or "") != clean_proj:
                            continue
                        exp = hit.get("expires_at")
                        if exp is not None and str(exp) <= now_sec:
                            continue
                        htags = list(hit.get("tags") or [])
                        if not _row_matches_branch(htags, branch):
                            continue
                        if (
                            "decisions" in denied
                            and str(hit.get("provenance") or "") == "owner_words"
                            and str(hit.get("kind") or "") in ("rule", "decision")
                        ):
                            continue
                        hid = str(hit["id"])
                        if hid in demoted_pb_ids:
                            continue
                        kept_topic += 1
                        norm_h = normalize_content(str(hit.get("content") or ""))
                        if (
                            hid in seen_core
                            or hid in seen_details
                            or norm_h in seen_core_content
                            or norm_h in seen_detail_content
                        ):
                            continue
                        seen_details.add(hid)
                        seen_detail_content.add(norm_h)
                        detail_candidates.append(
                            (hid, item_from_row(hit), hit.get("subject"))
                        )
                        detail_is_branch.append(branch is not None and _row_has_branch_tag(htags, branch))

            if branch is not None:
                core_singletons: set[str] = set()
                for (_mid, item), is_br in zip(core_entries, core_is_branch, strict=True):
                    if is_br:
                        core_singletons.update({t.strip().lower() for t in item["tags"]} & _SINGLETON_BRANCH_TAGS)
                if core_singletons:
                    core_entries = [
                        entry
                        for entry, is_br in zip(core_entries, core_is_branch, strict=True)
                        if is_br or not ({t.strip().lower() for t in entry[1]["tags"]} & core_singletons)
                    ]
                detail_singletons: set[str] = set()
                for (_mid, item, _subj), is_br in zip(detail_candidates, detail_is_branch, strict=True):
                    if is_br:
                        detail_singletons.update({t.strip().lower() for t in item["tags"]} & _SINGLETON_BRANCH_TAGS)
                if detail_singletons:
                    detail_candidates = [
                        entry
                        for entry, is_br in zip(detail_candidates, detail_is_branch, strict=True)
                        if is_br or not ({t.strip().lower() for t in entry[1]["tags"]} & detail_singletons)
                    ]

            seen_core = {mid for mid, _item in core_entries}
            seen_details = {mid for mid, _item, _subj in detail_candidates}
            all_ids = seen_core | seen_details
            if all_ids and "review_cards" not in denied:
                flag_rows = self._fetchall(
                    "SELECT memory_ids FROM pending_review "
                    "WHERE status = 'pending' AND flag_type = 'conflict'"
                )
                for fl in flag_rows:
                    fids = set(_json_list(fl.get("memory_ids")))
                    if (
                        len(fids) >= 2
                        and fids <= all_ids
                        and self._flag_visible(sorted(fids), viewer, client_id)
                    ):
                        unresolved_ids.update(fids)
                        has_review_card = True

        core_blocker_pool = [(mid, item, core_subjects.get(mid)) for mid, item in core_entries]
        detail_candidates = _apply_blocked_by_readiness(
            detail_candidates, unresolved_ids, extra_candidates=core_blocker_pool
        )
        pruned = prune_stale_next_steps(detail_candidates, unresolved_ids)
        details: list[tuple[str, BubbleItem]] = [(mid, item) for mid, item, _subj in pruned]
        limited = "decisions" in denied or "recall" in denied
        packed = pack_bubble(
            core_entries,
            details,
            cap,
            incomplete=incomplete,
            has_candidates=bool(core_entries or details),
            unresolved_ids=unresolved_ids,
            project=cursor_project,
            topic=clean_topic,
            denied=denied,
            limited_by_denial=limited,
            client_id=client_id,
            has_review_card=has_review_card,
        )
        if prior_cursor is not None and prior_cursor == packed["cursor"]:
            return unchanged_bubble(packed)
        return packed

    # ------------------------------------------------------------------ audit, review, cards

    def _flag_visible(
        self: _PgHost, memory_ids: Sequence[str], viewer: str | None, client_id: str
    ) -> bool:
        if client_id == FLEET_CLIENT_ID:
            return True
        if not memory_ids:
            return False
        for mid in memory_ids:
            row = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(mid)])
            if row is None or not self._can_view(row, viewer, client_id):
                return False
        return True

    def run_audit(
        self: _PgHost,
        trigger: str = "manual",
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        started = utc_now_iso()
        new_count = 0
        obsolete_count = 0
        by_type: Counter[str] = Counter()
        with self._lock:
            try:
                rows = self._fetchall(
                    "SELECT * FROM memories WHERE forgotten_at IS NULL "
                    "AND superseded_by IS NULL AND hidden_by IS NULL"
                )
                detected: list[tuple[str, str, str, list[str], str]] = []
                by_hash: dict[tuple[str, tuple[str, str, str]], list[dict[str, Any]]] = {}
                for r in rows:
                    ch = str(r.get("content_hash") or "")
                    if ch:
                        by_hash.setdefault((ch, _audit_partition(r)), []).append(r)
                for (_ch, _part), grp in by_hash.items():
                    if len(grp) < 2:
                        continue
                    mids = sorted(str(x["id"]) for x in grp)
                    fp = _fingerprint("duplicate", mids)
                    detected.append(
                        (fp, "duplicate", "warning", mids, f"Duplicate content across {len(mids)} active memories.")
                    )
                by_subj: dict[tuple[str, tuple[str, str, str]], list[dict[str, Any]]] = {}
                for r in rows:
                    subj = str(r.get("subject") or "").strip().lower()
                    if subj and _is_governed_row(r):
                        by_subj.setdefault((subj, _audit_partition(r)), []).append(r)
                for (subj, _part), grp in by_subj.items():
                    if len(grp) < 2:
                        continue
                    contents = {str(x.get("content") or "").strip().lower() for x in grp}
                    if len(contents) < 2:
                        continue
                    mids = sorted(str(x["id"]) for x in grp)
                    fp = _fingerprint("conflict", mids)
                    detected.append(
                        (fp, "conflict", "warning", mids, f"Multiple governed memories share subject {subj!r}.")
                    )

                run_row = self._fetchone(
                    "INSERT INTO audit_runs (started_at, trigger) VALUES (%s, %s) RETURNING id",
                    [started, trigger],
                )
                run_id = int((run_row or {}).get("id") or 0)
                active_fps: set[str] = set()
                for fp, ftype, sev, mids, summary in detected:
                    active_fps.add(fp)
                    existing = self._fetchone(
                        "SELECT id, status FROM pending_review WHERE fingerprint = %s", [fp]
                    )
                    if existing is None:
                        self._execute(
                            "INSERT INTO pending_review ("
                            "fingerprint, flag_type, severity, entity_id, memory_ids, summary, detail, "
                            "status, created_at, last_seen_at, first_run_id, last_run_id"
                            ") VALUES (%s, %s, %s, NULL, %s::jsonb, %s, '{}'::jsonb, 'pending', %s, %s, %s, %s)",
                            [fp, ftype, sev, json.dumps(mids), summary, started, started, run_id, run_id],
                        )
                        if self._flag_visible(mids, viewer, client_id):
                            new_count += 1
                    else:
                        self._execute(
                            "UPDATE pending_review SET last_seen_at = %s, last_run_id = %s "
                            "WHERE fingerprint = %s",
                            [started, run_id, fp],
                        )
                    if self._flag_visible(mids, viewer, client_id):
                        by_type[ftype] += 1

                pending_rows = self._fetchall(
                    "SELECT id, fingerprint, memory_ids FROM pending_review WHERE status = 'pending'"
                )
                for pr in pending_rows:
                    if str(pr["fingerprint"]) not in active_fps:
                        self._execute(
                            "UPDATE pending_review SET status = 'obsolete', resolved_at = %s, "
                            "resolved_by = 'system', resolution_note = 'no longer detected' "
                            "WHERE id = %s",
                            [started, int(pr["id"])],
                        )
                        if self._flag_visible(_json_list(pr.get("memory_ids")), viewer, client_id):
                            obsolete_count += 1

                found_total = sum(by_type.values())
                self._execute(
                    "UPDATE audit_runs SET finished_at = %s, flags_found = %s, "
                    "flags_new = %s, flags_obsolete = %s WHERE id = %s",
                    [utc_now_iso(), found_total, new_count, obsolete_count, run_id],
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {
            "run_id": run_id,
            "found": sum(by_type.values()),
            "new": new_count,
            "obsolete": obsolete_count,
            "routine_updates": 0,
            "routine_diagnostics": {},
            "by_type": dict(by_type),
            "pending_total": sum(by_type.values()),
        }

    def review_queue(
        self: _PgHost,
        status: str = "pending",
        flag_type: str | None = None,
        include_info: bool = False,
        limit: int = 50,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        k = max(1, min(int(limit), 200))
        items: list[dict[str, Any]] = []
        counts: Counter[str] = Counter()
        hidden = 0
        with self._acquire_read_conn():
            rows = self._fetchall("SELECT * FROM pending_review ORDER BY id DESC")
            last_run = self._fetchone("SELECT * FROM audit_runs ORDER BY id DESC LIMIT 1")
            for row in rows:
                mids = _json_list(row.get("memory_ids"))
                if not self._flag_visible(mids, viewer, client_id):
                    if client_id == FLEET_CLIENT_ID:
                        hidden += 1
                    continue
                rstatus = str(row.get("status") or "pending")
                counts[rstatus] += 1
                if status != "all" and rstatus != status:
                    continue
                if flag_type and str(row.get("flag_type") or "") != flag_type:
                    continue
                if not include_info and str(row.get("severity") or "") == "info":
                    continue
                if len(items) < k:
                    items.append(
                        {
                            "id": int(row["id"]),
                            "fingerprint": str(row["fingerprint"]),
                            "flag_type": str(row["flag_type"]),
                            "severity": str(row["severity"]),
                            "memory_ids": mids,
                            "summary": str(row["summary"]),
                            "detail": _json_dict(row.get("detail")),
                            "status": rstatus,
                            "created_at": str(row["created_at"]),
                            "last_seen_at": str(row["last_seen_at"]),
                        }
                    )
        return {
            "items": items,
            "counts": dict(counts),
            "hidden_restricted": hidden if client_id == FLEET_CLIENT_ID else 0,
            "last_run": dict(last_run) if (last_run and client_id == FLEET_CLIENT_ID) else None,
        }

    def resolve_review(
        self: _PgHost,
        review_id: int,
        resolution: str,
        note: str,
        resolved_by: str,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        by = require_bot(resolved_by, "resolved_by")
        if resolution not in ("dismissed", "resolved", "reopen"):
            raise ValueError("resolution must be dismissed, resolved, or reopen")
        check_no_secrets(note)
        status = "pending" if resolution == "reopen" else resolution
        now = utc_now_iso()
        with self._lock:
            try:
                row = self._fetchone("SELECT * FROM pending_review WHERE id = %s", [int(review_id)])
                if row is None or not self._flag_visible(
                    _json_list(row.get("memory_ids")), by, client_id
                ):
                    raise ValueError(f"Review flag not found: {review_id}")
                self._execute(
                    "UPDATE pending_review SET status = %s, resolved_at = %s, "
                    "resolved_by = %s, resolution_note = %s WHERE id = %s",
                    [status, None if status == "pending" else now, by, note.strip(), int(review_id)],
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {"id": int(review_id), "status": status}

    def review_cards(
        self: _PgHost,
        limit: int = 5,
        include_info: bool = False,
        viewer: str | None = None,
        client_id: str = "fleet",
        with_last_run: bool = True,
    ) -> dict[str, Any]:
        from recallkeeper_mcp.cards import _display_bot, _source_words, _when, for_bot, snippet

        k = max(1, min(int(limit), _MAX_CARDS))
        cards: list[dict[str, Any]] = []
        with self._acquire_read_conn():
            rows = self._fetchall(
                "SELECT * FROM pending_review WHERE status = 'pending' ORDER BY id ASC"
            )
            last_run = (
                self._fetchone("SELECT * FROM audit_runs ORDER BY id DESC LIMIT 1")
                if with_last_run
                else None
            )
            for row in rows:
                if not include_info and str(row.get("severity") or "") == "info":
                    continue
                mids = _json_list(row.get("memory_ids"))
                if not self._flag_visible(mids, viewer, client_id):
                    continue
                mem_rows = [
                    mr
                    for mid in mids
                    if (mr := self._fetchone("SELECT * FROM memories WHERE id = %s", [mid])) is not None
                ]
                mem_rows.sort(key=lambda r: (str(r.get("created_at") or ""), str(r.get("id") or "")))
                topic = next(
                    (str(r["subject"]).strip() for r in reversed(mem_rows) if str(r.get("subject") or "").strip()),
                    "this topic",
                )
                ftype = str(row["flag_type"])
                if ftype == "conflict":
                    headline = f"{len(mem_rows)} memories about {topic} disagree."
                    question = "Which one should Recallkeeper keep?"
                else:
                    headline = str(row.get("summary") or f"Review needed about {topic}.")
                    question = "How should Recallkeeper handle this?"
                answers = [
                    {
                        "number": i,
                        "said_by": _display_bot(str(r.get("source_bot") or "")),
                        "when": _when(str(r.get("created_at") or "")),
                        "source": _source_words(str(r.get("provenance") or "bot_inferred")),
                        "text": snippet(_plain_pg_text(r), 200),
                    }
                    for i, r in enumerate(mem_rows, start=1)
                ]
                card_id = f"pg-{row['id']}"
                choices = [
                    {"key": "keep_both", "label": "Keep both"},
                    {"key": "dismiss", "label": "Dismiss"},
                ]
                if len(mids) >= 2:
                    choices = [
                        {"key": "pick_1", "label": "Keep first"},
                        {"key": "pick_2", "label": "Keep second"},
                        {"key": "replace", "label": "Replace with new text"},
                        *choices,
                    ]
                cards.append(
                    {
                        "card_id": card_id,
                        "flag_id": int(row["id"]),
                        "flag_type": ftype,
                        "type": ftype,
                        "severity": str(row["severity"]),
                        "summary": str(row["summary"]),
                        "memory_ids": mids,
                        "topic": topic,
                        "headline": headline,
                        "question": question,
                        "answers": answers,
                        "likely": None,
                        "choices": choices,
                        "needs_text": [c["key"] for c in choices if c["key"] == "replace"],
                        "for_bot": for_bot(),
                    }
                )
        return {
            "cards": cards[:k],
            "pending_cards": len(cards),
            "last_run": dict(last_run) if (last_run and client_id == FLEET_CLIENT_ID) else None,
        }

    def answer_card(
        self: _PgHost,
        card_id: str,
        choice: str,
        answered_by: str,
        new_text: str | None = None,
        note: str = "",
        provenance: str | None = "owner_words",
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        by = require_bot(answered_by, "answered_by")
        check_no_secrets(note)
        if new_text:
            check_no_secrets(new_text)
        m = re.fullmatch(r"pg-(\d+)", str(card_id).strip())
        if not m:
            raise ValueError(f"Unknown card: {card_id}")
        flag_id = int(m.group(1))
        replaced = 0
        with self._lock:
            try:
                flag = self._fetchone(
                    "SELECT * FROM pending_review WHERE id = %s AND status = 'pending'",
                    [flag_id],
                )
                if flag is None:
                    raise ValueError(f"Unknown card: {card_id}")
                mids = _json_list(flag.get("memory_ids"))
                if not self._flag_visible(mids, by, client_id):
                    raise ValueError(f"Unknown card: {card_id}")
                mem_rows = [
                    r
                    for mid in mids
                    if (r := self._fetchone("SELECT * FROM memories WHERE id = %s", [mid])) is not None
                ]
                retire_rows: list[dict[str, Any]] = []
                if choice == "pick_1" and len(mem_rows) >= 2:
                    retire_rows = mem_rows[1:]
                    winner_id: str | None = str(mem_rows[0]["id"])
                elif choice == "pick_2" and len(mem_rows) >= 2:
                    retire_rows = [mem_rows[0], *mem_rows[2:]]
                    winner_id = str(mem_rows[1]["id"])
                elif choice == "replace":
                    if not (new_text or "").strip():
                        raise ValueError("new_text is required when choice is 'replace'")
                    retire_rows = mem_rows
                    winner_id = None
                elif choice in ("keep_both", "dismiss"):
                    winner_id = None
                else:
                    raise ValueError(f"Invalid choice: {choice}")

                for rr in retire_rows:
                    if rr.get("legal_hold"):
                        raise ValueError(
                            f"Memory {rr['id']} is under legal hold and cannot be superseded"
                        )
                    if _is_governed_row(rr) and not may_replace_owner_rules(client_id):
                        raise ValueError("Only an owner-level token may retire governed memories.")

                now = utc_now_iso()
                extra: dict[str, Any] = {}
                if choice == "replace" and mem_rows:
                    base = mem_rows[0]
                    clean_new = (new_text or "").strip()
                    effective_prov = strip_owner_words_if_needed(
                        get_policy(client_id), provenance, by, None
                    )
                    if (
                        any(_is_governed_row(rr) for rr in mem_rows)
                        and (effective_prov or default_provenance(by)) != "owner_words"
                    ):
                        raise ValueError("Only an owner-level token may retire governed memories.")
                    tags_union = list(
                        dict.fromkeys(t for r in mem_rows for t in _json_list(r.get("tags")))
                    )
                    subject = next((r.get("subject") for r in mem_rows if r.get("subject")), None)
                    auto_sens = classify(clean_new, subject, tags_union)
                    max_sens = max(
                        [*(str(r.get("sensitivity") or "normal") for r in mem_rows), auto_sens],
                        key=rank,
                    )
                    replace_scope = _narrowest_replace_scope(mem_rows)
                    inherited_eids: list[str] = []
                    seen_eids: set[str] = set()
                    for rr in mem_rows:
                        erows = self._fetchall(
                            "SELECT entity_id FROM memory_entities WHERE memory_id = %s ORDER BY entity_id",
                            [str(rr["id"])],
                        )
                        for er in erows:
                            eid = str(er["entity_id"])
                            if eid not in seen_eids:
                                seen_eids.add(eid)
                                inherited_eids.append(eid)
                    created = self.remember_detailed(
                        clean_new,
                        "note" if base.get("note") else str(base["kind"]),
                        by,
                        subject=subject,
                        tags=tags_union,
                        provenance=effective_prov,
                        sensitivity=max_sens,
                        client_id=client_id,
                        write_scope=replace_scope,
                        _inherited_entity_ids=inherited_eids,
                        _commit=False,
                    )
                    winner_id = str(created["id"])
                    extra = {
                        "stored_kind": created["kind"],
                        "stored_provenance": created["provenance"],
                        "warnings": list(created.get("warnings") or []),
                    }
                    if created.get("duplicate"):
                        if inherited_eids:
                            for eid in inherited_eids:
                                self._execute(
                                    "INSERT INTO memory_entities (memory_id, entity_id, source, created_at) "
                                    "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                                    [winner_id, eid, "inherited", now],
                                )
                        if rank(max_sens) > rank(str(created.get("sensitivity") or "normal")):
                            self._execute(
                                "UPDATE memories SET sensitivity = %s, sensitivity_source = %s WHERE id = %s",
                                [max_sens, "inherited", winner_id],
                            )
                for rr in retire_rows:
                    rr_id = str(rr["id"])
                    if winner_id is not None and rr_id != winner_id:
                        cur = self._execute(
                            "UPDATE memories SET superseded_by = %s "
                            "WHERE id = %s AND id != %s "
                            "AND (superseded_by IS NULL OR superseded_by = %s) "
                            "AND forgotten_at IS NULL AND legal_hold = 0",
                            [winner_id, rr_id, winner_id, winner_id],
                        )
                        rc = getattr(cur, "rowcount", None)
                        if isinstance(rc, int) and rc >= 0 and rc != 1:
                            raise ValueError(
                                f"Memory {rr_id} changed concurrently and could not be superseded."
                            )
                        replaced += 1
                self._execute(
                    "UPDATE pending_review SET status = 'resolved', resolved_at = %s, "
                    "resolved_by = %s, resolution_note = %s WHERE id = %s",
                    [now, by, note.strip() or choice, flag_id],
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {
            "card_id": card_id,
            "choice": choice,
            "flags_closed": 1,
            "memories_replaced": replaced,
            "summary": f"Applied {choice}.",
            **extra,
        }

    # ------------------------------------------------------------------ sensitivity, feedback, receipts, undo

    def set_sensitivity(
        self: _PgHost,
        memory_id: str,
        sensitivity: str,
        as_bot: str | None,
        reason: str = "",
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        del reason
        viewer = resolve_viewer(as_bot)
        if viewer.bot not in current_profile().privileged_viewers():
            raise ValueError(
                f"set_sensitivity is limited to {privileged_listing()}. "
                "Pass as_bot with one of those ids."
            )
        new_sens = parse_sensitivity(sensitivity)
        with self._lock:
            try:
                row = self._fetchone(
                    "SELECT * FROM memories WHERE id = %s AND forgotten_at IS NULL",
                    [memory_id],
                )
                if row is None or not self._can_view(row, viewer.bot, client_id):
                    raise ValueError(f"Memory not found: {memory_id}")
                prev = str(row.get("sensitivity") or "normal")
                if client_id != FLEET_CLIENT_ID:
                    allowed = {"normal", *get_policy(client_id).sensitivity_read}
                    if prev not in allowed or new_sens not in allowed:
                        raise ValueError(
                            f"Token client {client_id!r} may only change sensitivity between classes "
                            f"it can read ({', '.join(sorted(allowed))})."
                        )
                raw_content = str(row.get("content") or "")
                cur_enc = is_encrypted(raw_content)
                want_enc = should_encrypt_sensitivity(new_sens)
                new_content = raw_content
                if want_enc and not cur_enc:
                    new_content = encrypt_content(raw_content, memory_id=memory_id)
                elif not want_enc and cur_enc:
                    new_content = decrypt_content(raw_content, memory_id=memory_id)
                if new_content != raw_content:
                    self._execute(
                        "UPDATE memories SET sensitivity = %s, sensitivity_source = %s, content = %s WHERE id = %s",
                        [new_sens, f"manual:{viewer.bot}", new_content, memory_id],
                    )
                else:
                    self._execute(
                        "UPDATE memories SET sensitivity = %s, sensitivity_source = %s WHERE id = %s",
                        [new_sens, f"manual:{viewer.bot}", memory_id],
                    )
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {"id": memory_id, "sensitivity": new_sens, "previous": prev, "by": viewer.bot}

    def rotate_encryption_key(
        self: _PgHost,
        *,
        old_keyring: Keyring | None = None,
        new_keyring: Keyring,
    ) -> dict[str, int]:
        """Re-encrypt all encrypted rows and newly eligible rows to `new_keyring.active_kid`."""
        dec_ring = old_keyring if old_keyring is not None else load_keyring()
        rotated = 0
        encrypted_new = 0
        skipped_unencrypted = 0
        total_checked = 0
        with self._lock:
            try:
                rows = self._fetchall("SELECT id, content, sensitivity FROM memories")
                for row in rows:
                    total_checked += 1
                    mid = str(row["id"])
                    raw = str(row.get("content") or "")
                    sens = str(row.get("sensitivity") or "normal")
                    if is_encrypted(raw):
                        parts = raw.split(":", 3)
                        kid = parts[2] if len(parts) == 4 else ""
                        if kid == new_keyring.active_kid:
                            continue
                        use_ring: Keyring | None
                        if dec_ring is not None and kid in dec_ring.keys:
                            use_ring = dec_ring
                        elif kid in new_keyring.keys:
                            use_ring = new_keyring
                        else:
                            use_ring = dec_ring if dec_ring is not None else new_keyring
                        plaintext = decrypt_content(raw, memory_id=mid, keyring=use_ring)
                        new_ct = encrypt_content(plaintext, memory_id=mid, keyring=new_keyring)
                        self._execute(
                            "UPDATE memories SET content = %s WHERE id = %s",
                            [new_ct, mid],
                        )
                        rotated += 1
                    elif should_encrypt_sensitivity(sens, keyring=new_keyring):
                        new_ct = encrypt_content(raw, memory_id=mid, keyring=new_keyring)
                        self._execute(
                            "UPDATE memories SET content = %s WHERE id = %s",
                            [new_ct, mid],
                        )
                        encrypted_new += 1
                    else:
                        skipped_unencrypted += 1
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {
            "rotated": rotated,
            "encrypted_new": encrypted_new,
            "skipped_unencrypted": skipped_unencrypted,
            "total_checked": total_checked,
        }

    def feedback(
        self: _PgHost,
        rating: str,
        about: str,
        confidence: str | None = None,
        memory_id: str | None = None,
        note: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
        *,
        now: str | None = None,
    ) -> dict[str, Any]:
        rat = (rating or "").strip().lower()
        abt = (about or "").strip().lower()
        if rat not in ("right", "wrong", "unclear"):
            raise ValueError("rating must be right, wrong or unclear")
        if abt not in ("ask", "recall", "brief", "other"):
            raise ValueError("about must be ask, recall, brief or other")
        conf: str | None = None
        if confidence is not None and confidence.strip():
            conf = confidence.strip().lower()
            if conf not in (*CONFIDENCE_LEVELS, UNAVAILABLE):
                raise ValueError(
                    "confidence must be one of: " + ", ".join((*CONFIDENCE_LEVELS, UNAVAILABLE))
                )
        text = (note or "").strip() or None
        if text is not None:
            if len(text) > _FEEDBACK_NOTE_CHARS:
                raise ValueError(f"note must be at most {_FEEDBACK_NOTE_CHARS} characters")
            check_no_secrets(text)
        with self._lock:
            try:
                kept_id: str | None = None
                if memory_id:
                    row = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(memory_id)])
                    if row is not None and self._can_view(row, viewer, client_id):
                        kept_id = str(row["id"])
                self._execute(
                    "INSERT INTO feedback (created_at, rating, about, confidence, memory_id, note, written_by) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    [now or utc_now_iso(), rat, abt, conf, kept_id, text, client_id],
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {"ok": True}

    def receipts(
        self: _PgHost,
        limit: int = 20,
        kind: str | None = None,
        viewer: str | None = None,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        cap = max(1, min(int(limit), _RECEIPTS_MAX))
        items: list[dict[str, Any]] = []
        total = 0
        with self._acquire_read_conn():
            if kind is not None and kind.strip():
                rows = self._fetchall(
                    "SELECT * FROM auto_changes WHERE kind = %s ORDER BY id DESC", [kind.strip()]
                )
            else:
                rows = self._fetchall("SELECT * FROM auto_changes ORDER BY id DESC")
            for row in rows:
                mids = _json_list(row.get("memory_ids"))
                if not self._flag_visible(mids, viewer, client_id):
                    continue
                total += 1
                if len(items) >= cap:
                    continue
                ref = _json_dict(row.get("ref"))
                ref["receipt_id"] = str(row["key"])
                items.append(
                    {
                        "kind": str(row["kind"]),
                        "when": str(row["created_at"]),
                        "description": str(row["description"]),
                        "undone": row.get("undone_at") is not None,
                        "ref": ref,
                    }
                )
        return {"receipts": items, "total": total}

    def undo(
        self: _PgHost,
        receipt_id: str,
        client_id: str = "fleet",
        *,
        viewer: str | None = None,
        now: str | None = None,
    ) -> dict[str, Any]:
        if not owner_level(client_id):
            raise ValueError("Only an owner-level token may undo automatic changes.")
        stamp = now or utc_now_iso()
        with self._lock:
            try:
                row = self._fetchone("SELECT * FROM auto_changes WHERE key = %s", [receipt_id])
                if row is None or not self._flag_visible(
                    _json_list(row.get("memory_ids")), viewer, client_id
                ):
                    raise ValueError(f"Receipt not found: {receipt_id}")
                if row.get("undone_at") is not None:
                    raise ValueError("This change was already undone.")
                ref = _json_dict(row.get("ref"))
                kind = str(row["kind"])
                summary = f"Undid {kind}."
                if kind in ("goal_superseded", "owner_update"):
                    old_id = ref.get("old_id")
                    new_id = ref.get("new_id")
                    if not old_id or not new_id:
                        raise ValueError("This change can no longer be undone.")
                    old_row = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(old_id)])
                    new_row = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(new_id)])
                    if (
                        old_row is None
                        or old_row.get("forgotten_at") is not None
                        or str(old_row.get("superseded_by") or "") != str(new_id)
                    ):
                        raise ValueError(
                            "The previous project goal changed again since, so this replacement cannot be undone."
                        )
                    if (
                        new_row is None
                        or new_row.get("forgotten_at") is not None
                        or new_row.get("superseded_by") is not None
                    ):
                        raise ValueError(
                            "The newer project goal changed again since, so this replacement cannot be undone."
                        )
                    cur = self._execute(
                        "UPDATE memories SET superseded_by = NULL WHERE id = %s AND superseded_by = %s",
                        [str(old_id), str(new_id)],
                    )
                    rc = getattr(cur, "rowcount", None)
                    if isinstance(rc, int) and rc >= 0 and rc != 1:
                        raise ValueError(
                            "The previous project goal changed again since, so this replacement cannot be undone."
                        )
                    summary = "Restored the superseded memory."
                elif kind == "summary_built":
                    sid = ref.get("summary_id")
                    if not sid:
                        raise ValueError(
                            "This summary was already undone or retired, so there is nothing left to undo."
                        )
                    srow = self._fetchone("SELECT * FROM memories WHERE id = %s", [str(sid)])
                    if srow is not None and srow.get("legal_hold"):
                        raise ValueError("This summary is under legal hold and cannot be retired.")
                    if (
                        srow is None
                        or srow.get("forgotten_at") is not None
                        or srow.get("superseded_by") is not None
                    ):
                        raise ValueError(
                            "This summary was already undone or retired, so there is nothing left to undo."
                        )
                    self._execute(
                        "UPDATE memories SET hidden_by = NULL WHERE hidden_by = %s", [str(sid)]
                    )
                    cur = self._execute(
                        "UPDATE memories SET forgotten_at = %s, forget_reason = %s, "
                        "forget_source_bot = 'system', forget_source_bot_raw = 'system', "
                        "forget_written_by = %s WHERE id = %s AND forgotten_at IS NULL AND legal_hold = 0",
                        [stamp, "Summary undone by the owner; the original notes are back.", client_id, str(sid)],
                    )
                    rc = getattr(cur, "rowcount", None)
                    if isinstance(rc, int) and rc >= 0 and rc != 1:
                        raise ValueError(
                            "This summary was already undone or retired, so there is nothing left to undo."
                        )
                    summary = "The summary is gone and the original notes are back."
                elif kind == "branch_promoted":
                    promoted_ids = [str(x) for x in ref.get("promoted_ids") or []]
                    sup_branch = [str(x) for x in ref.get("superseded_branch_ids") or []]
                    sup_base = [str(x) for x in ref.get("superseded_base_ids") or []]
                    promoted_set = set(promoted_ids)
                    for oid in [*sup_branch, *sup_base]:
                        orow = self._fetchone("SELECT * FROM memories WHERE id = %s", [oid])
                        if (
                            orow is not None
                            and orow.get("forgotten_at") is None
                            and str(orow.get("superseded_by") or "") in promoted_set
                        ):
                            self._execute(
                                "UPDATE memories SET superseded_by = NULL WHERE id = %s",
                                [oid],
                            )
                    for pid in promoted_ids:
                        self._execute(
                            "UPDATE memories SET forgotten_at = %s, forget_reason = %s, "
                            "forget_source_bot = 'system', forget_source_bot_raw = 'system', "
                            "forget_written_by = %s WHERE id = %s AND forgotten_at IS NULL "
                            "AND superseded_by IS NULL AND legal_hold = 0",
                            [stamp, "Branch promotion undone by the owner.", client_id, pid],
                        )
                    summary = "Undid the branch promotion and restored the previous memories."
                self._execute(
                    "UPDATE auto_changes SET undone_at = %s, undone_by = %s WHERE key = %s",
                    [stamp, client_id, receipt_id],
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {"undone": True, "summary": summary}

    # ------------------------------------------------------------------ ingest, markdown, embeddings

    def ingest(
        self: _PgHost,
        items: list[dict[str, Any]],
        default_bot: str | None = None,
        dry_run: bool = False,
        client_id: str = "fleet",
    ) -> dict[str, Any]:
        if len(items) > _MAX_INGEST_BATCH:
            raise ValueError(f"Batch too large: {len(items)} items (max {_MAX_INGEST_BATCH})")
        counts = {
            "imported": 0,
            "duplicate": 0,
            "near_duplicate": 0,
            "already_ingested": 0,
            "error": 0,
            "rejected": 0,
        }
        str_fields = (
            "content",
            "source_ref",
            "source_bot",
            "kind",
            "subject",
            "provenance",
            "created_at",
            "event_date",
            "sensitivity",
        )
        policy = get_policy(client_id)
        results: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            sref = str(item.get("source_ref") or "").strip() if isinstance(item, dict) else ""
            res: dict[str, Any] = {"index": idx, "source_ref": sref}
            try:
                if not isinstance(item, dict):
                    raise ValueError(f"item must be an object, got {type(item).__name__}")
                for field in str_fields:
                    val = item.get(field)
                    if val is not None and not isinstance(val, str):
                        raise ValueError(f"{field} must be a string, got {type(val).__name__}")
                for field in ("tags", "entities"):
                    val = item.get(field)
                    if val is not None and (
                        not isinstance(val, list) or not all(isinstance(v, str) for v in val)
                    ):
                        raise ValueError(f"{field} must be a list of strings")
                content = str(item.get("content") or "").strip()
                if not content:
                    raise ValueError("content must not be empty")
                if not sref:
                    raise ValueError("source_ref is required (file path, journal line, chat id)")
                try:
                    check_no_secrets(sref, cards=False)
                except SecretFound:
                    res["source_ref"] = "<redacted>"
                    raise
                bot = require_bot(item.get("source_bot") or default_bot)
                kind = str(item.get("kind") or "fact")
                if kind != "note":
                    parse_kind(kind)
                effective_prov = strip_owner_words_if_needed(
                    policy, item.get("provenance"), bot, sref
                )
                owner_words = effective_prov == "owner_words"
                raw_sens = item.get("sensitivity")
                if raw_sens:
                    parse_sensitivity(raw_sens)
                raw_ev = item.get("event_date")
                if raw_ev:
                    parse_iso_date(raw_ev)
                raw_created = item.get("created_at")
                if raw_created:
                    parse_created_at(raw_created)
                    normalize_created_at(raw_created)
                parsed_tags = parse_tags(item.get("tags"))
                subject = item.get("subject")
                check_no_secrets(content, subject, " ".join(parsed_tags))

                ch = content_hash(content)
                global_rh = ingest_ref_hash(sref, content)
                scoped_rh = hashlib.sha256(
                    f"{client_id}\x00{bot}\x00{sref}\x00{ch}".encode("utf-8")
                ).hexdigest()
                final = (
                    ("imported",)
                    if owner_words
                    else ("imported", "duplicate", "previously_retired")
                )

                with self._acquire_read_conn():
                    prior_rows = self._fetchall(
                        "SELECT ref_hash, outcome, memory_id FROM ingest_log "
                        "WHERE ref_hash IN (%s, %s)",
                        [scoped_rh, global_rh],
                    )
                    by_rh = {str(r["ref_hash"]): r for r in prior_rows}
                    matched_prior: dict[str, Any] | None = None
                    for candidate_rh in (scoped_rh, global_rh):
                        cand = by_rh.get(candidate_rh)
                        if cand is None or str(cand.get("outcome") or "") not in final:
                            continue
                        mid = cand.get("memory_id")
                        if mid is None:
                            if candidate_rh == scoped_rh or client_id == FLEET_CLIENT_ID:
                                matched_prior = cand
                                break
                            continue
                        prior_mem = self._fetchone(
                            "SELECT * FROM memories WHERE id = %s", [str(mid)]
                        )
                        if prior_mem is None:
                            if client_id == FLEET_CLIENT_ID:
                                matched_prior = cand
                                break
                            continue
                        if self._can_view(prior_mem, bot, client_id):
                            matched_prior = cand
                            break

                    if matched_prior is not None:
                        res.update(
                            outcome="already_ingested",
                            id=matched_prior.get("memory_id"),
                            previous=str(matched_prior.get("outcome") or ""),
                        )
                        counts["already_ingested"] += 1
                        results.append(res)
                        continue

                    if dry_run:
                        resolved_ents: list[str] = []
                        for ref_ent in item.get("entities") or ():
                            eid = self._resolve_entity_id(str(ref_ent))
                            if eid is None or not self._can_view_entity(eid, bot, client_id):
                                if client_id == FLEET_CLIENT_ID:
                                    vis_ids = [
                                        str(r["id"])
                                        for r in self._fetchall(
                                            "SELECT id FROM entities ORDER BY id"
                                        )
                                    ]
                                else:
                                    vis_ids = sorted(self._visible_entity_ids(bot, client_id))
                                valid = ", ".join(vis_ids)
                                raise ValueError(
                                    f"Unknown entity {ref_ent!r}. Valid entities: {valid}. "
                                    "Use add_entity to create one."
                                )
                            if eid not in resolved_ents:
                                resolved_ents.append(eid)
                        self._refuse_rejected_pg(
                            content,
                            ch,
                            subject,
                            owner_words and owner_level(client_id),
                            bot=bot,
                            client_id=client_id,
                            entities=resolved_ents,
                            tags=parsed_tags,
                        )
                        preview_kind = decide_kind(kind, effective_prov, sref, bot, True).effective_kind
                        res.update(outcome="would_import", kind=preview_kind)
                        counts["imported"] += 1
                        results.append(res)
                        continue

                with self._lock:
                    try:
                        out = self.remember_detailed(
                            content,
                            kind,
                            bot,
                            tags=parsed_tags,
                            subject=subject,
                            created_at=raw_created,
                            entities=item.get("entities"),
                            provenance=effective_prov,
                            source_ref=sref,
                            event_date=raw_ev,
                            sensitivity=raw_sens,
                            client_id=client_id,
                            _commit=False,
                        )
                        outcome = "duplicate" if out["duplicate"] else "imported"
                        stamp = utc_now_iso()
                        self._execute(
                            "INSERT INTO ingest_log (ref_hash, source_ref, source_bot, memory_id, outcome, detail, created_at) "
                            "VALUES (%s, %s, %s, %s, %s, '', %s) "
                            "ON CONFLICT (ref_hash) DO UPDATE SET "
                            "source_ref = EXCLUDED.source_ref, source_bot = EXCLUDED.source_bot, "
                            "memory_id = EXCLUDED.memory_id, outcome = EXCLUDED.outcome, "
                            "detail = EXCLUDED.detail, created_at = EXCLUDED.created_at",
                            [scoped_rh, sref, bot, out["id"], outcome, stamp],
                        )
                        self._execute(
                            "INSERT INTO ingest_log (ref_hash, source_ref, source_bot, memory_id, outcome, detail, created_at) "
                            "VALUES (%s, %s, %s, %s, %s, '', %s) ON CONFLICT (ref_hash) DO NOTHING",
                            [global_rh, sref, bot, out["id"], outcome, stamp],
                        )
                        self._commit()
                    except Exception:
                        self._rollback()
                        raise
                counts[outcome] += 1
                res.update(outcome=outcome, id=out["id"])
                if outcome == "imported":
                    res["kind"] = out["kind"]
                results.append(res)
            except RejectedValueError as exc:
                counts["rejected"] += 1
                res.update(outcome="rejected", reason=str(exc))
                results.append(res)
            except Exception as exc:  # noqa: BLE001 - per-item errors match ingest_items
                counts["error"] += 1
                res.update(outcome="error", error=str(exc))
                results.append(res)
        return {**counts, "dry_run": dry_run, "results": results}

    def import_markdown_bullets(self: _PgHost, text: str, defaults: dict[str, Any]) -> list[str]:
        ids: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith(("-", "*")):
                continue
            content = stripped.lstrip("-*").strip()
            if not content:
                continue
            out = self.remember_detailed(
                content=content,
                kind=str(defaults.get("kind", "fact")),
                source_bot=str(defaults.get("source_bot", "import")),
                tags=defaults.get("tags"),
                subject=defaults.get("subject"),
                created_at=defaults.get("created_at"),
                provenance="imported",
                enforce=False,
            )
            ids.append(str(out["id"]))
        return ids

    def backfill_embeddings(self: _PgHost, limit: int | None = None) -> dict[str, int]:
        if not self.embeddings.enabled:
            return {"embedded": 0, "remaining": self.metrics_gauges()[1]}
        batch_cap = max(1, int(limit)) if limit is not None else 500
        with self._lock:
            rows = self._fetchall(
                "SELECT id, content FROM memories WHERE forgotten_at IS NULL AND embedding IS NULL "
                "ORDER BY created_at ASC, id ASC LIMIT %s",
                [batch_cap],
            )
        if not rows:
            return {"embedded": 0, "remaining": 0}
        texts = [_plain_pg_text(r) for r in rows]
        vecs = self.embeddings.embed(texts)
        embedded = 0
        with self._lock:
            try:
                for row, vec in zip(rows, vecs):
                    lit = _safe_int_vec(vec, self.vector_dim)
                    if lit is None:
                        continue
                    self._execute(
                        "UPDATE memories SET embedding = %s::vector WHERE id = %s AND embedding IS NULL",
                        [lit, str(row["id"])],
                    )
                    embedded += 1
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {"embedded": embedded, "remaining": self.metrics_gauges()[1]}

    # ------------------------------------------------------------------ governance & compliance

    def list_audit_events(
        self: _PgHost,
        *,
        limit: int = 100,
        action: str | None = None,
        client_id: str | None = None,
        principal: str | None = None,
    ) -> list[dict[str, Any]]:
        capped = max(1, min(int(limit), _MAX_AUDIT_LIMIT))
        clauses: list[str] = []
        params: list[Any] = []
        if action and action.strip():
            clauses.append("action = %s")
            params.append(action.strip())
        if client_id and client_id.strip():
            clauses.append("client_id = %s")
            params.append(client_id.strip())
        if principal and principal.strip():
            clauses.append("principal = %s")
            params.append(principal.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._acquire_read_conn():
            rows = self._fetchall(
                f"SELECT * FROM access_audit_log {where} ORDER BY seq DESC LIMIT %s",
                [*params, capped],
            )
        return [
            {
                "seq": int(r["seq"]),
                "ts": str(r["ts"]),
                "action": str(r["action"]),
                "tool": str(r["tool"]),
                "client_id": str(r["client_id"]),
                "principal": r.get("principal"),
                "actor_bot": r.get("actor_bot"),
                "scope": r.get("scope"),
                "scope_key": r.get("scope_key"),
                "sensitivity": r.get("sensitivity"),
                "target_ids": _json_list(r.get("target_ids")),
                "detail": str(r.get("detail") or ""),
                "prev_hash": str(r["prev_hash"]),
                "entry_hash": str(r["entry_hash"]),
            }
            for r in rows
        ]

    def set_legal_hold(
        self: _PgHost,
        memory_id: str,
        hold: bool = True,
        reason: str = "",
        *,
        client_id: str = "fleet",
        actor_bot: str = "system",
    ) -> dict[str, Any]:
        clean_reason = reason.strip()
        if clean_reason:
            check_no_secrets(clean_reason)
        if client_id != FLEET_CLIENT_ID:
            policy = get_policy(client_id)
            if not policy.write or not (policy.role == "admin" or owner_level(client_id)):
                raise PermissionError(
                    "Placing or clearing legal holds requires fleet, owner-level, or admin write authority."
                )
        with self._lock:
            try:
                row = self._fetchone("SELECT * FROM memories WHERE id = %s", [memory_id])
                if row is None:
                    raise ValueError(f"Memory not found: {memory_id}")
                if not (client_id == FLEET_CLIENT_ID and actor_bot == "system"):
                    viewer = None if actor_bot == "system" else actor_bot
                    if not self._can_view(row, viewer, client_id):
                        raise ValueError(f"Memory not found: {memory_id}")
                self._execute(
                    "UPDATE memories SET legal_hold = %s, legal_hold_reason = %s WHERE id = %s",
                    [1 if hold else 0, clean_reason if hold else None, memory_id],
                )
                self._commit()
            except Exception:
                self._rollback()
                raise
        self.record_audit_event(
            action="legal_hold_set" if hold else "legal_hold_cleared",
            tool="legal_hold",
            client_id=client_id,
            actor_bot=actor_bot,
            scope=row.get("scope"),
            scope_key=row.get("scope_key"),
            sensitivity=row.get("sensitivity"),
            target_ids=[memory_id],
            detail=clean_reason,
            emit_sink=True,
        )
        return {"id": memory_id, "legal_hold": bool(hold), "reason": clean_reason}

    def count_expired_due(self: _PgHost, now: str | None = None) -> int:
        stamp = now or utc_now_iso()
        with self._acquire_read_conn():
            row = self._fetchone(
                "SELECT COUNT(*) AS cnt FROM memories "
                "WHERE forgotten_at IS NULL AND legal_hold = 0 "
                "AND expires_at IS NOT NULL AND expires_at <= %s",
                [stamp],
            )
        return int((row or {}).get("cnt") or 0)

    def expire_due(self: _PgHost, now: str | None = None) -> int:
        stamp = now or utc_now_iso()
        with self._lock:
            try:
                cur = self._execute(
                    "UPDATE memories SET forgotten_at = %s, forget_reason = 'expired', "
                    "forget_source_bot = 'system' "
                    "WHERE forgotten_at IS NULL AND legal_hold = 0 "
                    "AND expires_at IS NOT NULL AND expires_at <= %s",
                    [stamp, stamp],
                )
                self._commit()
                rc = getattr(cur, "rowcount", 0)
                return int(rc) if isinstance(rc, int) and rc > 0 else 0
            except Exception:
                self._rollback()
                raise

    def apply_retention_policy(
        self: _PgHost,
        note_days: int | None = None,
        event_days: int | None = None,
        *,
        note_max_days: int | None = None,
        event_max_days: int | None = None,
        dry_run: bool = False,
        today: date | None = None,
    ) -> dict[str, Any]:
        n_days = note_days if note_days is not None else note_max_days
        e_days = event_days if event_days is not None else event_max_days
        if n_days is None and e_days is None:
            if dry_run:
                return {"dry_run": True, "notes_would_retire": 0, "events_would_retire": 0, "total": 0}
            return {"dry_run": False, "notes_retired": 0, "events_retired": 0, "total": 0}
        for label, val in (("note_days", n_days), ("event_days", e_days)):
            if val is not None and val < 1:
                raise ValueError(f"{label} must be >= 1")
        ref = today or datetime.now(timezone.utc).date()
        note_cutoff = (ref - timedelta(days=n_days)).isoformat() if n_days is not None else None
        event_cutoff = (ref - timedelta(days=e_days)).isoformat() if e_days is not None else None
        note_ids: list[str] = []
        event_ids: list[str] = []
        stamp = utc_now_iso()
        with self._lock:
            try:
                rows = self._fetchall(
                    "SELECT * FROM memories WHERE forgotten_at IS NULL AND superseded_by IS NULL "
                    "AND hidden_by IS NULL AND legal_hold = 0"
                )
                for row in rows:
                    if _is_summary_row(row) or _is_governed_row(row):
                        continue
                    is_note = bool(row.get("note")) or str(row.get("kind") or "") == "note"
                    created_day = str(row.get("created_at") or "")[:10]
                    if note_cutoff is not None and is_note and created_day and created_day <= note_cutoff:
                        note_ids.append(str(row["id"]))
                    elif event_cutoff is not None and not is_note and str(row.get("kind") or "") == "event":
                        ev_day = str(row.get("event_date") or created_day)[:10]
                        if ev_day and ev_day <= event_cutoff:
                            event_ids.append(str(row["id"]))
                if not dry_run:
                    for ids, reason in (
                        (note_ids, f"retention policy: note older than {n_days} days"),
                        (event_ids, f"retention policy: event older than {e_days} days"),
                    ):
                        if not ids:
                            continue
                        marks = ",".join("%s" for _ in ids)
                        self._execute(
                            "UPDATE memories SET forgotten_at = %s, forget_reason = %s, "
                            "forget_source_bot = 'system', forget_source_bot_raw = 'system', "
                            "forget_written_by = 'system' "
                            f"WHERE id IN ({marks}) AND forgotten_at IS NULL AND legal_hold = 0",
                            [stamp, reason, *ids],
                        )
                    self._commit()
            except Exception:
                self._rollback()
                raise
        retired = sorted(set(note_ids) | set(event_ids))
        if not dry_run and retired:
            self.record_audit_event(
                action="retention_applied",
                tool="upkeep",
                client_id="system",
                actor_bot="system",
                target_ids=retired,
                detail=f"notes={len(note_ids)} events={len(event_ids)}",
                emit_sink=True,
            )
        if dry_run:
            return {
                "dry_run": True,
                "notes_would_retire": len(note_ids),
                "events_would_retire": len(event_ids),
                "total": len(retired),
            }
        return {
            "dry_run": False,
            "notes_retired": len(note_ids),
            "events_retired": len(event_ids),
            "total": len(retired),
        }

    def hard_purge_detailed(self: _PgHost, memory_id: str) -> dict[str, Any]:
        revived: list[str] = []
        purged = False
        with self._lock:
            try:
                row = self._fetchone(
                    "SELECT id, superseded_by, legal_hold FROM memories WHERE id = %s",
                    [memory_id],
                )
                if row is not None and row.get("legal_hold"):
                    raise ValueError(
                        f"Memory {memory_id} is under legal hold and cannot be deleted"
                    )
                successor = row.get("superseded_by") if row is not None else None
                if successor == memory_id:
                    successor = None
                preds = self._fetchall(
                    "SELECT id FROM memories WHERE superseded_by = %s AND id != %s",
                    [memory_id, memory_id],
                )
                pred_ids = [str(r["id"]) for r in preds]
                if pred_ids:
                    self._execute(
                        "UPDATE memories SET superseded_by = %s WHERE superseded_by = %s AND id != %s",
                        [successor, memory_id, memory_id],
                    )
                    if successor is None:
                        revived = pred_ids
                self._execute(
                    "UPDATE ingest_log SET memory_id = NULL WHERE memory_id = %s", [memory_id]
                )
                _scrub_pg_aux_tables(self, delete_ids={memory_id}, scrub_rejected=False)
                if row is not None:
                    self._execute("DELETE FROM memories WHERE id = %s", [memory_id])
                    purged = True
                self._commit()
            except Exception:
                self._rollback()
                raise
        return {"purged": purged, "revived": revived}

    def purge_subject(
        self: _PgHost,
        *,
        entity: str | None = None,
        principal: str | None = None,
        dry_run: bool = True,
        client_id: str = "fleet",
        actor_bot: str = "system",
    ) -> dict[str, Any]:
        ent_ref = (entity or "").strip() or None
        prin_ref = (principal or "").strip() or None
        if ent_ref is None and prin_ref is None:
            raise ValueError("Provide entity and/or principal to purge_subject.")
        if client_id != FLEET_CLIENT_ID:
            policy = get_policy(client_id)
            if not policy.write or not (policy.role == "admin" or owner_level(client_id)):
                raise PermissionError(
                    "Purging a subject requires fleet, owner-level, or admin write authority."
                )
        with self._lock:
            try:
                entity_id: str | None = None
                entity_name_keys: list[str] = []
                if ent_ref is not None:
                    entity_id = self._resolve_entity_id(ent_ref)
                    if entity_id is not None:
                        erow_meta = self._fetchone(
                            "SELECT name FROM entities WHERE id = %s", [entity_id]
                        )
                        if erow_meta is not None and erow_meta.get("name"):
                            entity_name_keys.append(str(erow_meta["name"]))
                    if entity_id is None and prin_ref is None:
                        digest = _subject_hash(entity_id=ent_ref.lower(), principal=None)
                        return {
                            "dry_run": bool(dry_run),
                            "matched": 0,
                            "summaries_affected": 0,
                            "purged": 0,
                            "entity_deleted": False,
                            "subject_hash": digest,
                        }
                matched_map: dict[str, dict[str, Any]] = {}
                if entity_id is not None:
                    erows = self._fetchall(
                        "SELECT m.* FROM memories m JOIN memory_entities me ON me.memory_id = m.id "
                        "WHERE me.entity_id = %s",
                        [entity_id],
                    )
                    for r in erows:
                        matched_map[str(r["id"])] = r
                if prin_ref is not None:
                    prows = self._fetchall(
                        "SELECT * FROM memories WHERE principal = %s", [prin_ref]
                    )
                    for r in prows:
                        matched_map[str(r["id"])] = r

                matched_ids = set(matched_map)
                cand_sids: set[str] = {
                    str(r["hidden_by"]) for r in matched_map.values() if r.get("hidden_by")
                }
                if matched_ids:
                    ac_rows = self._fetchall(
                        "SELECT memory_ids, ref FROM auto_changes "
                        "WHERE kind IN ('summary_built', 'summary_unfolded')"
                    )
                    for ac in ac_rows:
                        ref_obj = _parse_json_any(ac.get("ref"), {})
                        if not isinstance(ref_obj, dict):
                            continue
                        named_s: set[str] = set()
                        for key_name in ("folded", "unfolded"):
                            vals = ref_obj.get(key_name)
                            if isinstance(vals, list):
                                named_s.update(str(x) for x in vals)
                        if matched_ids & named_s:
                            sid_val = ref_obj.get("summary_id")
                            if isinstance(sid_val, str) and sid_val:
                                cand_sids.add(sid_val)
                cand_sids -= matched_ids
                summary_map: dict[str, dict[str, Any]] = {}
                frontier = sorted(cand_sids)
                while frontier:
                    next_frontier: list[str] = []
                    for sid in frontier:
                        if sid in summary_map or sid in matched_ids:
                            continue
                        srow = self._fetchone("SELECT * FROM memories WHERE id = %s", [sid])
                        if srow is None or not _is_summary_row(srow):
                            continue
                        summary_map[sid] = srow
                        succ_s = srow.get("superseded_by")
                        if isinstance(succ_s, str) and succ_s and succ_s not in summary_map and succ_s not in matched_ids:
                            next_frontier.append(succ_s)
                        hid_s = srow.get("hidden_by")
                        if isinstance(hid_s, str) and hid_s and hid_s not in summary_map and hid_s not in matched_ids:
                            next_frontier.append(hid_s)
                    frontier = sorted(set(next_frontier))
                summary_ids = set(summary_map)
                matched_map.update(summary_map)
                all_delete_ids = matched_ids | summary_ids
                for mid in sorted(all_delete_ids):
                    row = matched_map.get(mid)
                    if row is not None and row.get("legal_hold"):
                        raise ValueError(
                            f"Cannot purge subject: memory {mid} is under legal hold."
                        )

                digest = _subject_hash(
                    entity_id=entity_id if entity_id is not None else (ent_ref.lower() if ent_ref else None),
                    principal=prin_ref,
                )
                if dry_run:
                    return {
                        "dry_run": True,
                        "matched": len(matched_ids),
                        "summaries_affected": len(summary_ids),
                        "purged": 0,
                        "entity_deleted": entity_id is not None,
                        "subject_hash": digest,
                    }

                # Relink supersede chains around every deleted node.
                for mid in sorted(all_delete_ids):
                    row = matched_map.get(mid)
                    succ = str(row["superseded_by"]) if (row and row.get("superseded_by")) else None
                    seen_s = {mid}
                    while succ and succ in all_delete_ids and succ not in seen_s:
                        seen_s.add(succ)
                        s_row = matched_map.get(succ)
                        succ = str(s_row["superseded_by"]) if (s_row and s_row.get("superseded_by")) else None
                    if succ in seen_s:
                        succ = None
                    self._execute(
                        "UPDATE memories SET superseded_by = %s WHERE superseded_by = %s",
                        [succ, mid],
                    )
                for sid in sorted(summary_ids):
                    self._execute(
                        "UPDATE memories SET hidden_by = NULL WHERE hidden_by = %s", [sid]
                    )

                for mid in sorted(all_delete_ids):
                    self._execute(
                        "UPDATE ingest_log SET memory_id = NULL WHERE memory_id = %s", [mid]
                    )
                    self._execute("DELETE FROM memories WHERE id = %s", [mid])

                entity_deleted = False
                if entity_id is not None:
                    self._execute("DELETE FROM entities WHERE id = %s", [entity_id])
                    entity_deleted = True
                _scrub_pg_aux_tables(
                    self,
                    delete_ids=all_delete_ids,
                    entity_id=entity_id,
                    entity_name_keys=entity_name_keys,
                    entity_deleted=entity_deleted,
                )
                self._commit()
            except Exception:
                self._rollback()
                raise

        self.record_audit_event(
            action="subject_purged",
            tool="purge_subject",
            client_id=client_id,
            actor_bot=actor_bot,
            target_ids=[],
            detail=(
                f"subject_hash={digest} purged={len(all_delete_ids)} "
                f"summaries={len(summary_ids)} entity_deleted={int(entity_deleted)}"
            ),
            emit_sink=True,
        )
        return {
            "dry_run": False,
            "matched": len(matched_ids),
            "summaries_affected": len(summary_ids),
            "purged": len(all_delete_ids),
            "summaries_purged": len(summary_ids),
            "entity_deleted": entity_deleted,
            "subject_hash": digest,
        }
