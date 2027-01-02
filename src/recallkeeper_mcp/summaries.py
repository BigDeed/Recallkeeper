"""Summaries and hidden originals (R3-b item 3). Rules only, no model.

The nightly job folds the OLDER members of a long series into one summary note, so recall,
ask, brief, cards and the audit stop wading through years of the same bill. Nothing is deleted:
the originals keep their rows, get `hidden_by` (the summary's id), show in history and timeline,
and come back with recall(include_hidden=true). Every fold writes a receipt; undo unfolds it.

Policy (conservative on purpose):
  - A series is a group of current memories that ask.same_series puts together, found per
    entity: memories that share an entity that is not common (ask.common_entities over rows of
    normal sensitivity only) are grouped with ask.group_series.
  - Only plain facts and notes with normal sensitivity are candidates. Never a rule, decision,
    preference or event, never a note that was asked to be one of those, never a summary.
  - A series is folded only when it has at least FOLD_MIN_OLD members older than FOLD_AGE_DAYS
    besides its newest member, after leaving out: any row with an open review flag (a flag
    whose memories are all normal), and any row recalled in the last RECENT_USE_DAYS days (use
    counts, item 2). The newest member and anything younger stay as they are.
  - The summary is a new memory: kind note, source_bot system, tag summary, linked to the series
    entity, event_date the newest folded day, text from a fixed template (at most SUMMARY_CHARS
    characters, "and N more" when longer). It must come out normal and new, or the fold is
    rolled back and counted.
  - A series that grows gets a new summary that replaces the old one (superseded_by), and the
    old summary's originals point to the new one. A group that mixes rows of two summaries, or
    holds only part of one, is left alone and counted.

Watermark: a cheap signature of the whole table (row count, highest rowid, forgotten,
superseded and folded counts) is kept in summary_state; a night where it did not change does
nothing. Each series scope keeps the signature of its member ids, so an unchanged series is not
rebuilt. Rows that only grow older (cross FOLD_AGE_DAYS) with no other change do not trigger a
run on their own; the next change in the store does.

Hidden rows: every rule above reads rows of normal sensitivity only (flags too), so a restricted
viewer gets the same result as if the private rows did not exist.

Unfolding (R3-d1): a summary never strands its originals and never keeps the text of a row that
became private. `unfold` takes a summary apart: its originals lose hidden_by and the summary is
retired, with a summary_unfolded receipt. It runs
  - at once, when set_sensitivity raises an original (or the summary) above normal: the summary
    is then raised to the same class, so its text is hidden wherever the original is;
  - at once, when anyone forgets or supersedes a summary note;
  - at night, for a summary that holds a row that is not normal, or whose own row is gone, and
    for a series whose newest live member is hidden (its successor was forgotten).
The scope is not disabled (unlike the owner's undo of summary_built), so a later night may fold
the rest again. A fold takes a contiguous oldest run only: it stops at the oldest row that must
stay visible, so ask's "Earlier:" values and earlier_total never skip a value. The summary's
write time is the newest folded row's (its receipt keeps the fold time), so it never shows as a
recent note in brief.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from datetime import date, timedelta, timezone
from typing import TYPE_CHECKING, Any

from recallkeeper_mcp.about import snippet
from recallkeeper_mcp.crypto_at_rest import decrypt_content, is_encrypted
from recallkeeper_mcp.scopes import WriteScope, shared_only_sql
from recallkeeper_mcp.site_profile import OWNER_ENTITY

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

log = logging.getLogger(__name__)

FOLD_MIN_OLD = 4
FOLD_AGE_DAYS = 90
RECENT_USE_DAYS = 60
SUMMARY_CHARS = 600
SUMMARY_LINE_CHARS = 90
SUMMARY_TAG = "summary"
SUMMARY_BOT = "system"
# The summary's link to its series entity. Not "manual": undo of a learned name refuses only
# when a bot linked notes to it on purpose (R3-d1).
SUMMARY_LINK_SOURCE = "system"
GLOBAL_SCOPE = "__global__"
_PROTECTED_PROJECT_TAGS = frozenset({"goal", "blocker", "failed-attempt", "rejected-path"})

SUMMARY_ROW_SQL = "(m.source_bot = 'system' AND m.tags LIKE '%\"summary\"%')"


class _Abort(Exception):
    """Roll back one group's fold."""


UNFOLD_SENTENCES = {
    "private": (
        "A note in a summary was marked private, so Recallkeeper took the summary apart. "
        "The other original notes are back in normal search."
    ),
    "retired": (
        "A summary note was forgotten or replaced, so the notes it folded are back in normal search."
    ),
    "name_gone": (
        "A learned name was undone, so the summary built on it was taken apart. "
        "The original notes are back in normal search."
    ),
    "newest_private": (
        "The newest note of a folded series was marked private, so Recallkeeper took its summary "
        "apart. The older notes are back in normal search."
    ),
    "newest_gone": (
        "The newest note of a folded series was forgotten, so Recallkeeper took its summary apart. "
        "The older notes are back in normal search."
    ),
}


def raise_historical_summaries(
    store: MemoryStore,
    memory_ids: list[str] | None = None,
    *,
    fallback_chain_from: list[str] | None = None,
) -> int:
    """Raise sensitivity of any summary row (current or superseded) that folded a memory
    whose sensitivity is now higher than the summary's. Never lowers sensitivity.

    Uses `auto_changes` (`kind = 'summary_built'`) to match exact `ref.folded` membership.
    For superseded summaries along `fallback_chain_from` (or along a `superseded_by` chain to
    any non-normal summary) that have no `summary_built` receipt, conservatively propagates
    sensitivity backward along `superseded_by`. Must run inside `_write_transaction`.
    Returns how many summary rows were raised."""
    from recallkeeper_mcp.sensitivity import rank

    if store._tx_depth < 1:
        raise RuntimeError("raise_historical_summaries must run inside _write_transaction")
    conn = store._conn
    target: set[str] | None = set(memory_ids) if memory_ids is not None else None
    if target is not None and not target:
        sens_targets: dict[str, str] = {}
    elif target is not None:
        marks = ",".join("?" * len(target))
        sens_targets = {
            r["id"]: r["sensitivity"]
            for r in conn.execute(
                f"SELECT id, sensitivity FROM memories WHERE id IN ({marks}) AND sensitivity != 'normal'",
                sorted(target),
            )
        }
    else:
        sens_targets = {
            r["id"]: r["sensitivity"]
            for r in conn.execute("SELECT id, sensitivity FROM memories WHERE sensitivity != 'normal'")
        }
    needed: dict[str, str] = {}
    with_receipt: set[str] = set()
    if sens_targets or fallback_chain_from or memory_ids is None:
        receipt_rows = conn.execute(
            "SELECT memory_ids, ref FROM auto_changes WHERE kind = 'summary_built'"
        ).fetchall()
        for r in receipt_rows:
            try:
                ref = json.loads(r["ref"]) if r["ref"] else {}
            except (TypeError, ValueError):
                continue
            sid = ref.get("summary_id")
            if not isinstance(sid, str) or not sid:
                continue
            with_receipt.add(sid)
            folded = ref.get("folded")
            if not isinstance(folded, list):
                continue
            for mid in folded:
                if mid in sens_targets:
                    cls = sens_targets[mid]
                    if sid not in needed or rank(cls) > rank(needed[sid]):
                        needed[sid] = cls
    # Walk superseded_by backward only when a predecessor summary lacks a summary_built receipt
    # (so a summary that only folded earlier normal rows is not over-raised when we know its set).
    seeds: dict[str, str] = dict(needed)
    chain_roots = list(fallback_chain_from or [])
    if memory_ids is None:
        chain_roots.extend(
            r[0]
            for r in conn.execute(
                f"SELECT m.id FROM memories m WHERE {SUMMARY_ROW_SQL} AND m.sensitivity != 'normal'"
            )
        )
    for root in chain_roots:
        row = conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (root,)).fetchone()
        if row is not None and row["sensitivity"] != "normal":
            prev = seeds.get(root)
            if prev is None or rank(row["sensitivity"]) > rank(prev):
                seeds[root] = row["sensitivity"]
    queue = list(seeds.items())
    visited: dict[str, str] = {}
    while queue:
        cur_id, cls = queue.pop()
        if cur_id in visited and rank(visited[cur_id]) >= rank(cls):
            continue
        visited[cur_id] = cls
        for (prev_id,) in conn.execute(
            f"SELECT m.id FROM memories m WHERE m.superseded_by = ? AND {SUMMARY_ROW_SQL}",
            (cur_id,),
        ).fetchall():
            if prev_id in with_receipt:
                continue
            old_need = needed.get(prev_id)
            if old_need is None or rank(cls) > rank(old_need):
                needed[prev_id] = cls
            queue.append((prev_id, cls))
    raised = 0
    for sid, cls in needed.items():
        srow = conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (sid,)).fetchone()
        if srow is not None and rank(cls) > rank(srow["sensitivity"]):
            conn.execute(
                "UPDATE memories SET sensitivity = ?, sensitivity_source = 'auto' WHERE id = ?",
                (cls, sid),
            )
            raised += 1
    return raised


def unfold(
    store: MemoryStore, summary_id: str, *, reason: str, now: str, extra_ids: list[str] | None = None
) -> int:
    """Take one summary apart, inside the store's write transaction: clear hidden_by of every
    row it folded, retire the summary (forgotten, unless it already is forgotten or replaced)
    and write a summary_unfolded receipt naming the originals and the summary. With reason
    "private" the summary is raised to the highest class of what it folded, so its text is
    hidden wherever that row is (history included), and any superseded summary that folded
    those rows is raised too. The scope stays enabled and its signature
    is cleared, so a later night may fold the rest again. `extra_ids` are more memories the
    receipt names (a private row that caused the unfold, so the receipt is hidden wherever that
    row is). Returns how many rows came back."""
    from recallkeeper_mcp.receipts import write_receipt
    from recallkeeper_mcp.sensitivity import rank

    if store._tx_depth < 1:
        raise RuntimeError("unfold must run inside _write_transaction")
    conn = store._conn
    rows = conn.execute("SELECT id, sensitivity FROM memories WHERE hidden_by = ?", (summary_id,)).fetchall()
    if not rows:
        return 0
    ids = sorted(r["id"] for r in rows)
    conn.execute("UPDATE memories SET hidden_by = NULL WHERE hidden_by = ?", (summary_id,))
    summary = conn.execute(
        "SELECT id, sensitivity, forgotten_at, superseded_by, legal_hold FROM memories WHERE id = ?",
        (summary_id,),
    ).fetchone()
    if summary is not None:
        highest = max([summary["sensitivity"], *(r["sensitivity"] for r in rows)], key=rank)
        if reason == "private" and rank(highest) > rank(summary["sensitivity"]):
            conn.execute(
                "UPDATE memories SET sensitivity = ?, sensitivity_source = 'auto' WHERE id = ?",
                (highest, summary_id),
            )
        if (
            summary["forgotten_at"] is None
            and summary["superseded_by"] is None
            and not summary["legal_hold"]
        ):
            conn.execute(
                "UPDATE memories SET forgotten_at = ?, forget_reason = ?, forget_source_bot = ?, "
                "forget_source_bot_raw = ?, forget_written_by = 'system' WHERE id = ?",
                (now, "Summary taken apart; the original notes are back.", SUMMARY_BOT, SUMMARY_BOT, summary_id),
            )
    if reason == "private":
        raise_historical_summaries(store, ids, fallback_chain_from=[summary_id])
    conn.execute("UPDATE summary_state SET signature = '', summary_id = NULL WHERE summary_id = ?", (summary_id,))
    write_receipt(
        store, "summary_unfolded", UNFOLD_SENTENCES[reason],
        memory_ids=[*ids, *(extra_ids or []), *([summary_id] if summary is not None else [])],
        ref={"summary_id": summary_id, "unfolded": ids, "reason": reason}, now=now,
    )
    return len(ids)


def repair(store: MemoryStore, now: str) -> int:
    """Unfold every summary that holds a row that is not normal, that is not normal itself, or
    that is gone (forgotten, replaced or deleted) while rows still point to it, and raise any
    superseded summary that folded a memory whose sensitivity is now higher. Inside the write
    lock; each summary in its own write transaction. Returns how many summaries were unfolded."""
    conn = store._conn
    bad = conn.execute(
        """
        SELECT DISTINCT h.hidden_by AS sid,
               MAX(h.sensitivity != 'normal' OR COALESCE(s.sensitivity, 'normal') != 'normal') AS private
        FROM memories h LEFT JOIN memories s ON s.id = h.hidden_by
        WHERE h.hidden_by IS NOT NULL
        GROUP BY h.hidden_by
        HAVING private = 1 OR MAX(s.id IS NULL OR s.forgotten_at IS NOT NULL OR s.superseded_by IS NOT NULL) = 1
        ORDER BY h.hidden_by
        """
    ).fetchall()
    for r in bad:
        with store._write_transaction():
            unfold(store, r["sid"], reason="private" if r["private"] else "retired", now=now)
    with store._write_transaction():
        raise_historical_summaries(store)
    return len(bad)


def is_summary(item: dict[str, Any]) -> bool:
    """Whether a memory (row dict or recall item) is a summary built by this job."""
    tags = item.get("tags")
    if isinstance(tags, str):
        try:
            tags = json.loads(tags)
        except json.JSONDecodeError:
            tags = []
    return item.get("source_bot") == SUMMARY_BOT and SUMMARY_TAG in (tags or [])


def global_signature(conn: Any) -> str:
    row = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(rowid), 0), "
        "SUM(forgotten_at IS NOT NULL), SUM(superseded_by IS NOT NULL), SUM(hidden_by IS NOT NULL), "
        "SUM(sensitivity = 'normal') FROM memories"
    ).fetchone()
    return ":".join(str(v or 0) for v in row)


def _candidates(store: MemoryStore) -> list[dict[str, Any]]:
    conn = store._conn
    rows = conn.execute(
        f"""
        SELECT m.* FROM memories m
        WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.sensitivity = 'normal'
          {shared_only_sql("m")}
          AND ((m.note = 0 AND m.kind = 'fact')
               OR (m.note = 1 AND COALESCE(m.requested_kind, 'note') IN ('fact', 'note')))
          AND NOT {SUMMARY_ROW_SQL}
          AND (m.hidden_by IS NULL OR m.hidden_by IN (
               SELECT s.id FROM memories s WHERE s.forgotten_at IS NULL AND s.superseded_by IS NULL))
        """
    ).fetchall()
    ents: dict[str, list[str]] = defaultdict(list)
    for mid, eid in conn.execute("SELECT memory_id, entity_id FROM memory_entities ORDER BY entity_id"):
        ents[mid].append(eid)
    out = []
    for r in rows:
        d = dict(r)
        if isinstance(d.get("content"), str) and is_encrypted(d["content"]):
            d["content"] = decrypt_content(d["content"], memory_id=str(d["id"]))
        d["kind"] = "note" if r["note"] else r["kind"]
        d["entities"] = ents.get(r["id"], [])
        d["tags"] = json.loads(r["tags"]) if r["tags"] else []
        out.append(d)
    return out


def _project_candidates(store: MemoryStore) -> dict[str, list[dict[str, Any]]]:
    """Eligible normal, non-expiring project facts/notes grouped strictly by project key."""
    conn = store._conn
    rows = conn.execute(
        f"""
        SELECT m.* FROM memories m
        WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.sensitivity = 'normal'
          AND m.scope = 'project' AND m.scope_key IS NOT NULL AND m.expires_at IS NULL
          AND ((m.note = 0 AND m.kind = 'fact')
               OR (m.note = 1 AND COALESCE(m.requested_kind, 'note') IN ('fact', 'note')))
          AND NOT {SUMMARY_ROW_SQL}
          AND (m.hidden_by IS NULL OR m.hidden_by IN (
               SELECT s.id FROM memories s WHERE s.forgotten_at IS NULL AND s.superseded_by IS NULL))
        """
    ).fetchall()
    ents: dict[str, list[str]] = defaultdict(list)
    for mid, eid in conn.execute("SELECT memory_id, entity_id FROM memory_entities ORDER BY entity_id"):
        ents[mid].append(eid)
    by_project: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        tags = json.loads(r["tags"]) if r["tags"] else []
        low_tags = {str(t).strip().lower() for t in tags}
        if low_tags & _PROTECTED_PROJECT_TAGS or any(t.startswith("applies-to-") for t in low_tags):
            continue
        d = dict(r)
        if isinstance(d.get("content"), str) and is_encrypted(d["content"]):
            d["content"] = decrypt_content(d["content"], memory_id=str(d["id"]))
        d["kind"] = "note" if r["note"] else r["kind"]
        d["entities"] = ents.get(r["id"], [])
        d["tags"] = tags
        by_project[str(r["scope_key"])].append(d)
    return by_project


def _flagged_ids(store: MemoryStore) -> set[str]:
    """Memories named by a pending review flag whose memories are all normal."""
    from recallkeeper_mcp.audit import flag_memory_ids

    conn = store._conn
    out: set[str] = set()
    for r in conn.execute("SELECT memory_ids, detail FROM pending_review WHERE status = 'pending'"):
        ids = flag_memory_ids(json.loads(r["memory_ids"]), json.loads(r["detail"]))
        if not ids:
            continue
        sens = conn.execute(
            f"SELECT sensitivity FROM memories WHERE id IN ({','.join('?' * len(ids))})", ids
        ).fetchall()
        if len(sens) == len(ids) and all(s[0] == "normal" for s in sens):
            out.update(ids)
    return out


def _recently_used(store: MemoryStore, today: date) -> set[str]:
    since = (today - timedelta(days=RECENT_USE_DAYS)).isoformat()
    return {r[0] for r in store._conn.execute("SELECT memory_id FROM memory_use WHERE last_recalled_at >= ?", (since,))}


def _day(item: dict[str, Any]) -> date:
    from recallkeeper_mcp.ask import row_day

    d = row_day(item, timezone.utc)
    return d if d is not None else date.min


def summary_text(entity_name: str, folded: list[dict[str, Any]]) -> str:
    """The fixed template, oldest value first, at most SUMMARY_CHARS characters."""
    rows = sorted(folded, key=lambda r: (r["created_at"], r["id"]))
    first, last = _day(rows[0]).isoformat(), _day(rows[-1]).isoformat()
    head = (
        f"Summary of {len(rows)} older notes about {entity_name}, {first} to {last}, folded by "
        "Recallkeeper; the original notes are kept in history:"
    )
    parts: list[str] = []
    for i, r in enumerate(rows):
        line = f" {_day(r).isoformat()}: {snippet(r['content'], SUMMARY_LINE_CHARS).rstrip('.')}."
        rest = len(rows) - i - 1
        tail = f" And {rest} more." if rest else ""
        more_after = f" And {len(rows) - i} more."
        if len(head) + sum(map(len, parts)) + len(line) + len(tail) > SUMMARY_CHARS:
            parts.append(more_after)
            break
        parts.append(line)
    return (head + "".join(parts))[:SUMMARY_CHARS]


def _member_signature(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def _state(conn: Any, scope: str) -> Any:
    return conn.execute("SELECT * FROM summary_state WHERE scope = ?", (scope,)).fetchone()


def _save_state(conn: Any, scope: str, signature: str, now: str, summary_id: str | None) -> None:
    conn.execute(
        "INSERT INTO summary_state (scope, signature, built_at, summary_id, disabled) VALUES (?, ?, ?, ?, 0) "
        "ON CONFLICT(scope) DO UPDATE SET signature = excluded.signature, built_at = excluded.built_at, "
        "summary_id = COALESCE(excluded.summary_id, summary_state.summary_id)",
        (scope, signature, now, summary_id),
    )


def run_summaries(
    store: MemoryStore, today: date, now: str | None = None, *, dry_run: bool = False
) -> dict[str, Any]:
    """Fold old series members into summaries. Idempotent and safe to interrupt: each group is
    one write transaction, and the global watermark is written last. Counts only."""
    from recallkeeper_mcp.ask import common_entities, group_series, person_entities
    from recallkeeper_mcp.store import utc_now_iso

    now = now or utc_now_iso()
    counts = {
        "quiet": 0, "groups": 0, "built": 0, "rebuilt": 0, "folded": 0, "unchanged": 0,
        "too_few": 0, "disabled": 0, "left_alone": 0, "unsafe": 0, "unfolded": 0,
    }
    conn = store._conn
    with store._write_lock:
        if not dry_run:
            # Before the quiet-night test: a summary made bad by any path is repaired every night.
            counts["unfolded"] += repair(store, now)
        sig = global_signature(conn)
        st = _state(conn, GLOBAL_SCOPE)
        if st is not None and st["signature"] == sig:
            counts["quiet"] = 1
            if dry_run:
                return {
                    "dry_run": True,
                    "quiet": 1,
                    "groups": 0,
                    "would_build": 0,
                    "would_rebuild": 0,
                    "would_fold": 0,
                    "unsafe": 0,
                }
            return counts
        rows = _candidates(store)
        by_id = {r["id"]: r for r in rows}
        common = common_entities(store, None, "fleet")
        persons = person_entities(store)
        flagged = _flagged_ids(store)
        used = _recently_used(store, today)
        names = {r[0]: r[1] for r in conn.execute("SELECT id, name FROM entities")}
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            for e in set(r["entities"]) - common - {OWNER_ENTITY}:
                buckets[e].append(r)
        assigned: set[str] = set()
        cutoff = today - timedelta(days=FOLD_AGE_DAYS)
        for entity in sorted(buckets):
            members = [r for r in buckets[entity] if r["id"] not in assigned]
            members.sort(key=lambda r: (r["created_at"], r["id"]), reverse=True)
            for group in group_series(members, common, persons):
                if len(group) < 2:
                    continue
                assigned.update(r["id"] for r in group)
                counts["groups"] += 1
                _consider(
                    store, entity, names.get(entity, entity), group, by_id, flagged, used,
                    cutoff, now, counts, dry_run=dry_run,
                )
        # Fold normal, non-expiring project series strictly within each project boundary.
        proj_map = _project_candidates(store)
        for proj in sorted(proj_map):
            prows = proj_map[proj]
            p_by_id = {r["id"]: r for r in prows}
            p_assigned: set[str] = set()
            p_scope = WriteScope("project", proj)
            p_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in prows:
                for e in set(r["entities"]) - common - {OWNER_ENTITY}:
                    p_buckets[e].append(r)
            for entity in sorted(p_buckets):
                members = [r for r in p_buckets[entity] if r["id"] not in p_assigned]
                members.sort(key=lambda r: (r["created_at"], r["id"]), reverse=True)
                for group in group_series(members, common, persons):
                    if len(group) < 2:
                        continue
                    p_assigned.update(r["id"] for r in group)
                    counts["groups"] += 1
                    _consider(
                        store, entity, names.get(entity, entity), group, p_by_id, flagged, used,
                        cutoff, now, counts, dry_run=dry_run, project=proj,
                        scope_prefix=f"project:{proj}:series:{entity}",
                        write_scope=p_scope, link_entity=entity,
                    )
            s_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in prows:
                if r["id"] in p_assigned:
                    continue
                subj_norm = str(r.get("subject") or "").strip().lower()
                if subj_norm:
                    s_buckets[subj_norm].append(r)
            for subj_norm in sorted(s_buckets):
                synth = f"__subj__:{proj}:{subj_norm}"
                members = sorted(
                    ({**r, "entities": [*(r["entities"]), synth]} for r in s_buckets[subj_norm]),
                    key=lambda r: (r["created_at"], r["id"]),
                    reverse=True,
                )
                subj_hash = hashlib.sha256(subj_norm.encode()).hexdigest()[:12]
                for group in group_series(members, common, persons):
                    if len(group) < 2:
                        continue
                    orig_group = [p_by_id[r["id"]] for r in group]
                    p_assigned.update(r["id"] for r in orig_group)
                    counts["groups"] += 1
                    newest_subj = str(
                        max(orig_group, key=lambda r: (r["created_at"], r["id"])).get("subject") or subj_norm
                    ).strip()
                    _consider(
                        store, synth, f"{proj} ({newest_subj})", orig_group, p_by_id, flagged, used,
                        cutoff, now, counts, dry_run=dry_run, project=proj,
                        scope_prefix=f"project:{proj}:subject:{subj_hash}",
                        write_scope=p_scope, link_entity=None,
                        summary_subject=newest_subj, subject_key=subj_norm,
                    )
        if dry_run:
            return {
                "dry_run": True,
                "quiet": 0,
                "groups": counts["groups"],
                "would_build": counts["built"],
                "would_rebuild": counts["rebuilt"],
                "would_fold": counts["folded"],
                "unsafe": counts["unsafe"],
            }
        with store._write_transaction():
            _save_state(conn, GLOBAL_SCOPE, global_signature(conn), now, None)
    return counts


def _consider(
    store: MemoryStore,
    entity: str,
    entity_name: str,
    group: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    flagged: set[str],
    used: set[str],
    cutoff: date,
    now: str,
    counts: dict[str, int],
    *,
    dry_run: bool = False,
    project: str | None = None,
    scope_prefix: str | None = None,
    write_scope: WriteScope | None = None,
    link_entity: str | None = None,
    summary_subject: str | None = None,
    subject_key: str | None = None,
) -> None:
    conn = store._conn
    if write_scope is None:
        write_scope = WriteScope("shared")
    if link_entity is None and project is None:
        link_entity = entity
    prefix = scope_prefix or f"series:{entity}"
    group = sorted(group, key=lambda r: (r["created_at"], r["id"]))
    newest = group[-1]
    ids = [r["id"] for r in group]
    summaries = {r["hidden_by"] for r in group if r["hidden_by"]}
    if len(summaries) == 1 and newest["hidden_by"]:
        if dry_run:
            return
        # The newest live member is hidden: its successor was forgotten or made private, so
        # the latest real value is under the summary. Take the summary apart. When no newer row
        # of the entity was retired but one is live and not normal, it was made private: the
        # receipt names it, so it is hidden wherever that row is (hard rule 1).
        scope_sql = " AND m.scope = 'shared'" if project is None else " AND m.scope = 'project' AND m.scope_key = ?"
        scope_params: tuple[Any, ...] = () if project is None else (project,)
        if link_entity is not None:
            match_from = "FROM memories m JOIN memory_entities me ON me.memory_id = m.id"
            match_where = "me.entity_id = ?"
            match_key = link_entity
        else:
            match_from = "FROM memories m"
            match_where = "LOWER(TRIM(COALESCE(m.subject, ''))) = ?"
            match_key = subject_key or ""
        retired = conn.execute(
            f"SELECT 1 {match_from} WHERE {match_where}{scope_sql} AND m.created_at > ? "
            "AND (m.forgotten_at IS NOT NULL OR m.superseded_by IS NOT NULL) LIMIT 1",
            (match_key, *scope_params, newest["created_at"]),
        ).fetchone()
        private = [] if retired else [r[0] for r in conn.execute(
            f"SELECT m.id {match_from} WHERE {match_where}{scope_sql} AND m.created_at > ? "
            "AND m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.sensitivity != 'normal' ORDER BY m.id",
            (match_key, *scope_params, newest["created_at"]),
        )]
        with store._write_transaction():
            unfold(store, newest["hidden_by"], reason="newest_private" if private else "newest_gone",
                   now=now, extra_ids=private)
        counts["unfolded"] += 1
        return
    if len(summaries) > 1:
        counts["left_alone"] += 1
        return
    old_summary = next(iter(summaries)) if summaries else None
    folded_now: set[str] = set()
    if old_summary:
        folded_now = {r[0] for r in conn.execute("SELECT id FROM memories WHERE hidden_by = ?", (old_summary,))}
        if not folded_now <= set(ids):
            counts["left_alone"] += 1
            return
        row = conn.execute("SELECT scope FROM summary_state WHERE summary_id = ?", (old_summary,)).fetchone()
        scope = row[0] if row else f"{prefix}:{group[0]['id']}"
    else:
        scope = f"{prefix}:{group[0]['id']}"
    state = _state(conn, scope)
    if state is not None and state["disabled"]:
        counts["disabled"] += 1
        return
    signature = _member_signature(ids)
    if state is not None and state["signature"] == signature:
        counts["unchanged"] += 1
        return
    # A contiguous oldest run: stop at the oldest row that must stay visible (too young, an open
    # flag, recalled lately), so the values left in normal search have no gap. Rows this scope
    # already folded stay folded.
    eligible = []
    blocked = False
    for r in group[:-1]:
        if r["id"] in folded_now:
            eligible.append(r)
        elif not blocked and _day(r) <= cutoff and r["id"] not in flagged and r["id"] not in used:
            eligible.append(r)
        else:
            blocked = True
    if len(eligible) < FOLD_MIN_OLD or {r["id"] for r in eligible} == folded_now:
        counts["too_few" if len(eligible) < FOLD_MIN_OLD else "unchanged"] += 1
        if not dry_run:
            with store._write_transaction():
                _save_state(conn, scope, signature, now, None)
        return
    text = summary_text(entity_name, eligible)
    source_ref = f"summary:{hashlib.sha256(scope.encode()).hexdigest()[:16]}"
    if dry_run:
        from recallkeeper_mcp.secrets_guard import check_no_secrets
        from recallkeeper_mcp.sensitivity import classify

        try:
            check_no_secrets(text, summary_subject, SUMMARY_TAG)
            check_no_secrets(source_ref, cards=False)
        except ValueError:
            counts["unsafe"] += 1
            return
        if classify(text, summary_subject, [SUMMARY_TAG, source_ref]) != "normal":
            counts["unsafe"] += 1
            return
        counts["rebuilt" if old_summary else "built"] += 1
        counts["folded"] += len(eligible) - len(folded_now)
        return
    vector = store._embed_foreground(text)  # before BEGIN IMMEDIATE
    newest_folded = max(eligible, key=lambda r: (r["created_at"], r["id"]))
    try:
        with store._write_transaction():
            # The write time is the newest folded row's (at least FOLD_AGE_DAYS old), so the
            # summary is never a recent note in brief; the receipt keeps the fold time. The
            # source_ref names no memory id.
            out = store.remember_detailed(
                text, "note", SUMMARY_BOT, tags=[SUMMARY_TAG],
                entities=[link_entity] if link_entity is not None else None,
                subject=summary_subject,
                provenance="bot_inferred", source_ref=source_ref,
                created_at=newest_folded["created_at"],
                event_date=_day(newest_folded).isoformat(), client_id="fleet", vector=vector,
                written_by="system", entity_link_source=SUMMARY_LINK_SOURCE,
                write_scope=write_scope,
            )
            if out["duplicate"] or out["sensitivity"] != "normal":
                raise _Abort("the summary would not be a new normal memory")
            sid = out["id"]
            fold_ids = sorted(r["id"] for r in eligible)
            marks = ",".join("?" * len(fold_ids))
            conn.execute(f"UPDATE memories SET hidden_by = ? WHERE id IN ({marks})", (sid, *fold_ids))
            if old_summary:
                store._mark_superseded(old_summary, sid, SUMMARY_BOT, "fleet")
            from recallkeeper_mcp.receipts import write_receipt

            write_receipt(
                store, "summary_built",
                f"Recallkeeper folded {len(fold_ids)} older notes about {entity_name} into one summary note. "
                "The original notes are kept and can still be found.",
                memory_ids=[*fold_ids, sid],
                ref={"summary_id": sid, "folded": fold_ids, "scope": scope, "replaces": old_summary},
                now=now,
            )
            _save_state(conn, scope, signature, now, sid)
    except (_Abort, ValueError) as exc:
        # ValueError: the secrets guard or a rule refused the text. The group is left as it was.
        log.info("summary for one series not built (%s)", type(exc).__name__)
        counts["unsafe"] += 1
        return
    counts["rebuilt" if old_summary else "built"] += 1
    counts["folded"] += len(eligible) - len(folded_now)
