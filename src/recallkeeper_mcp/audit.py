"""Weekly contradiction and stale-memory audit.

The audit only READS memories. It writes flags to `pending_review` (and a row to
`audit_runs`). Changing a memory afterwards is a separate step done with supersede or
forget, and only with the owner's OK.

Flag types
  conflict          two active memories about the same thing disagree on a value
                    (email, phone, amount, date, id, percent) or one reverses the other
  stale_dated       a memory mentions a due date, deadline or expiry that has passed
  stale_event       an event memory older than STALE_EVENT_DAYS that nobody superseded
  stale_series      several active memories from one bot share a subject (log entries); only
                    the newest is probably current
  unverified_rule   a rule or decision that is not backed by the owner's own words
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np

from recallkeeper_mcp.about import snippet
from recallkeeper_mcp.scopes import shared_only_sql
from recallkeeper_mcp.bots import require_bot
from recallkeeper_mcp.config import owner_name
from recallkeeper_mcp.crypto_at_rest import decrypt_content, is_encrypted
from recallkeeper_mcp.dates import FORWARD_CUES, cue_before, find_dates
from recallkeeper_mcp.embeddings import unpack_vector
from recallkeeper_mcp.sensitivity import resolve_viewer
from recallkeeper_mcp.series import routine_checks, wording_similarity
from recallkeeper_mcp.site_profile import current_profile

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

STALE_EVENT_DAYS = 60
CONFLICT_COSINE = 0.72
REVERSAL_COSINE = 0.75
GENERIC_MIN_ROWS = 20
GENERIC_ENTITY_SHARE = 0.35  # an entity on more than this share of memories says little
SEVERITIES = ("high", "medium", "low", "info")
STATUSES = ("pending", "dismissed", "resolved", "obsolete")

RESTRICTIVE = (
    "read-only", "readonly", "stays off", "never", "must not", "do not", "not allowed",
    "no autopay",
)


def _restrictive_cues() -> tuple[str, ...]:
    return (*RESTRICTIVE, f"until {current_profile().owner_name.lower()} asks")
PERMISSIVE = (
    "explicitly answered yes", "answered yes", "enabled", "approved", "turned on", "allowed",
)

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\(\d{3}\)\s?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d)")
_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")
_PCT = re.compile(r"\d+(?:\.\d+)?\s?%")
_ID = re.compile(r"(?<![\d/.\-$])\d{7,}(?![\d/\-])")


def _utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def typed_tokens(text: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    rest = text
    for m in _EMAIL.finditer(rest):
        out["email"].add(m.group(0).lower())
    rest = _EMAIL.sub(" ", rest)
    for m in _PHONE.finditer(rest):
        out["phone"].add(re.sub(r"\D", "", m.group(0)))
    rest = _PHONE.sub(" ", rest)
    for m in _MONEY.finditer(rest):
        out["money"].add(re.sub(r"[,\s]", "", m.group(0)))
    rest = _MONEY.sub(" ", rest)
    for m in _PCT.finditer(rest):
        out["percent"].add(re.sub(r"\s", "", m.group(0)))
    for f in find_dates(rest):
        out["date"].add(f.iso)
    for m in _ID.finditer(rest):
        out["id"].add(m.group(0))
    return out


# Dates are mostly the day a memory was written or confirmed, so two different dates in two
# memories about one thing is not evidence of a conflict. The other value types are.
IGNORED_CONFLICT_TYPES = ("date",)


def differing_types(a: str, b: str) -> list[str]:
    ta, tb = typed_tokens(a), typed_tokens(b)
    diff = []
    for kind in sorted((set(ta) & set(tb)) - set(IGNORED_CONFLICT_TYPES)):
        x, y = ta[kind], tb[kind]
        if x != y and not (x <= y or y <= x):
            diff.append(kind)
    return diff


def _has(text: str, cues: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(re.search(r"(?<![a-z])" + re.escape(c) + r"(?![a-z])", low) for c in cues)


def _fingerprint(flag_type: str, memory_ids: list[str]) -> str:
    raw = flag_type + "|" + ",".join(sorted(memory_ids))
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _has_column(store: MemoryStore, table: str, column: str) -> bool:
    return any(r[1] == column for r in store._conn.execute(f"PRAGMA table_info({table})"))


def _short(m: dict[str, Any]) -> str:
    return m["id"][:8]


def _active_rows(store: MemoryStore) -> list[dict[str, Any]]:
    event_expr = "COALESCE(m.event_date, substr(m.created_at, 1, 10))" if _has_column(
        store, "memories", "event_date"
    ) else "substr(m.created_at, 1, 10)"
    # Review cards are put to whoever reads them, so the audit compares shared rows only.
    shared = shared_only_sql("m") if _has_column(store, "memories", "scope") else ""
    sens_expr = "m.sensitivity" if _has_column(store, "memories", "sensitivity") else "'normal'"
    writer_expr = "m.written_by" if _has_column(store, "memories", "written_by") else "NULL"
    rows = store._conn.execute(
        f"""
        SELECT m.id, m.content, m.kind, m.note, m.requested_kind, m.source_bot, m.subject,
               m.provenance, m.created_at, {sens_expr} AS sensitivity, {writer_expr} AS written_by,
               {event_expr} AS when_date, e.vector AS vector
        FROM memories m LEFT JOIN memory_embeddings e ON e.memory_id = m.id
        WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL
          AND NOT (m.source_bot = 'system' AND m.tags LIKE '%"summary"%'){shared}
        """
    ).fetchall()
    ents: dict[str, set[str]] = defaultdict(set)
    for r in store._conn.execute("SELECT memory_id, entity_id FROM memory_entities"):
        ents[r[0]].add(r[1])
    out = []
    for r in rows:
        d = dict(r)
        if isinstance(d.get("content"), str) and is_encrypted(d["content"]):
            d["content"] = decrypt_content(d["content"], memory_id=str(d["id"]))
        d["effective_kind"] = "note" if r["note"] else r["kind"]
        d["entities"] = ents.get(r["id"], set())
        d["vec"] = unpack_vector(r["vector"]) if r["vector"] is not None else None
        del d["vector"]
        out.append(d)
    return out


@dataclass
class ConflictScan:
    """The conflict flags, plus the pairs that were left out as routine updates or as the
    owner's own newer words (owner_updates.py), each as (older id, newer id)."""

    findings: list[dict[str, Any]]
    routine_pairs: list[tuple[str, str]] = field(default_factory=list)
    owner_update_pairs: list[tuple[str, str]] = field(default_factory=list)
    # Counts only, never text: how many money-only pairs passed or failed each routine-update
    # condition. It tells the owner which threshold to tune.
    diagnostics: dict[str, int] = field(default_factory=dict)


def find_conflicts(store: MemoryStore) -> list[dict[str, Any]]:
    return scan_conflicts(store).findings


def scan_conflicts(store: MemoryStore, focus: str | None = None) -> ConflictScan:
    """Find conflicts. A newer memory that only restates an older one with a new amount (see
    series.is_routine_update) is not a conflict and is returned in routine_pairs instead.

    A newer memory in the owner's own words that changes an older rule, decision or preference
    on a later day (owner_updates.is_owner_update) is no question for the owner either: it is
    returned in owner_update_pairs, and the owner_updates job retires the older one.

    With `focus`, only pairs that include that memory id are compared (a write checks its own
    new row this way); the rest of the scan is the same."""
    from recallkeeper_mcp.owner_updates import blocked_pairs, is_owner_update

    rows = [r for r in _active_rows(store) if r["effective_kind"] != "event"]
    blocked = blocked_pairs(store)
    person_ids = {
        r[0] for r in store._conn.execute("SELECT id FROM entities WHERE type = 'person'")
    }
    if not rows:
        return ConflictScan([])
    link_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        for e in r["entities"]:
            link_counts[e] += 1
    # With very few memories every entity looks common, so only apply the guard to real stores.
    generic = (
        {e for e, n in link_counts.items() if n / len(rows) > GENERIC_ENTITY_SHARE}
        if len(rows) >= GENERIC_MIN_ROWS
        else set()
    )
    findings: list[dict[str, Any]] = []
    routine: list[tuple[str, str]] = []
    owner_updates: list[tuple[str, str]] = []
    diag: dict[str, int] = defaultdict(int)
    if focus is not None:
        mine = [r for r in rows if r["id"] == focus]
        pairs: Any = ((m, r) for m in mine for r in rows if r["id"] != focus)
    else:
        pairs = combinations(rows, 2)
    owner_ent = current_profile().owner_entity
    restrictive = _restrictive_cues()
    for a, b in pairs:
        if a["vec"] is None or b["vec"] is None:
            continue
        shared = (a["entities"] & b["entities"]) - generic
        same_subject = bool(a["subject"]) and a["subject"] == b["subject"]
        if not shared and not same_subject:
            continue
        pa = (a["entities"] & person_ids) - {owner_ent}
        pb = (b["entities"] & person_ids) - {owner_ent}
        if pa and pb and not (pa & pb):
            continue
        cos = float(
            np.dot(a["vec"], b["vec"]) / (np.linalg.norm(a["vec"]) * np.linalg.norm(b["vec"]))
        )
        older, newer = sorted((a, b), key=lambda r: r["created_at"])
        entity = sorted(shared)[0] if shared else None
        types = differing_types(a["content"], b["content"]) if cos >= CONFLICT_COSINE else []
        governed = (
            a["effective_kind"] in ("rule", "decision") and b["effective_kind"] in ("rule", "decision")
        )
        if types:
            checks = routine_checks(older, newer, types, bool(shared))
            if not checks["money_only"]:
                diag["other_types"] += 1
            else:
                diag["money_only"] += 1
                failed = [n for n in ("plain", "entity", "later", "item") if not checks[n]]
                diag["routine" if not failed else "fail:" + "+".join(failed)] += 1
                if failed == ["item"]:
                    jaccard, _, shared_words = wording_similarity(older["content"], newer["content"])
                    band = "j>=0.4" if jaccard >= 0.4 else "j0.25-0.4" if jaccard >= 0.25 else "j<0.25"
                    diag[f"item_near:{band}"] += 1
                    if shared_words < 3:
                        diag["item_near:under_3_shared_words"] += 1
            if all(checks.values()):
                routine.append((older["id"], newer["id"]))
                continue
            # Two memories that share a topic and show different amounts, with nothing saying they
            # are the same item (not one subject, not one wording, no amount with one label), are
            # most likely two different things. They stay in the queue as info, which the default
            # views hide, so no possible conflict is lost.
            weak = bool(types) and set(types) <= {"money", "percent", "id"} and not checks["item"]
            if not weak and is_owner_update(older, newer, blocked):
                owner_updates.append((older["id"], newer["id"]))
                continue
            if weak:
                diag["weak_info"] += 1
            findings.append(
                {
                    "flag_type": "conflict",
                    "severity": "info" if weak else ("high" if governed else "medium"),
                    "entity_id": entity,
                    "memory_ids": [older["id"], newer["id"]],
                    "summary": (
                        f"Memories {_short(older)} and {_short(newer)} share a topic and show "
                        f"different amounts, but nothing says they are the same item. "
                        f"Older: {snippet(older['content'], 110)} Newer: {snippet(newer['content'], 110)}"
                        if weak
                        else f"Memories {_short(older)} and {_short(newer)} are about the same thing but "
                        f"disagree on {', '.join(types)}. Older: {snippet(older['content'], 110)} "
                        f"Newer: {snippet(newer['content'], 110)}"
                    ),
                    "detail": (
                        {"differs_on": types, "cosine": round(cos, 3), "weak": True}
                        if weak
                        else {"differs_on": types, "cosine": round(cos, 3)}
                    ),
                }
            )
        elif (
            cos >= REVERSAL_COSINE
            and _has(older["content"], restrictive)
            and _has(newer["content"], PERMISSIVE)
            and not _has(newer["content"], restrictive)
            and older["effective_kind"] != "event"
        ):
            if is_owner_update(older, newer, blocked):
                owner_updates.append((older["id"], newer["id"]))
                continue
            findings.append(
                {
                    "flag_type": "conflict",
                    "severity": "high" if governed else "medium",
                    "entity_id": entity,
                    "memory_ids": [older["id"], newer["id"]],
                    "summary": (
                        f"Memory {_short(newer)} looks like it reverses {_short(older)} (a restriction "
                        f"that was later allowed). Older: {snippet(older['content'], 110)} "
                        f"Newer: {snippet(newer['content'], 110)}"
                    ),
                    "detail": {"differs_on": ["reversal"], "cosine": round(cos, 3)},
                }
            )
    return ConflictScan(findings, routine, owner_updates, dict(sorted(diag.items())))


def find_stale_dated(store: MemoryStore, today: date) -> list[dict[str, Any]]:
    owner_ent = current_profile().owner_entity
    findings = []
    for r in _active_rows(store):
        for f in find_dates(r["content"]):
            cue = cue_before(r["content"], f, FORWARD_CUES)
            if cue and f.value < today:
                days = (today - f.value).days
                findings.append(
                    {
                        "flag_type": "stale_dated",
                        "severity": "low" if r["effective_kind"] == "event" else "medium",
                        "entity_id": (sorted(r["entities"] - {owner_ent}) or [None])[0],
                        "memory_ids": [r["id"]],
                        "summary": (
                            f"Memory {_short(r)} mentions '{cue} {f.iso}', which passed {days} days "
                            f"ago. {snippet(r['content'], 140)}"
                        ),
                        "detail": {"cue": cue, "date": f.iso, "days_ago": days},
                    }
                )
                break
    return findings


def find_stale_events(store: MemoryStore, today: date) -> list[dict[str, Any]]:
    owner_ent = current_profile().owner_entity
    findings = []
    for r in _active_rows(store):
        if r["effective_kind"] != "event" or not r["when_date"]:
            continue
        try:
            when = date.fromisoformat(r["when_date"][:10])
        except ValueError:
            continue
        age = (today - when).days
        if age > STALE_EVENT_DAYS:
            findings.append(
                {
                    "flag_type": "stale_event",
                    "severity": "low",
                    "entity_id": (sorted(r["entities"] - {owner_ent}) or [None])[0],
                    "memory_ids": [r["id"]],
                    "summary": (
                        f"Event {_short(r)} is {age} days old and still active. "
                        f"{snippet(r['content'], 140)}"
                    ),
                    "detail": {"age_days": age, "event_date": r["when_date"]},
                }
            )
    return findings


def find_stale_series(store: MemoryStore) -> list[dict[str, Any]]:
    owner_ent = current_profile().owner_entity
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in _active_rows(store):
        if r["subject"] and r["effective_kind"] in ("event", "fact", "note"):
            groups[(r["source_bot"], r["subject"])].append(r)
    findings = []
    for (bot, subject), rows in sorted(groups.items()):
        if len(rows) < 2:
            continue
        rows.sort(key=lambda r: r["created_at"])
        older, newest = rows[:-1], rows[-1]
        findings.append(
            {
                "flag_type": "stale_series",
                "severity": "low",
                "entity_id": (sorted(newest["entities"] - {owner_ent}) or [None])[0],
                "memory_ids": [r["id"] for r in older],
                "summary": (
                    f"{len(older)} older entries from {bot} share the subject '{subject}' with a "
                    f"newer one ({_short(newest)}, {newest['created_at'][:10]}). They were never "
                    f"superseded, so only the newest is probably current."
                ),
                "detail": {
                    "subject": subject,
                    "source_bot": bot,
                    "newest_id": newest["id"],
                    "count": len(older),
                },
            }
        )
    return findings


def find_unverified_rules(store: MemoryStore) -> list[dict[str, Any]]:
    owner_ent = current_profile().owner_entity
    findings = []
    for r in _active_rows(store):
        if r["effective_kind"] in ("rule", "decision") and r["provenance"] != "owner_words":
            findings.append(
                {
                    "flag_type": "unverified_rule",
                    "severity": "info",
                    "entity_id": (sorted(r["entities"] - {owner_ent}) or [None])[0],
                    "memory_ids": [r["id"]],
                    "summary": (
                        f"{r['effective_kind'].capitalize()} {_short(r)} by {r['source_bot']} is not "
                        f"backed by {owner_name()}'s own words (provenance {r['provenance']}). "
                        f"{snippet(r['content'], 140)}"
                    ),
                    "detail": {"provenance": r["provenance"]},
                }
            )
    return findings


# ------------------------------------------------------------------ flag visibility

# Detail keys that hold a memory id. stale_series names its newest entry here (and its summary
# quotes that entry), so the caller must be able to see it too.
DETAIL_MEMORY_KEYS = ("newest_id",)


def flag_memory_ids(memory_ids: list[str], detail: dict[str, Any]) -> list[str]:
    """Every memory id a flag names: its memory_ids plus ids inside its detail."""
    ids: list[str] = []
    for mid in [*memory_ids, *(detail.get(key) for key in DETAIL_MEMORY_KEYS)]:
        if isinstance(mid, str) and mid not in ids:
            ids.append(mid)
    return ids


def _names_only_live(conn: Any, memory_ids: list[str], detail: dict[str, Any]) -> bool:
    """Whether every memory a finding names still exists and is neither forgotten, superseded
    nor folded into a summary."""
    for mid in flag_memory_ids(memory_ids, detail):
        row = conn.execute(
            "SELECT 1 FROM memories WHERE id = ? AND forgotten_at IS NULL AND superseded_by IS NULL "
            "AND hidden_by IS NULL",
            (mid,),
        ).fetchone()
        if row is None:
            return False
    return True


def _named_memories(store: MemoryStore, memory_ids: list[str], detail: dict[str, Any]) -> dict[str, Any]:
    """Every memory a flag names, mapped to its row, or to None when the row no longer exists."""
    out: dict[str, Any] = {}
    for mid in flag_memory_ids(memory_ids, detail):
        row = store._conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()
        if row is not None and isinstance(row["content"], str) and is_encrypted(row["content"]):
            d = dict(row)
            d["content"] = decrypt_content(d["content"], memory_id=str(d["id"]))
            out[mid] = d
        else:
            out[mid] = row
    return out


def _flag_visible(store: MemoryStore, named: dict[str, Any], viewer: str | None, client_id: str) -> bool:
    """Whether the viewer may see a flag that names these memories.

    A flag that names a row that no longer exists (for example after hard_purge) can still quote
    that row in its summary, so it fails closed: only the fleet client with a privileged viewer
    (sensitivity.PRIVILEGED_VIEWERS) sees it.
    """
    if any(m is None for m in named.values()):
        return client_id == "fleet" and resolve_viewer(viewer).privileged
    return all(store._can_view(m, viewer, client_id) for m in named.values())


def _row_visible(store: MemoryStore, row: Any, viewer: str | None, client_id: str) -> bool:
    named = _named_memories(store, json.loads(row["memory_ids"]), json.loads(row["detail"]))
    return _flag_visible(store, named, viewer, client_id)


def _visible_flag_rows(store: MemoryStore, viewer: str | None, client_id: str) -> list[Any]:
    rows = store._conn.execute("SELECT * FROM pending_review ORDER BY id").fetchall()
    return [r for r in rows if _row_visible(store, r, viewer, client_id)]


def _status_counts(rows: list[Any]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["status"]] += 1
    return dict(sorted(counts.items()))


def review_counts(store: MemoryStore, viewer: str | None = None, client_id: str = "fleet") -> dict[str, int]:
    """Flag counts by status. The fleet client counts every flag. Any other client counts only
    the flags it may see, so the numbers cannot reveal hidden memories."""
    if client_id == "fleet":
        return {
            row[0]: row[1]
            for row in store._conn.execute("SELECT status, COUNT(*) FROM pending_review GROUP BY status")
        }
    return _status_counts(_visible_flag_rows(store, viewer, client_id))


def _scoped_run(run: dict[str, Any], rows: list[Any]) -> dict[str, Any]:
    """An audit_runs row with its flag counts recounted from the given (visible) flags."""
    out = dict(run)
    out["flags_found"] = sum(1 for r in rows if r["last_run_id"] == run["id"])
    out["flags_new"] = sum(1 for r in rows if r["first_run_id"] == run["id"])
    out["flags_obsolete"] = sum(
        1
        for r in rows
        if r["status"] == "obsolete" and r["resolved_by"] == "system"
        and r["resolved_at"] == run["started_at"]
    )
    return out


# ------------------------------------------------------------------ audit run


def run_audit(
    store: MemoryStore,
    today: date | None = None,
    trigger: str = "manual",
    viewer: str | None = None,
    client_id: str = "fleet",
) -> dict[str, Any]:
    """Run every check and refresh pending_review. Never modifies memories.

    The audit always covers every memory. The totals it returns cover every flag for the fleet
    client, and only the flags the caller may see for any other client: otherwise a probe write
    plus a run would tell whether a hidden memory holds the probed value.
    """
    conn = store._conn
    today = today or datetime.now(timezone.utc).date()
    started = _utc()
    scan = scan_conflicts(store)
    findings = (
        scan.findings
        + find_stale_dated(store, today)
        + find_stale_events(store, today)
        + find_stale_series(store)
        + find_unverified_rules(store)
    )
    # One transaction from the audit_runs insert to the final counts: a failure or a locked
    # database rolls everything back and leaves the shared connection clean.
    with store._write_transaction():
        run_id = conn.execute(
            "INSERT INTO audit_runs (started_at, trigger, written_by) VALUES (?, ?, ?)",
            (started, trigger, client_id),
        ).lastrowid
        # The findings were computed before this transaction took the write lock. A purge,
        # forget or supersede that committed in between must not leave a flag that names or
        # quotes the gone memory, so each finding is re-checked here and skipped (not counted).
        findings = [f for f in findings if _names_only_live(conn, f["memory_ids"], f["detail"])]
        seen: set[str] = set()
        fingerprints: list[str] = []
        new_fps: set[str] = set()
        for f in findings:
            fp = _fingerprint(f["flag_type"], f["memory_ids"])
            seen.add(fp)
            fingerprints.append(fp)
            existing = conn.execute(
                "SELECT id, status FROM pending_review WHERE fingerprint = ?", (fp,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO pending_review (fingerprint, flag_type, severity, entity_id, memory_ids, "
                    "summary, detail, status, created_at, last_seen_at, first_run_id, last_run_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        fp, f["flag_type"], f["severity"], f["entity_id"], json.dumps(f["memory_ids"]),
                        f["summary"], json.dumps(f["detail"]), started, started, run_id, run_id,
                    ),
                )
                new_fps.add(fp)
            else:
                reopen = ", status = 'pending', resolved_at = NULL, resolved_by = NULL" if (
                    existing["status"] == "obsolete"
                ) else ""
                # detail and entity_id are refreshed with the summary: a stale_series flag keeps its
                # fingerprint when its newest entry changes, and detail.newest_id must follow it.
                conn.execute(
                    f"UPDATE pending_review SET last_seen_at = ?, last_run_id = ?, summary = ?, "
                    f"severity = ?, detail = ?, entity_id = ?{reopen} WHERE id = ?",
                    (
                        started, run_id, f["summary"], f["severity"], json.dumps(f["detail"]),
                        f["entity_id"], existing["id"],
                    ),
                )
        obsoleted = []
        for row in conn.execute(
            "SELECT id, fingerprint, memory_ids, detail FROM pending_review WHERE status = 'pending'"
        ).fetchall():
            if row["fingerprint"] not in seen:
                conn.execute(
                    "UPDATE pending_review SET status = 'obsolete', resolved_at = ?, resolved_by = 'system', "
                    "resolution_note = 'No longer applies (memory changed since the last audit).' "
                    "WHERE id = ?",
                    (started, row["id"]),
                )
                obsoleted.append(row)
        conn.execute(
            "UPDATE audit_runs SET finished_at = ?, flags_found = ?, flags_new = ?, flags_obsolete = ? "
            "WHERE id = ?",
            (_utc(), len(findings), len(new_fps), len(obsoleted), run_id),
        )
        if client_id == "fleet":
            counted = findings
            new = len(new_fps)
            obsolete = len(obsoleted)
        else:
            shown = [
                (f, fp)
                for f, fp in zip(findings, fingerprints)
                if _flag_visible(store, _named_memories(store, f["memory_ids"], f["detail"]), viewer, client_id)
            ]
            counted = [f for f, _ in shown]
            new = len({fp for _, fp in shown} & new_fps)
            obsolete = sum(1 for r in obsoleted if _row_visible(store, r, viewer, client_id))
        by_type: dict[str, int] = defaultdict(int)
        for f in counted:
            by_type[f["flag_type"]] += 1
        if client_id == "fleet":
            routine_updates = len(scan.routine_pairs)
        else:
            routine_updates = sum(
                1
                for pair in scan.routine_pairs
                if _flag_visible(store, _named_memories(store, list(pair), {}), viewer, client_id)
            )
        return {
            "run_id": run_id,
            "found": len(counted),
            "new": new,
            "obsolete": obsolete,
            "routine_updates": routine_updates,
            "routine_diagnostics": scan.diagnostics if client_id == "fleet" else {},
            "by_type": dict(by_type),
            "pending_total": review_counts(store, viewer, client_id).get("pending", 0),
        }


def review_queue(
    store: MemoryStore,
    status: str = "pending",
    flag_type: str | None = None,
    include_info: bool = False,
    limit: int = 50,
    viewer: str | None = None,
    client_id: str = "fleet",
) -> dict[str, Any]:
    """Flags for the viewer. A flag that names any memory the viewer may not see is left out.

    The fleet client gets every flag in counts and last_run and a hidden_restricted count. Any
    other client gets counts and last_run over the flags it may see only, and hidden_restricted
    is always 0, so none of the numbers reveal hidden memories.
    """
    conn = store._conn
    if status != "all" and status not in STATUSES:
        raise ValueError(f"status must be one of all, {', '.join(STATUSES)}")
    limit = max(1, min(limit, 200))
    clauses, params = [], []
    if status != "all":
        clauses.append("status = ?")
        params.append(status)
    if flag_type:
        clauses.append("flag_type = ?")
        params.append(flag_type)
    if not include_info and not flag_type:
        clauses.append("severity != 'info'")
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = conn.execute(
        f"SELECT * FROM pending_review {where} ORDER BY "
        "CASE severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 WHEN 'low' THEN 2 ELSE 3 END, id",
        params,
    ).fetchall()
    items = []
    hidden = 0
    for r in rows:
        ids = json.loads(r["memory_ids"])
        detail = json.loads(r["detail"])
        named = _named_memories(store, ids, detail)
        if not _flag_visible(store, named, viewer, client_id):
            hidden += 1
            continue
        if len(items) >= limit:
            continue
        mems = [
            {
                "id": m["id"],
                "kind": "note" if m["note"] else m["kind"],
                "source_bot": m["source_bot"],
                "provenance": m["provenance"],
                "created_at": m["created_at"],
                "snippet": snippet(m["content"], 200),
            }
            for m in (named.get(mid) for mid in ids)
            if m is not None
        ]
        items.append(
            {
                "id": r["id"],
                "flag_type": r["flag_type"],
                "severity": r["severity"],
                "entity": r["entity_id"],
                "status": r["status"],
                "summary": r["summary"],
                "memory_ids": ids,
                "memories": mems,
                "detail": detail,
                "first_seen": r["created_at"],
                "last_seen": r["last_seen_at"],
                "resolved_by": r["resolved_by"],
                "resolution_note": r["resolution_note"],
            }
        )
    last = conn.execute("SELECT * FROM audit_runs ORDER BY id DESC LIMIT 1").fetchone()
    last_run = dict(last) if last else None
    if client_id == "fleet":
        counts = review_counts(store, viewer, client_id)
    else:
        visible = _visible_flag_rows(store, viewer, client_id)
        counts = _status_counts(visible)
        hidden = 0
        if last_run is not None:
            last_run = _scoped_run(last_run, visible)
    return {
        "items": items,
        "counts": counts,
        "hidden_restricted": hidden,
        "last_run": last_run,
    }


def resolve_review(
    store: MemoryStore,
    review_id: int,
    resolution: str,
    note: str,
    resolved_by: str,
    client_id: str = "fleet",
) -> dict[str, Any]:
    """Mark a flag dismissed, resolved or reopened. Never touches any memory.

    A flag that names a memory resolved_by may not see (or a memory that no longer exists, unless
    the caller is fleet with a privileged resolved_by) fails exactly like a missing flag.
    """
    conn = store._conn
    by = require_bot(resolved_by, "resolved_by")
    if resolution not in ("dismissed", "resolved", "reopen"):
        raise ValueError("resolution must be dismissed, resolved or reopen")
    row = conn.execute(
        "SELECT id, memory_ids, detail FROM pending_review WHERE id = ?", (review_id,)
    ).fetchone()
    if row is None or not _row_visible(store, row, by, client_id):
        raise ValueError(f"No such review item: {review_id}")
    if resolution == "reopen":
        conn.execute(
            "UPDATE pending_review SET status = 'pending', resolved_at = NULL, resolved_by = NULL, "
            "resolution_note = NULL, written_by = ? WHERE id = ?",
            (client_id, review_id),
        )
    else:
        conn.execute(
            "UPDATE pending_review SET status = ?, resolved_at = ?, resolved_by = ?, "
            "resolution_note = ?, written_by = ? WHERE id = ?",
            (resolution, _utc(), by, note, client_id, review_id),
        )
    status = conn.execute("SELECT status FROM pending_review WHERE id = ?", (review_id,)).fetchone()[0]
    return {"id": review_id, "status": status}
