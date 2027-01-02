"""Procedural playbooks stored as standard Recallkeeper memories.

Playbooks use ordinary memories tagged `["playbook", "playbook:<slug>", "trigger:<trigger>"]`,
so they inherit scopes, sensitivity tiers, provenance rules, DLP checks, audit logging,
backups, and encryption without adding any new table or MCP tool schema.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from recallkeeper_mcp.bubbles import split_project_branch
from recallkeeper_mcp.scopes import WriteScope, call_scope

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
        "in", "is", "it", "of", "on", "or", "the", "to", "with",
    }
)


def _norm_slug(slug: str) -> str:
    clean = str(slug or "").strip().lower()
    if not _SLUG_RE.fullmatch(clean):
        raise ValueError(
            f"Invalid playbook slug {slug!r}: use lowercase letters, digits, '.', '-' and '_', "
            "1 to 64 characters starting with a letter or digit."
        )
    return clean


def _norm_trigger(trigger: str) -> str:
    clean = " ".join(str(trigger or "").strip().lower().split())
    if not clean:
        raise ValueError("playbook trigger must not be empty")
    return clean


def _clean_steps(steps: Sequence[str] | str) -> list[str]:
    raw_items: Sequence[str]
    if isinstance(steps, str):
        raw_items = steps.splitlines()
    else:
        raw_items = steps
    out: list[str] = []
    for item in raw_items:
        stripped = re.sub(r"^(?:\d+[.)]|[-*+])\s+", "", str(item or "").strip()).strip()
        if stripped:
            out.append(stripped)
    if not out:
        raise ValueError("playbook steps must contain at least one non-empty step")
    return out


def _tags_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return []
        return [str(t) for t in parsed] if isinstance(parsed, list) else []
    if isinstance(raw, (list, tuple)):
        return [str(t) for t in raw]
    return []


def _get(row_or_dict: Mapping[str, Any], key: str, default: Any = None) -> Any:
    try:
        return row_or_dict[key]
    except (KeyError, IndexError, TypeError):
        return default


def _tokens(text: str) -> set[str]:
    raw = [t for t in _WORD_RE.findall((text or "").lower()) if len(t) >= 2]
    filtered = [t for t in raw if t not in _STOPWORDS]
    return set(filtered or raw)


def _branch_tags(tags: Sequence[str]) -> set[str]:
    return {
        t.strip().lower()[7:]
        for t in tags
        if t.strip().lower().startswith("branch:") and t.strip()[7:]
    }


def _branch_allowed(tags: Sequence[str], branch: str | None) -> bool:
    btags = _branch_tags(tags)
    if not btags:
        return True
    if branch is None:
        return False
    return branch in btags


def format_playbook_content(
    title: str,
    *,
    trigger: str,
    steps: Sequence[str] | str,
    verification: str = "",
) -> str:
    """Format a structured playbook memory body deterministically."""
    clean_title = str(title or "").strip()
    if not clean_title:
        raise ValueError("playbook title must not be empty")
    clean_trigger = " ".join(str(trigger or "").strip().split())
    if not clean_trigger:
        raise ValueError("playbook trigger must not be empty")
    clean_steps = _clean_steps(steps)
    lines = [
        f"Playbook: {clean_title}",
        f"Trigger: {clean_trigger}",
        "Steps:",
    ]
    for idx, step in enumerate(clean_steps, start=1):
        lines.append(f"{idx}. {step}")
    clean_verify = str(verification or "").strip()
    if clean_verify:
        lines.append(f"Verification: {clean_verify}")
    return "\n".join(lines)


def parse_playbook(row_or_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Parse a playbook memory row/dict into structured fields."""
    mem_id = str(_get(row_or_dict, "id", "") or "")
    content = str(_get(row_or_dict, "content", "") or "")
    tags = _tags_list(_get(row_or_dict, "tags", []))

    slug = ""
    trigger = ""
    for raw_tag in tags:
        low = raw_tag.strip().lower()
        if not slug and low.startswith("playbook:") and low[9:]:
            slug = low[9:]
        elif not trigger and low.startswith("trigger:") and low[8:]:
            trigger = raw_tag.strip()[8:].strip()
    if not slug:
        slug = mem_id[:8] if mem_id else "playbook"

    title = ""
    steps: list[str] = []
    verification = ""
    in_steps = False
    for line in content.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("playbook:"):
            title = s[9:].strip()
            in_steps = False
        elif low.startswith("trigger:"):
            if not trigger:
                trigger = s[8:].strip()
            in_steps = False
        elif low == "steps:":
            in_steps = True
        elif low.startswith("verification:"):
            verification = s[13:].strip()
            in_steps = False
        elif in_steps:
            cleaned = re.sub(r"^(?:\d+[.)]|[-*+])\s+", "", s).strip()
            if cleaned:
                steps.append(cleaned)
    if not title:
        first_line = content.splitlines()[0].strip() if content.splitlines() else slug
        title = first_line[:120] or slug

    return {
        "id": mem_id,
        "slug": slug,
        "title": title,
        "trigger": trigger,
        "steps": steps,
        "verification": verification,
        "content": content,
        "tags": tags,
        "source_bot": _get(row_or_dict, "source_bot"),
        "provenance": _get(row_or_dict, "provenance"),
        "created_at": _get(row_or_dict, "created_at"),
        "scope": _get(row_or_dict, "scope"),
        "scope_key": _get(row_or_dict, "scope_key"),
        "sensitivity": _get(row_or_dict, "sensitivity"),
    }


def playbook_feedback_stats(
    store_or_conn: Any, memory_ids: Sequence[str]
) -> dict[str, dict[str, float | int]]:
    """Return right/wrong/unclear counts and Laplace-smoothed win_rate per memory_id."""
    unique_ids = list(dict.fromkeys(str(mid) for mid in memory_ids if mid))
    if not unique_ids:
        return {}
    stats: dict[str, dict[str, float | int]] = {
        mid: {"right": 0, "wrong": 0, "unclear": 0, "win_rate": 0.5}
        for mid in unique_ids
    }
    fb_fn = getattr(store_or_conn, "feedback_counts", None)
    if callable(fb_fn):
        try:
            raw_counts = fb_fn(unique_ids)
        except Exception:  # noqa: BLE001 - degrade to neutral priors
            return stats
        for mid, entry in (raw_counts or {}).items():
            if mid not in stats or not isinstance(entry, Mapping):
                continue
            right = int(entry.get("right", 0) or 0)
            wrong = int(entry.get("wrong", 0) or 0)
            unclear = int(entry.get("unclear", 0) or 0)
            stats[mid] = {
                "right": right,
                "wrong": wrong,
                "unclear": unclear,
                "win_rate": (right + 1.0) / (right + wrong + 2.0),
            }
        return stats

    direct_conn = hasattr(store_or_conn, "execute")
    if not direct_conn and not hasattr(store_or_conn, "_conn"):
        return stats
    read_scope = None if direct_conn else getattr(store_or_conn, "_read_scope", None)
    try:
        from contextlib import nullcontext

        scope_cm = read_scope() if callable(read_scope) else nullcontext()
        with scope_cm:
            conn: Any = store_or_conn if direct_conn else getattr(store_or_conn, "_conn", None)
            if conn is None or not hasattr(conn, "execute"):
                return stats
            for start in range(0, len(unique_ids), 500):
                chunk = unique_ids[start : start + 500]
                marks = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT memory_id, rating, COUNT(*) FROM feedback "
                    f"WHERE memory_id IN ({marks}) GROUP BY memory_id, rating",
                    chunk,
                ).fetchall()
                for row in rows:
                    mid = str(row[0])
                    rating = str(row[1])
                    count = int(row[2])
                    if mid in stats and rating in ("right", "wrong", "unclear"):
                        stats[mid][rating] = int(stats[mid][rating]) + count
        for mid, entry in stats.items():
            right = int(entry["right"])
            wrong = int(entry["wrong"])
            entry["win_rate"] = (right + 1.0) / (right + wrong + 2.0)
    except Exception:  # noqa: BLE001 - degrade cleanly on restricted/mock handles
        return stats
    return stats


def create_playbook(
    store: Any,
    *,
    slug: str,
    title: str,
    trigger: str,
    steps: Sequence[str] | str,
    verification: str = "",
    project: str | None = None,
    source_bot: str = "cli",
    provenance: str = "bot_inferred",
    client_id: str = "fleet",
) -> dict[str, Any]:
    """Create a playbook stored as a standard memory row."""
    norm_slug = _norm_slug(slug)
    norm_trigger = _norm_trigger(trigger)
    content = format_playbook_content(
        title, trigger=trigger, steps=steps, verification=verification
    )
    tags = ["playbook", f"playbook:{norm_slug}", f"trigger:{norm_trigger}"]
    write_scope = WriteScope("shared")
    if project is not None and str(project).strip():
        base_project, branch = split_project_branch(project)
        write_scope = WriteScope("project", base_project)
        if branch is not None:
            tags.append(f"branch:{branch}")
    stored = store.remember_detailed(
        content=content,
        kind="note",
        source_bot=source_bot,
        tags=tags,
        subject=f"playbook:{norm_slug}",
        provenance=provenance,
        client_id=client_id,
        write_scope=write_scope,
    )
    parsed = parse_playbook({**stored, "content": content, "tags": tags, "source_bot": source_bot})
    parsed["right"] = 0
    parsed["wrong"] = 0
    parsed["unclear"] = 0
    parsed["win_rate"] = 0.5
    parsed["stored"] = stored
    return parsed


def list_playbooks(
    store: Any,
    *,
    project: str | None = None,
    viewer: str | None = None,
    client_id: str = "fleet",
) -> list[dict[str, Any]]:
    """List visible active playbooks for shared or project (with applies-to-<project>) scope."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    branch: str | None = None
    if project is not None and str(project).strip():
        base_project, branch = split_project_branch(project)
        with call_scope(project=base_project):
            proj_rows = store.recall(
                "", limit=100, tags=["playbook"], viewer=viewer, client_id=client_id
            )
        with call_scope(project=None):
            shared_rows = store.recall(
                "",
                limit=100,
                tags=["playbook", f"applies-to-{base_project}"],
                viewer=viewer,
                client_id=client_id,
            )
        raw_rows = [*proj_rows, *shared_rows]
    else:
        raw_rows = store.recall(
            "", limit=100, tags=["playbook"], viewer=viewer, client_id=client_id
        )

    for row in raw_rows:
        mid = str(row.get("id") or "")
        if not mid or mid in seen:
            continue
        tags = _tags_list(row.get("tags"))
        if not _branch_allowed(tags, branch):
            continue
        seen.add(mid)
        rows.append(row)

    fb = playbook_feedback_stats(store, [str(r["id"]) for r in rows])
    out: list[dict[str, Any]] = []
    for row in rows:
        pb = parse_playbook(row)
        stats = fb.get(pb["id"], {"right": 0, "wrong": 0, "unclear": 0, "win_rate": 0.5})
        pb["right"] = int(stats["right"])
        pb["wrong"] = int(stats["wrong"])
        pb["unclear"] = int(stats["unclear"])
        pb["win_rate"] = float(stats["win_rate"])
        out.append(pb)
    out.sort(key=lambda p: (-float(p["win_rate"]), str(p["slug"]), str(p.get("created_at") or "")))
    return out


def playbook_lexical_score(query: str, playbook: Mapping[str, Any]) -> float:
    """Deterministic trigger/title/content lexical overlap score for matching a playbook."""
    q_clean = " ".join(str(query or "").strip().lower().split())
    if not q_clean:
        return 0.0
    q_tokens = _tokens(q_clean)
    trigger = str(playbook.get("trigger") or "").strip().lower()
    title = str(playbook.get("title") or "").strip().lower()
    content = str(playbook.get("content") or "").strip().lower()
    score = 0.0
    if trigger and trigger in q_clean:
        score += 2.0
    trig_tokens = _tokens(trigger)
    if q_tokens and trig_tokens:
        score += 1.5 * (len(q_tokens & trig_tokens) / len(trig_tokens))
    body_tokens = _tokens(f"{title} {content}")
    if q_tokens and body_tokens:
        score += 0.8 * (len(q_tokens & body_tokens) / len(q_tokens))
    return score


def match_playbooks(
    store: Any,
    query: str,
    *,
    project: str | None = None,
    viewer: str | None = None,
    client_id: str = "fleet",
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Match visible playbooks to `query`, weighted by feedback win_rate."""
    if not str(query or "").strip() or limit <= 0:
        return []
    playbooks = list_playbooks(store, project=project, viewer=viewer, client_id=client_id)
    scored: list[tuple[float, dict[str, Any]]] = []
    for pb in playbooks:
        lexical = playbook_lexical_score(query, pb)
        if lexical <= 0.0:
            continue
        win_rate = float(pb.get("win_rate", 0.5))
        total = lexical * win_rate
        scored.append((total, {**pb, "match_score": round(total, 6)}))
    scored.sort(key=lambda pair: (-pair[0], -float(pair[1]["win_rate"]), str(pair[1]["slug"])))
    return [pb for _score, pb in scored[:limit]]
