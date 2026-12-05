"""about(entity): a short summary of what is known about a person or thing, with sources."""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Any

from recallkeeper_mcp.entities import entity_dict, resolve_entity

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

_KIND_ORDER = {"rule": 0, "decision": 1, "preference": 2, "fact": 3, "note": 4, "event": 5}


def snippet(text: str, limit: int = 180) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= limit else flat[: limit - 3].rstrip() + "..."


def _line(item: dict[str, Any]) -> str:
    return f"[{item['id'][:8]}] {snippet(item['content'])}"


def build_about(
    store: MemoryStore,
    ref: str,
    viewer: str | None = None,
    limit: int = 20,
    client_id: str = "fleet",
) -> dict[str, Any]:
    conn = store._conn
    ent = resolve_entity(conn, ref)
    # An entity the caller may not read must fail exactly like a missing one, or the difference
    # between the two answers reveals that hidden people and things exist.
    if ent is not None and not store._can_view_entity(ent["id"], viewer, client_id):
        ent = None
    if ent is None:
        raise ValueError(store.unknown_entity_message(ref, viewer, client_id))
    limit = max(1, min(limit, 100))
    visible_sql, visible_params = store._visible_clause(viewer, client_id)
    rows = conn.execute(
        f"""
        SELECT m.* FROM memories m
        JOIN memory_entities me ON me.memory_id = m.id
        WHERE me.entity_id = ? AND m.forgotten_at IS NULL AND m.superseded_by IS NULL
          AND m.hidden_by IS NULL{visible_sql}
        """,
        (ent["id"], *visible_params),
    ).fetchall()
    items = [store._row_to_dict(r) for r in rows]
    items.sort(key=lambda d: d["created_at"], reverse=True)
    items.sort(key=lambda d: _KIND_ORDER.get(d["kind"], 9))

    by_kind = Counter(d["kind"] for d in items)
    by_bot = Counter(d["source_bot"] for d in items)
    counts = ", ".join(f"{n} {k}" for k, n in sorted(by_kind.items(), key=lambda kv: -kv[1]))
    head = f"{ent['name']} ({ent['type']})."
    if ent["description"]:
        head += f" {ent['description']}"
    parts = [head, f"{len(items)} active memories" + (f": {counts}." if counts else ".")]
    rules = [d for d in items if d["kind"] in ("rule", "decision")]
    prefs = [d for d in items if d["kind"] == "preference"]
    facts = [d for d in items if d["kind"] in ("fact", "note")]
    events = [d for d in items if d["kind"] == "event"]
    if rules:
        parts.append("Rules and decisions: " + " | ".join(_line(d) for d in rules[:5]))
    if prefs:
        parts.append("Preferences: " + " | ".join(_line(d) for d in prefs[:4]))
    if facts:
        parts.append("Facts: " + " | ".join(_line(d) for d in facts[:6]))
    if events:
        parts.append("Recent events: " + " | ".join(_line(d) for d in events[:3]))
    if by_bot:
        parts.append("Written by: " + ", ".join(f"{b} ({n})" for b, n in by_bot.most_common()) + ".")
    shown = items[:limit]
    return {
        "entity": entity_dict(ent),
        "summary": "\n".join(parts),
        "counts": {"active": len(items), "by_kind": dict(by_kind), "by_bot": dict(by_bot)},
        "memories": shown,
        "sources": [
            {"memory_id": d["id"], "source_bot": d["source_bot"], "source_ref": d.get("source_ref"),
             "created_at": d["created_at"]}
            for d in shown
        ],
        "truncated": len(items) > len(shown),
    }
