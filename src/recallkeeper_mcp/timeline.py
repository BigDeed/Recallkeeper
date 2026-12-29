"""timeline(subject, from, to): memories in date order, with where each date came from."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from recallkeeper_mcp.dates import parse_iso_date
from recallkeeper_mcp.entities import resolve_entity

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

MAX_LIMIT = 500


def _like(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def build_timeline(
    store: MemoryStore,
    subject: str | None,
    from_date: str | None,
    to_date: str | None,
    viewer: str | None = None,
    limit: int = 100,
    include_superseded: bool = False,
    client_id: str = "fleet",
) -> dict[str, Any]:
    conn = store._conn
    start = parse_iso_date(from_date) if from_date else None
    end = parse_iso_date(to_date) if to_date else None
    if start and end and start > end:
        raise ValueError(f"from_date {start} is after to_date {end}.")
    limit = max(1, min(limit, MAX_LIMIT))

    where = ["m.forgotten_at IS NULL"]
    params: list[Any] = []
    if not include_superseded:
        where.append("m.superseded_by IS NULL")
    match: dict[str, Any] = {"entity": None, "by": "all"}
    if subject and subject.strip():
        text = subject.strip()
        ent = resolve_entity(conn, text)
        if ent is not None and not store._can_view_entity(ent["id"], viewer, client_id):
            ent = None
        ors = ["LOWER(m.subject) = LOWER(?)"]
        params_or: list[Any] = [text]
        by = ["subject"]
        if ent is not None:
            ors.append("m.id IN (SELECT memory_id FROM memory_entities WHERE entity_id = ?)")
            params_or.append(ent["id"])
            by.insert(0, "entity")
            match["entity"] = ent["id"]
        else:
            ors.append("m.content LIKE ? ESCAPE '\\'")
            params_or.append(_like(text))
            by.append("text")
        where.append("(" + " OR ".join(ors) + ")")
        params.extend(params_or)
        match["by"] = "+".join(by)
    if start:
        where.append("m.event_date >= ?")
        params.append(start)
    if end:
        where.append("m.event_date <= ?")
        params.append(end)
    visible_sql, visible_params = store._visible_clause(viewer, client_id)
    sql = (
        "SELECT m.* FROM memories m WHERE " + " AND ".join(where) + visible_sql
        + " ORDER BY m.event_date ASC, m.created_at ASC, m.rowid ASC"
    )
    rows = conn.execute(sql, [*params, *visible_params]).fetchall()
    shown = rows[:limit]
    return {
        "subject": subject,
        "match": match,
        "from_date": start,
        "to_date": end,
        "count": len(rows),
        "truncated": len(rows) > len(shown),
        "events": [store._row_to_dict(r) for r in shown],
    }
