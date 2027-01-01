"""Entities (people and things) and memory<->entity links.

No person or thing is built in. An install may list the entities it wants to exist before
the first memory is stored in its site profile ([entities.<id>] in profile.toml, see
site_profile.py); they are inserted when the entity tables are first created. Everything
else is added through the add_entity tool or learned from the memories. Aliases are matched
on whole words, case-insensitively, with hyphens and underscores read as spaces.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone

from recallkeeper_mcp.site_profile import ENTITY_TYPES, PROFILE

# id -> (display name, type, aliases, description), from the site profile.
SEED: dict[str, tuple[str, str, tuple[str, ...], str]] = {
    e.slug: (e.name, e.type, e.aliases, e.description) for e in PROFILE.entities
}

_SEP = re.compile(r"[\s_\-]+")


def norm_text(text: str) -> str:
    return _SEP.sub(" ", text.lower()).strip()


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _alias_pattern(alias: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z0-9])" + re.escape(norm_text(alias)) + r"(?![a-z0-9])")


class EntityMatcher:
    """Compiled alias patterns for every entity currently in the table."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        rows = [
            (r["id"], r["name"], json.loads(r["aliases"]))
            for r in conn.execute("SELECT id, name, aliases FROM entities")
        ]
        self._patterns = self._compile(rows)

    @classmethod
    def from_rows(cls, rows: list[tuple[str, str, list[str]]]) -> EntityMatcher:
        inst = cls.__new__(cls)
        inst._patterns = cls._compile(rows)
        return inst

    @staticmethod
    def _compile(rows: list[tuple[str, str, list[str]]]) -> list[tuple[str, re.Pattern[str]]]:
        patterns: list[tuple[str, re.Pattern[str]]] = []
        for slug, display, aliases in rows:
            names = {slug.replace("-", " "), display, *aliases}
            for name in names:
                if norm_text(name):
                    patterns.append((slug, _alias_pattern(name)))
        return patterns

    def match(self, text: str) -> list[str]:
        hay = norm_text(text)
        found: list[str] = []
        for slug, pat in self._patterns:
            if slug not in found and pat.search(hay):
                found.append(slug)
        return found


def memory_haystack(content: str, subject: str | None, tags_json: str | list[str] | None) -> str:
    if isinstance(tags_json, str):
        try:
            tags = json.loads(tags_json)
        except json.JSONDecodeError:
            tags = []
    else:
        tags = tags_json or []
    return " \n ".join([content, subject or "", " ".join(tags)])


def seed_entities(conn: sqlite3.Connection) -> int:
    created = 0
    for slug, (name, etype, aliases, desc) in SEED.items():
        cur = conn.execute(
            "INSERT OR IGNORE INTO entities (id, name, type, aliases, description, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (slug, name, etype, json.dumps(list(aliases)), desc, _utc()),
        )
        created += cur.rowcount
    return created


def link_memory(
    conn: sqlite3.Connection, memory_id: str, slugs: list[str], source: str
) -> int:
    added = 0
    for slug in slugs:
        cur = conn.execute(
            "INSERT OR IGNORE INTO memory_entities (memory_id, entity_id, source, created_at) "
            "VALUES (?, ?, ?, ?)",
            (memory_id, slug, source, _utc()),
        )
        added += cur.rowcount
    return added


def autotag_all(conn: sqlite3.Connection) -> int:
    matcher = EntityMatcher(conn)
    added = 0
    for row in conn.execute("SELECT id, content, subject, tags FROM memories").fetchall():
        slugs = matcher.match(memory_haystack(row["content"], row["subject"], row["tags"]))
        added += link_memory(conn, row["id"], slugs, "auto")
    return added


def resolve_entity(conn: sqlite3.Connection, ref: str) -> sqlite3.Row | None:
    """Find an entity by id, name or alias (case, hyphen and spacing tolerant)."""
    if not ref or not ref.strip():
        return None
    key = norm_text(ref)
    if not key:
        return None
    for row in conn.execute("SELECT * FROM entities"):
        names = {row["id"].replace("-", " "), row["name"], *json.loads(row["aliases"])}
        if key in {norm_text(n) for n in names}:
            return row
    return None


def require_entities(
    conn: sqlite3.Connection,
    refs: list[str],
    *,
    can_view: Callable[[str], bool] | None = None,
) -> list[str]:
    slugs: list[str] = []
    for ref in refs:
        row = resolve_entity(conn, ref)
        if row is None:
            all_ids = [r[0] for r in conn.execute("SELECT id FROM entities ORDER BY id")]
            if can_view is not None:
                all_ids = [eid for eid in all_ids if can_view(eid)]
            valid = ", ".join(all_ids)
            raise ValueError(
                f"Unknown entity {ref!r}. Valid entities: {valid}. Use add_entity to create one."
            )
        if row["id"] not in slugs:
            slugs.append(row["id"])
    return slugs


def add_entity(
    conn: sqlite3.Connection,
    name: str,
    etype: str = "thing",
    aliases: list[str] | None = None,
    description: str = "",
    relink: bool = True,
    *,
    commit: bool = True,
    visible_sql: str = "",
    visible_params: tuple | list = (),
    can_view_entity: Callable[[str], bool] | None = None,
) -> dict[str, object]:
    if etype not in ENTITY_TYPES:
        raise ValueError(f"type must be one of {', '.join(ENTITY_TYPES)}")
    slug = slugify(name)
    if not slug:
        raise ValueError("name must not be empty")
    existing = resolve_entity(conn, name)
    if existing is not None:
        if can_view_entity is not None and not can_view_entity(existing["id"]):
            raise ValueError("Entity name is unavailable.")
        raise ValueError(f"Entity already exists: {existing['id']}")
    alias_list: list[str] = []
    for raw in aliases or []:
        if not raw or not raw.strip():
            continue
        cleaned = raw.strip()
        if not norm_text(cleaned):
            raise ValueError(f"Invalid alias {raw!r}: must contain at least one letter or digit.")
        alias_list.append(cleaned)
    conn.execute(
        "INSERT INTO entities (id, name, type, aliases, description, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (slug, name.strip(), etype, json.dumps(alias_list), description, _utc()),
    )
    linked = 0
    if relink:
        pat = EntityMatcher(conn)
        sql, params = _active_memories(visible_sql, visible_params)
        for row in conn.execute(sql, params).fetchall():
            if slug in pat.match(memory_haystack(row["content"], row["subject"], row["tags"])):
                linked += link_memory(conn, row["id"], [slug], "auto")
    if commit:
        conn.commit()
    return {"id": slug, "name": name.strip(), "type": etype, "aliases": alias_list, "linked": linked}


def entity_dict(row: sqlite3.Row) -> dict[str, object]:
    return {
        "id": row["id"],
        "name": row["name"],
        "type": row["type"],
        "aliases": json.loads(row["aliases"]),
        "description": row["description"],
    }


def entities_of(conn: sqlite3.Connection, memory_id: str) -> list[str]:
    return [
        r[0]
        for r in conn.execute(
            "SELECT entity_id FROM memory_entities WHERE memory_id = ? ORDER BY entity_id",
            (memory_id,),
        )
    ]


def unlink_memory(conn: sqlite3.Connection, memory_id: str, slugs: list[str]) -> int:
    if not slugs:
        return 0
    removed = 0
    for slug in slugs:
        cur = conn.execute(
            "DELETE FROM memory_entities WHERE memory_id = ? AND entity_id = ?",
            (memory_id, slug),
        )
        removed += cur.rowcount
    return removed


def unlink_auto_links(conn: sqlite3.Connection, memory_id: str, slugs: list[str]) -> int:
    if not slugs:
        return 0
    removed = 0
    for slug in slugs:
        cur = conn.execute(
            "DELETE FROM memory_entities WHERE memory_id = ? AND entity_id = ? AND source = 'auto'",
            (memory_id, slug),
        )
        removed += cur.rowcount
    return removed


def _link_source(conn: sqlite3.Connection, memory_id: str, entity_id: str) -> str | None:
    row = conn.execute(
        "SELECT source FROM memory_entities WHERE memory_id = ? AND entity_id = ?",
        (memory_id, entity_id),
    ).fetchone()
    return row["source"] if row else None


def _active_memories(
    visible_sql: str = "", visible_params: tuple | list = ()
) -> tuple[str, tuple]:
    """Active memories, optionally limited to rows a restricted client may read.

    `visible_sql` is the store's visibility clause, which uses the alias `m` and starts with
    AND, so the memories table must be aliased `m` here.
    """
    sql = (
        "SELECT m.id, m.content, m.subject, m.tags FROM memories m "
        "WHERE m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
        + visible_sql
    )
    return sql, tuple(visible_params)


_ACTIVE_MEMORIES = (
    "SELECT id, content, subject, tags FROM memories "
    "WHERE forgotten_at IS NULL AND superseded_by IS NULL"
)


def _matcher_rows(
    conn: sqlite3.Connection,
    slug: str,
    *,
    name: str,
    aliases: list[str],
) -> list[tuple[str, str, list[str]]]:
    rows: list[tuple[str, str, list[str]]] = []
    for row in conn.execute("SELECT id, name, aliases FROM entities"):
        if row["id"] == slug:
            rows.append((slug, name, aliases))
        else:
            rows.append((row["id"], row["name"], json.loads(row["aliases"])))
    return rows


def _haystack_mentions_phrase(haystack: str, phrase: str) -> bool:
    return _alias_pattern(phrase).search(norm_text(haystack)) is not None


def _affected_memory_ids(
    conn: sqlite3.Connection, phrases: list[str], visible_sql: str = "", visible_params: tuple | list = ()
) -> set[str]:
    ids: set[str] = set()
    if not phrases:
        return ids
    sql, params = _active_memories(visible_sql, visible_params)
    for row in conn.execute(sql, params).fetchall():
        hay = memory_haystack(row["content"], row["subject"], row["tags"])
        if any(_haystack_mentions_phrase(hay, p) for p in phrases):
            ids.add(row["id"])
    return ids


def _plan_resync_for_memory(
    conn: sqlite3.Connection,
    matcher: EntityMatcher,
    memory_id: str,
    touched_entity_ids: set[str],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Compute auto-link adds/removes only for entities whose alias sets changed."""
    row = conn.execute(
        "SELECT content, subject, tags FROM memories WHERE id = ?", (memory_id,)
    ).fetchone()
    if row is None:
        return [], []
    matched = set(matcher.match(memory_haystack(row["content"], row["subject"], row["tags"])))
    added: list[dict[str, str]] = []
    removed: list[dict[str, str]] = []
    for eid in sorted(touched_entity_ids):
        should_link = eid in matched
        source = _link_source(conn, memory_id, eid)
        if should_link:
            if source is None:
                added.append({"memory_id": memory_id, "entity_id": eid})
        elif source == "auto":
            removed.append({"memory_id": memory_id, "entity_id": eid})
    return added, removed


def _apply_resync_plans(
    conn: sqlite3.Connection,
    added: list[dict[str, str]],
    removed: list[dict[str, str]],
) -> None:
    for item in added:
        link_memory(conn, item["memory_id"], [item["entity_id"]], "auto")
    for item in removed:
        unlink_auto_links(conn, item["memory_id"], [item["entity_id"]])


def _resync_memories(
    conn: sqlite3.Connection,
    matcher: EntityMatcher,
    memory_ids: set[str],
    touched_entity_ids: set[str],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    added: list[dict[str, str]] = []
    removed: list[dict[str, str]] = []
    for mid in sorted(memory_ids):
        a, r = _plan_resync_for_memory(conn, matcher, mid, touched_entity_ids)
        added.extend(a)
        removed.extend(r)
    _apply_resync_plans(conn, added, removed)
    return added, removed


def _link_change_summary(
    added: list[dict[str, str]],
    removed: list[dict[str, str]],
) -> dict[str, object]:
    affected = sorted({x["memory_id"] for x in added + removed})
    return {
        "links_added": added,
        "links_removed": removed,
        "links_added_count": len(added),
        "links_removed_count": len(removed),
        "affected_memory_ids": affected,
    }


def update_entity(
    conn: sqlite3.Connection,
    entity: str,
    *,
    name: str | None = None,
    description: str | None = None,
    add_aliases: list[str] | None = None,
    remove_aliases: list[str] | None = None,
    dry_run: bool = False,
    commit: bool = True,
    visible_sql: str = "",
    visible_params: tuple | list = (),
    can_view_entity: Callable[[str], bool] | None = None,
) -> dict[str, object]:
    row = resolve_entity(conn, entity)
    if row is None:
        all_ids = [r[0] for r in conn.execute("SELECT id FROM entities ORDER BY id")]
        if can_view_entity is not None:
            all_ids = [eid for eid in all_ids if can_view_entity(eid)]
        valid = ", ".join(all_ids)
        raise ValueError(
            f"Unknown entity {entity!r}. Valid entities: {valid}. Use add_entity to create one."
        )
    slug = row["id"]
    cur_aliases = json.loads(row["aliases"])
    alias_remove_noops: list[str] = []
    aliases_removed: list[str] = []
    new_aliases = list(cur_aliases)

    for raw in remove_aliases or []:
        a = raw.strip()
        if not a:
            continue
        key = norm_text(a)
        matched = [x for x in new_aliases if norm_text(x) == key]
        if matched:
            for m in matched:
                new_aliases.remove(m)
                aliases_removed.append(m)
        else:
            alias_remove_noops.append(a)

    to_add: list[str] = []
    for raw in add_aliases or []:
        a = raw.strip()
        if not a:
            continue
        if not norm_text(a):
            raise ValueError(f"Invalid alias {raw!r}: must contain at least one letter or digit.")
        if norm_text(a) in {norm_text(x) for x in new_aliases}:
            continue
        other = resolve_entity(conn, a)
        if other is not None and other["id"] != slug:
            if can_view_entity is not None and not can_view_entity(other["id"]):
                raise ValueError(f"Alias {a!r} is unavailable.")
            raise ValueError(
                f"Alias {a!r} already belongs to entity {other['id']!r} ({other['name']})."
            )
        to_add.append(a)
    new_aliases.extend(to_add)

    new_name = name.strip() if name is not None else row["name"]
    new_desc = description if description is not None else row["description"]

    if name is not None and new_name:
        existing = resolve_entity(conn, new_name)
        if existing is not None and existing["id"] != slug:
            if can_view_entity is not None and not can_view_entity(existing["id"]):
                raise ValueError("Entity name is unavailable.")
            raise ValueError(
                f"Entity name {new_name!r} already belongs to entity {existing['id']!r} ({existing['name']})."
            )

    name_changed = name is not None and norm_text(name) != norm_text(row["name"])
    alias_changed = bool(to_add or aliases_removed)
    matching_changed = name_changed or alias_changed

    phrases: list[str] = []
    if alias_changed:
        phrases.extend(aliases_removed)
        phrases.extend(to_add)
    if name_changed:
        phrases.append(row["name"])
        phrases.append(new_name)

    added: list[dict[str, str]] = []
    removed: list[dict[str, str]] = []
    if matching_changed:
        touched_entity_ids = {slug}
        memory_ids = _affected_memory_ids(conn, phrases, visible_sql, visible_params)
        matcher = EntityMatcher.from_rows(
            _matcher_rows(conn, slug, name=new_name, aliases=new_aliases)
        )
        for mid in sorted(memory_ids):
            link_adds, link_removes = _plan_resync_for_memory(conn, matcher, mid, touched_entity_ids)
            added.extend(link_adds)
            removed.extend(link_removes)

    base_response: dict[str, object] = {
        "id": slug,
        "name": new_name,
        "type": row["type"],
        "aliases": new_aliases,
        "description": new_desc,
        "aliases_added": to_add,
        "aliases_removed": aliases_removed,
        "alias_remove_noops": alias_remove_noops,
        **_link_change_summary(added, removed),
    }

    if dry_run:
        base_response["dry_run"] = True
        return base_response

    conn.execute(
        "UPDATE entities SET name = ?, aliases = ?, description = ? WHERE id = ?",
        (new_name, json.dumps(new_aliases), new_desc, slug),
    )
    if matching_changed:
        _apply_resync_plans(conn, added, removed)
    if commit:
        conn.commit()
    base_response["dry_run"] = False
    return base_response
