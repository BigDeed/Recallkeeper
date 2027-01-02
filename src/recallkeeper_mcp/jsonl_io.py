"""Lossless JSONL export and import (format version 2).

One memory per line. A v2 line carries every column of the memories table (including
forgotten rows, sensitivity, supersede links and event dates) plus the entities linked to
the memory. Lines are ordered so that every `superseded_by` target comes before the rows
that point to it.

Import reads a v2 line back verbatim (same id, idempotent). A line with no
`export_version` is the old lossy format and goes through `remember_detailed`, then the
supersede chains are rebuilt. All lines are checked before anything is written, and the
whole import is one write transaction.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from recallkeeper_mcp.bots import require_bot
from recallkeeper_mcp.crypto_at_rest import decrypt_content, is_encrypted
from recallkeeper_mcp.dates import parse_created_at, parse_iso_date
from recallkeeper_mcp.entities import ENTITY_TYPES, resolve_entity
from recallkeeper_mcp.entity_graph import (
    _insert_sqlite_relation,
    normalize_relation,
    validate_validity,
)
from recallkeeper_mcp.kinds import MEMORY_KINDS
from recallkeeper_mcp.provenance import PROVENANCES, normalize_provenance
from recallkeeper_mcp.scopes import (
    ScopeError,
    WriteScope,
    parse_project,
    parse_session,
    parse_team,
)
from recallkeeper_mcp.secrets_guard import check_no_secrets
from recallkeeper_mcp.sensitivity import SENSITIVITIES, classify, rank
from recallkeeper_mcp.store import MemoryStore, content_hash, utc_now_iso

EXPORT_VERSION = 2

# Keys of a v2 line that are not memories columns.
_META_KEYS = {"export_version", "entities", "orphan_entities", "record_type"}
_INT_COLUMNS = {"note", "legal_hold"}
_REQUIRED = ("id", "content", "kind", "source_bot", "created_at")


class ImportFormatError(ValueError):
    """A line of the import file is not valid. `line` is its 1-based line number."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line


@dataclass
class ImportResult:
    imported: int = 0
    skipped_existing: int = 0
    legacy: int = 0
    tombstoned: int = 0
    ids: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ export


def _memory_columns(store: MemoryStore) -> list[str]:
    return [r["name"] for r in store._conn.execute("PRAGMA table_info(memories)")]


def _order_for_supersede(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stable order in which every superseded_by target precedes its pointers."""
    by_id = {r["id"]: r for r in rows}
    out: list[dict[str, Any]] = []
    done: set[str] = set()
    for row in rows:
        chain: list[dict[str, Any]] = []
        cur: dict[str, Any] | None = row
        seen: set[str] = set()
        while cur is not None and cur["id"] not in done and cur["id"] not in seen:
            seen.add(cur["id"])
            chain.append(cur)
            cur = by_id.get(cur.get("superseded_by") or "")
        for item in reversed(chain):
            done.add(item["id"])
            out.append(item)
    return out


def _dumps_line(record: dict[str, Any]) -> str:
    return (
        json.dumps(record, ensure_ascii=False)
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def export_lines(store: MemoryStore) -> list[str]:
    """Every memory, forgotten and restricted rows included, as v2 JSON lines."""
    conn = store._conn
    cols = _memory_columns(store)
    rows = conn.execute("SELECT * FROM memories ORDER BY created_at, id").fetchall()
    links: dict[str, list[dict[str, Any]]] = {}
    for r in conn.execute(
        "SELECT me.memory_id, me.source, me.created_at AS link_created_at, "
        "e.id, e.name, e.type, e.aliases, e.description, e.created_at AS entity_created_at, "
        "e.source AS entity_source "
        "FROM memory_entities me JOIN entities e ON e.id = me.entity_id "
        "ORDER BY me.memory_id, e.id"
    ):
        links.setdefault(r["memory_id"], []).append(
            {
                "id": r["id"],
                "source": r["source"],
                "entity_source": r["entity_source"],
                "name": r["name"],
                "type": r["type"],
                "aliases": json.loads(r["aliases"]),
                "description": r["description"],
                "created_at": r["entity_created_at"],
                "link_created_at": r["link_created_at"],
            }
        )
    orphans = [
        {
            "id": r["id"],
            "entity_source": r["source"],
            "name": r["name"],
            "type": r["type"],
            "aliases": json.loads(r["aliases"]),
            "description": r["description"],
            "created_at": r["created_at"],
        }
        for r in conn.execute(
            "SELECT e.* FROM entities e "
            "WHERE NOT EXISTS (SELECT 1 FROM memory_entities me WHERE me.entity_id = e.id) "
            "ORDER BY e.id"
        )
    ]
    records: list[dict[str, Any]] = []
    for row in rows:
        rec: dict[str, Any] = {"export_version": EXPORT_VERSION}
        for col in cols:
            rec[col] = row[col]
        if isinstance(rec.get("content"), str) and is_encrypted(rec["content"]):
            rec["content"] = decrypt_content(rec["content"], memory_id=str(rec["id"]))
        rec["tags"] = json.loads(row["tags"]) if row["tags"] else []
        rec["note"] = int(row["note"] or 0)
        if "legal_hold" in cols:
            rec["legal_hold"] = int(row["legal_hold"] or 0)
        rec["entities"] = links.get(row["id"], [])
        records.append(rec)
    ordered = _order_for_supersede(records)
    rel_lines: list[str] = []
    has_er = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'entity_relations'"
        ).fetchone()
        is not None
    )
    if has_er:
        for rr in conn.execute(
            "SELECT id, source_entity, relation, target_entity, memory_id, "
            "valid_from, valid_until, weight, created_at "
            "FROM entity_relations ORDER BY created_at, id"
        ):
            rel_lines.append(
                _dumps_line(
                    {
                        "export_version": EXPORT_VERSION,
                        "record_type": "entity_relation",
                        "id": rr["id"],
                        "source_entity": rr["source_entity"],
                        "relation": rr["relation"],
                        "target_entity": rr["target_entity"],
                        "memory_id": rr["memory_id"],
                        "valid_from": rr["valid_from"],
                        "valid_until": rr["valid_until"],
                        "weight": float(rr["weight"]),
                        "created_at": rr["created_at"],
                    }
                )
            )
    if orphans:
        if ordered:
            ordered[0]["orphan_entities"] = orphans
        else:
            return [
                _dumps_line(
                    {"export_version": EXPORT_VERSION, "record_type": "entity", "entities": orphans}
                ),
                *rel_lines,
            ]
    return [*(_dumps_line(r) for r in ordered), *rel_lines]


# ------------------------------------------------------------------ parsing and validation


def _opt_str(rec: dict[str, Any], key: str, line: int) -> None:
    v = rec.get(key)
    if v is not None and not isinstance(v, str):
        raise ImportFormatError(line, f"{key} must be a string or null")


def _validate_entity_list(ents: Any, field_name: str, line: int) -> None:
    if not isinstance(ents, list):
        raise ImportFormatError(line, f"{field_name} must be a list")
    for ent in ents:
        if not isinstance(ent, dict):
            raise ImportFormatError(line, "each entity must be an object")
        if not isinstance(ent.get("id"), str) or not ent["id"]:
            raise ImportFormatError(line, "entity id is required")
        if not isinstance(ent.get("name"), str) or not ent["name"]:
            raise ImportFormatError(line, f"entity {ent['id']!r} needs a name")
        if ent.get("type") not in ENTITY_TYPES:
            raise ImportFormatError(line, f"entity {ent['id']!r} has an invalid type")
        aliases = ent.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            raise ImportFormatError(line, f"entity {ent['id']!r} aliases must be a list of strings")
        if not isinstance(ent.get("description", ""), str):
            raise ImportFormatError(line, f"entity {ent['id']!r} description must be a string")
        if not isinstance(ent.get("source", "auto"), str) or not ent.get("source", "auto"):
            raise ImportFormatError(line, f"entity {ent['id']!r} has an invalid link source")
        if "entity_source" in ent and ent["entity_source"] not in ("manual", "auto"):
            raise ImportFormatError(line, f"entity {ent['id']!r} has an invalid entity_source")


_REL_KEYS = {
    "export_version",
    "record_type",
    "id",
    "source_entity",
    "relation",
    "target_entity",
    "memory_id",
    "valid_from",
    "valid_until",
    "weight",
    "created_at",
}


def _validate_relation_v2(rec: dict[str, Any], line: int) -> None:
    import math

    for key in rec:
        if key not in _REL_KEYS:
            raise ImportFormatError(line, f"unknown entity_relation key {key!r}")
    for key in ("source_entity", "relation", "target_entity"):
        if not isinstance(rec.get(key), str) or not str(rec[key]).strip():
            raise ImportFormatError(line, f"entity_relation {key} is required")
    if rec["source_entity"] == rec["target_entity"]:
        raise ImportFormatError(line, "entity_relation source_entity and target_entity must differ")
    try:
        normalize_relation(rec["relation"])
        validate_validity(rec.get("valid_from"), rec.get("valid_until"))
        if rec.get("created_at"):
            parse_created_at(rec["created_at"])
    except ValueError as exc:
        raise ImportFormatError(line, str(exc)) from exc
    if rec.get("memory_id") is not None and not isinstance(rec.get("memory_id"), str):
        raise ImportFormatError(line, "entity_relation memory_id must be a string or null")
    if "weight" in rec and rec["weight"] is not None:
        w = rec["weight"]
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)) or float(w) <= 0:
            raise ImportFormatError(line, "entity_relation weight must be a positive finite number")


def _validate_v2(rec: dict[str, Any], columns: set[str], line: int) -> None:
    if rec.get("record_type") == "entity_relation":
        _validate_relation_v2(rec, line)
        return
    for key in rec:
        if key not in columns and key not in _META_KEYS:
            raise ImportFormatError(line, f"unknown key {key!r}")
    if rec.get("record_type") == "entity":
        _validate_entity_list(rec.get("entities", []), "entities", line)
        return
    if "record_type" in rec and rec["record_type"] is not None:
        raise ImportFormatError(line, f"invalid record_type {rec['record_type']!r}")
    for key in _REQUIRED:
        if not isinstance(rec.get(key), str) or not rec[key]:
            raise ImportFormatError(line, f"{key} is required and must be a non-empty string")
    if rec["kind"] not in MEMORY_KINDS:
        raise ImportFormatError(line, f"invalid kind {rec['kind']!r}")
    try:
        require_bot(rec["source_bot"])
        parse_created_at(rec["created_at"])
    except ValueError as exc:
        raise ImportFormatError(line, str(exc)) from exc
    tags = rec.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ImportFormatError(line, "tags must be a list of strings")
    if "sensitivity" in rec and rec["sensitivity"] not in SENSITIVITIES:
        raise ImportFormatError(line, f"invalid sensitivity {rec['sensitivity']!r}")
    if isinstance(rec.get("provenance"), str):
        rec["provenance"] = normalize_provenance(rec["provenance"])
    if "provenance" in rec and rec["provenance"] not in PROVENANCES:
        raise ImportFormatError(line, f"invalid provenance {rec['provenance']!r}")
    if "note" in rec and rec["note"] not in (0, 1, True, False):
        raise ImportFormatError(line, "note must be 0 or 1")
    if "legal_hold" in rec and rec["legal_hold"] not in (0, 1, True, False):
        raise ImportFormatError(line, "legal_hold must be 0 or 1")
    if rec.get("event_date"):
        try:
            parse_iso_date(rec["event_date"])
        except Exception as exc:  # noqa: BLE001
            raise ImportFormatError(line, f"invalid event_date: {exc}") from exc
    for key in columns - _INT_COLUMNS - {"tags"}:
        if key in rec:
            _opt_str(rec, key, line)
    if rec.get("content_hash"):
        expected_hash = content_hash(rec["content"])
        if rec["content_hash"] != expected_hash:
            raise ImportFormatError(line, "content_hash does not match content")
    try:
        validate_validity(rec.get("valid_from"), rec.get("valid_until"))
    except ValueError as exc:
        raise ImportFormatError(line, str(exc)) from exc
    if "scope" in rec and rec["scope"] is None:
        raise ImportFormatError(line, "scope must be a string")
    scope_val = rec.get("scope", "shared")
    scope_key = rec.get("scope_key")
    expires_at = rec.get("expires_at")
    try:
        ws = WriteScope(scope_val, scope_key, expires_at)
        if ws.scope == "project":
            parse_project(ws.key)
        elif ws.scope == "session":
            parse_session(ws.key)
        elif ws.scope == "team":
            parse_team(ws.key)
        if expires_at:
            parse_created_at(expires_at)
    except (ScopeError, ValueError) as exc:
        raise ImportFormatError(line, str(exc)) from exc
    _validate_entity_list(rec.get("entities", []), "entities", line)
    if "orphan_entities" in rec:
        _validate_entity_list(rec["orphan_entities"], "orphan_entities", line)


def _validate_legacy(
    store: MemoryStore, rec: dict[str, Any], file_entity_ids: set[str], line: int
) -> None:
    for v11_key in ("legal_hold", "principal", "legal_hold_reason"):
        if v11_key in rec:
            raise ImportFormatError(
                line, f"{v11_key} requires export_version {EXPORT_VERSION}"
            )
    if not isinstance(rec.get("content"), str) or not rec["content"].strip():
        raise ImportFormatError(line, "content is required and must be a non-empty string")
    kind = "note" if rec.get("note") else rec.get("kind", "fact")
    if kind != "note" and kind not in MEMORY_KINDS:
        raise ImportFormatError(line, f"invalid kind {kind!r}")
    tags = rec.get("tags")
    if tags is not None and (not isinstance(tags, list) or not all(isinstance(t, str) for t in tags)):
        raise ImportFormatError(line, "tags must be a list of strings")
    for key in ("subject", "source_ref", "created_at", "id", "superseded_by", "event_date"):
        if rec.get(key) is not None and not isinstance(rec[key], str):
            raise ImportFormatError(line, f"{key} must be a string or null")
    try:
        require_bot(str(rec.get("source_bot", "import")))
        if isinstance(rec.get("provenance"), str):
            rec["provenance"] = normalize_provenance(rec["provenance"])
        prov = rec.get("provenance") or "imported"
        if prov not in PROVENANCES:
            raise ValueError(f"invalid provenance {prov!r}")
        if rec.get("sensitivity") is not None and rec["sensitivity"] not in SENSITIVITIES:
            raise ValueError(f"invalid sensitivity {rec['sensitivity']!r}")
        if rec.get("event_date"):
            parse_iso_date(rec["event_date"])
        if rec.get("created_at"):
            # The same check the store makes, so a bad value fails here with its line number.
            parse_created_at(rec["created_at"])
        ents = rec.get("entities")
        if ents is not None:
            if not isinstance(ents, list) or not all(isinstance(e, str) for e in ents):
                raise ValueError("entities must be a list of names")
            for ref in ents:
                if ref not in file_entity_ids and resolve_entity(store._conn, ref) is None:
                    raise ValueError(f"unknown entity {ref!r}")
        check_no_secrets(
            rec["content"], rec.get("subject"), " ".join(tags or [])
        )
        if rec.get("source_ref"):
            check_no_secrets(rec["source_ref"], cards=False)
    except ValueError as exc:
        raise ImportFormatError(line, str(exc)) from exc


def parse_and_validate(
    store: MemoryStore, lines: list[str] | Any
) -> list[tuple[int, dict[str, Any]]]:
    """Parse every non-blank line and validate it. Raises ImportFormatError on the first bad
    line. Nothing is written."""
    columns = set(_memory_columns(store))
    parsed: list[tuple[int, dict[str, Any]]] = []
    for n, raw in enumerate(lines, start=1):
        text = raw.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ImportFormatError(n, f"not valid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise ImportFormatError(n, "a line must be a JSON object")
        parsed.append((n, obj))
    file_entity_ids: set[str] = set()
    for _, obj in parsed:
        if obj.get("export_version") == EXPORT_VERSION:
            for key in ("entities", "orphan_entities"):
                if isinstance(obj.get(key), list):
                    for ent in obj[key]:
                        if isinstance(ent, dict) and isinstance(ent.get("id"), str):
                            file_entity_ids.add(ent["id"])
    seen_ids: dict[str, int] = {}
    for n, obj in parsed:
        version = obj.get("export_version")
        if version is None:
            _validate_legacy(store, obj, file_entity_ids, n)
        elif version == EXPORT_VERSION and not isinstance(version, bool):
            _validate_v2(obj, columns, n)
        else:
            raise ImportFormatError(n, f"unsupported export_version {version!r}")
        if obj.get("record_type") in ("entity", "entity_relation"):
            continue
        rid = obj.get("id")
        if isinstance(rid, str) and rid:
            if rid in seen_ids:
                raise ImportFormatError(n, f"duplicate id {rid!r} (first on line {seen_ids[rid]})")
            seen_ids[rid] = n
    # Supersede cycles among v2 lines.
    succ = {
        o["id"]: o.get("superseded_by")
        for _, o in parsed
        if o.get("export_version") == EXPORT_VERSION
        and o.get("record_type") not in ("entity", "entity_relation")
    }
    for start, nxt in succ.items():
        seen = {start}
        cur = nxt
        while cur and cur in succ:
            if cur in seen:
                raise ImportFormatError(seen_ids[start], "superseded_by forms a cycle")
            seen.add(cur)
            cur = succ[cur]
    return parsed


# ------------------------------------------------------------------ writing


def _tombstone(conn: sqlite3.Connection, memory_id: str, reason: str) -> bool:
    conn.execute(
        "UPDATE memories SET superseded_by = NULL WHERE id = ? AND legal_hold = 0",
        (memory_id,),
    )
    cur = conn.execute(
        "UPDATE memories SET "
        "forgotten_at = COALESCE(forgotten_at, ?), "
        "forget_reason = COALESCE(forget_reason, ?), "
        "forget_source_bot = COALESCE(forget_source_bot, source_bot), "
        "forget_source_bot_raw = COALESCE(forget_source_bot_raw, source_bot_raw, source_bot) "
        "WHERE id = ? AND legal_hold = 0",
        (utc_now_iso(), reason, memory_id),
    )
    return bool(cur.rowcount)


def _insert_entities(conn: sqlite3.Connection, ents: list[dict[str, Any]]) -> None:
    for ent in ents:
        conn.execute(
            "INSERT OR IGNORE INTO entities "
            "(id, name, type, aliases, description, created_at, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                ent["id"],
                ent["name"],
                ent["type"],
                json.dumps(ent.get("aliases", [])),
                ent.get("description", ""),
                ent.get("created_at") or utc_now_iso(),
                ent.get("entity_source", "manual"),
            ),
        )


def _insert_v2(
    store: MemoryStore,
    rec: dict[str, Any],
    superseded_by: str | None,
    *,
    vector: Any = None,
) -> None:
    """Verbatim insert of one validated v2 record. Caller holds the write transaction."""
    conn = store._conn
    values: dict[str, Any] = {k: v for k, v in rec.items() if k not in _META_KEYS}
    values["tags"] = json.dumps(rec.get("tags", []))
    values["note"] = int(rec.get("note") or 0)
    values["legal_hold"] = int(rec.get("legal_hold") or 0)
    values.setdefault("principal", None)
    values.setdefault("legal_hold_reason", None)
    values["content_hash"] = content_hash(rec["content"])
    values["superseded_by"] = superseded_by
    # Never trust a lower class than the text earns.
    haystack_tags = [*rec.get("tags", [])]
    if rec.get("source_ref"):
        haystack_tags.append(rec["source_ref"])
    auto = classify(rec["content"], rec.get("subject"), haystack_tags)
    recorded = rec.get("sensitivity") or "normal"
    if rank(auto) > rank(recorded):
        values["sensitivity"] = auto
        values["sensitivity_source"] = "auto"
    else:
        values["sensitivity"] = recorded
    names = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    conn.execute(f"INSERT INTO memories ({names}) VALUES ({marks})", tuple(values.values()))
    if vector is not None:
        store._store_vector(rec["id"], vector)
    ents = rec.get("entities", [])
    _insert_entities(conn, ents)
    for ent in ents:
        conn.execute(
            "INSERT OR IGNORE INTO memory_entities (memory_id, entity_id, source, created_at) "
            "VALUES (?, ?, ?, ?)",
            (
                rec["id"],
                ent["id"],
                ent.get("source", "auto"),
                ent.get("link_created_at") or utc_now_iso(),
            ),
        )


def _import_v2_in_tx(
    store: MemoryStore,
    rec: dict[str, Any],
    result: ImportResult,
    *,
    vector: Any = None,
) -> None:
    conn = store._conn
    if rec.get("orphan_entities"):
        _insert_entities(conn, rec["orphan_entities"])
    if rec.get("record_type") == "entity":
        _insert_entities(conn, rec.get("entities", []))
        return
    if conn.execute("SELECT 1 FROM memories WHERE id = ?", (rec["id"],)).fetchone():
        result.skipped_existing += 1
        return
    target = rec.get("superseded_by")
    dangling = bool(target) and not conn.execute(
        "SELECT 1 FROM memories WHERE id = ?", (target,)
    ).fetchone()
    _insert_v2(store, rec, None if dangling else target, vector=vector)
    if dangling:
        if _tombstone(conn, rec["id"], "import: the row that superseded this one is missing"):
            result.tombstoned += 1
    result.imported += 1
    result.ids.append(rec["id"])


def _legacy_kwargs(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": str(rec["content"]),
        "kind": "note" if rec.get("note") else str(rec.get("kind", "fact")),
        "source_bot": str(rec.get("source_bot", "import")),
        "tags": rec.get("tags"),
        "subject": rec.get("subject"),
        "created_at": rec.get("created_at"),
        "provenance": rec.get("provenance") or "imported",
        "source_ref": rec.get("source_ref"),
        "event_date": rec.get("event_date"),
        "sensitivity": rec.get("sensitivity"),
        "entities": rec.get("entities") or None,
        "enforce": False,
    }


def _precompute_v2_vectors(
    store: MemoryStore, records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Embed new v2 records before opening BEGIN IMMEDIATE."""
    if not store.embeddings.enabled:
        return {}
    mem_recs = [r for r in records if r.get("record_type") != "entity"]
    if not mem_recs:
        return {}
    existing: set[str] = set()
    ids = [r["id"] for r in mem_recs]
    with store._read_scope():
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            marks = ",".join("?" * len(chunk))
            existing.update(
                row[0]
                for row in store._conn.execute(
                    f"SELECT id FROM memories WHERE id IN ({marks})", chunk
                )
            )
    vectors: dict[str, Any] = {}
    for rec in mem_recs:
        if rec["id"] in existing:
            continue
        vec = store._embed_foreground(rec["content"])
        if vec is not None:
            vectors[rec["id"]] = vec
    return vectors


def import_record(store: MemoryStore, obj: dict[str, Any]) -> str | None:
    """Import one record. Returns the stored id, or None when a v2 id already exists."""
    if not isinstance(obj, dict):
        raise ImportFormatError(1, "a line must be a JSON object")
    version = obj.get("export_version")
    if version is None:
        _validate_legacy(store, obj, set(), 1)
        return store.remember_detailed(**_legacy_kwargs(obj))["id"]
    parsed = parse_and_validate(store, [json.dumps(obj)])
    rec = parsed[0][1]
    vectors = _precompute_v2_vectors(store, [rec])
    result = ImportResult()
    with store._write_transaction():
        _import_v2_in_tx(store, rec, result, vector=vectors.get(rec.get("id", "")))
    return result.ids[0] if result.ids else None


def import_lines(store: MemoryStore, lines: Any) -> ImportResult:
    """Validate every line, then import all of them in one transaction.

    Raises ImportFormatError (with the line number) before any write when a line is bad.
    """
    parsed = parse_and_validate(store, list(lines))
    result = ImportResult()
    v2_entities = [
        o for _, o in parsed if o.get("export_version") == EXPORT_VERSION and o.get("record_type") == "entity"
    ]
    v2_relations = [
        o
        for _, o in parsed
        if o.get("export_version") == EXPORT_VERSION and o.get("record_type") == "entity_relation"
    ]
    v2 = [
        o
        for _, o in parsed
        if o.get("export_version") == EXPORT_VERSION
        and o.get("record_type") not in ("entity", "entity_relation")
    ]
    legacy = [o for _, o in parsed if o.get("export_version") is None]
    vectors = _precompute_v2_vectors(store, v2)
    with store._write_transaction():
        for erec in v2_entities:
            _import_v2_in_tx(store, erec, result)
        for rec in _order_for_supersede(v2):
            _import_v2_in_tx(store, rec, result, vector=vectors.get(rec["id"]))
        for rrec in v2_relations:
            conn = store._conn
            src_e = str(rrec["source_entity"])
            tgt_e = str(rrec["target_entity"])
            mid = rrec.get("memory_id")
            if (
                conn.execute("SELECT 1 FROM entities WHERE id = ?", (src_e,)).fetchone() is None
                or conn.execute("SELECT 1 FROM entities WHERE id = ?", (tgt_e,)).fetchone() is None
            ):
                continue
            if mid is not None and conn.execute("SELECT 1 FROM memories WHERE id = ?", (str(mid),)).fetchone() is None:
                continue
            _insert_sqlite_relation(
                conn,
                src_e,
                str(rrec["relation"]),
                tgt_e,
                memory_id=str(mid) if mid is not None else None,
                valid_from=rrec.get("valid_from"),
                valid_until=rrec.get("valid_until"),
                weight=float(rrec.get("weight") if rrec.get("weight") is not None else 1.0),
                created_at=rrec.get("created_at"),
            )
        id_map: dict[str, str] = {}
        created: set[str] = set()
        for rec in legacy:
            out = store.remember_detailed(**_legacy_kwargs(rec))
            result.legacy += 1
            if out["duplicate"]:
                result.skipped_existing += 1
            else:
                result.imported += 1
                result.ids.append(out["id"])
                created.add(out["id"])
            if rec.get("id"):
                id_map[rec["id"]] = out["id"]
        conn = store._conn
        for rec in legacy:
            old_target = rec.get("superseded_by")
            if not old_target or not rec.get("id"):
                continue
            new_id = id_map[rec["id"]]
            if new_id not in created:
                continue  # an existing row matched; leave its state alone
            new_target = id_map.get(old_target)
            if new_target is None:
                if _tombstone(conn, new_id, "import: the row that superseded this one is missing"):
                    result.tombstoned += 1
            elif new_target != new_id:
                conn.execute(
                    "UPDATE memories SET superseded_by = ? WHERE id = ?", (new_target, new_id)
                )
        # A fix-up chain must not loop back on itself.
        for new_id in created:
            seen = {new_id}
            cur = conn.execute(
                "SELECT superseded_by FROM memories WHERE id = ?", (new_id,)
            ).fetchone()[0]
            while cur:
                if cur in seen:
                    raise ValueError("legacy import produced a supersede cycle")
                seen.add(cur)
                row = conn.execute(
                    "SELECT superseded_by FROM memories WHERE id = ?", (cur,)
                ).fetchone()
                cur = row[0] if row else None
    return result
