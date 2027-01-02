"""Bi-temporal validity windows and visibility-gated entity relation graph (schema v12)."""

from __future__ import annotations

import math
import re
import sqlite3
import uuid
from collections import deque
from collections.abc import Sequence
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Any

from recallkeeper_mcp.dates import parse_iso_date
from recallkeeper_mcp.entities import EntityMatcher, resolve_entity, slugify
from recallkeeper_mcp.scopes import row_get
from recallkeeper_mcp.store_locks import _read_locked, utc_now_iso

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

_REL_RE = re.compile(r"^[a-z0-9_]{1,40}$")
_HOP_WEIGHTS: dict[int, float] = {1: 1.0, 2: 0.45, 3: 0.20}
_RELATION_PHRASES: tuple[str, ...] = (
    "depends on",
    "integrates with",
    "deployed on",
    "reports to",
    "part of",
    "replaces",
    "blocks",
    "calls",
    "owns",
    "uses",
)
_PHRASE_ALTS = "|".join(re.escape(p) for p in _RELATION_PHRASES)
_SENTENCE_SPLIT_RE = re.compile(r"[.;\n]+")


def _today_iso() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def normalize_as_of(as_of: str | date | None) -> str | None:
    """Normalize an as-of date/datetime string or date object to YYYY-MM-DD."""
    if as_of is None:
        return None
    if isinstance(as_of, datetime):
        return as_of.date().isoformat()
    if isinstance(as_of, date):
        return as_of.isoformat()
    raw = as_of.strip()
    if not raw:
        return None
    if "T" in raw or "t" in raw or " " in raw:
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).date().isoformat()
        except ValueError as exc:
            raise ValueError(f"Invalid as_of date {as_of!r}: expected YYYY-MM-DD or ISO datetime") from exc
    return parse_iso_date(raw)


def _normalize_bound(value: str | date | None, label: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    raw = value.strip()
    if not raw:
        return None
    if "T" in raw or "t" in raw or " " in raw:
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).isoformat()
        except ValueError as exc:
            raise ValueError(f"Invalid {label} {value!r}: expected YYYY-MM-DD or ISO datetime") from exc
    return parse_iso_date(raw)


def validate_validity(
    valid_from: str | date | None, valid_until: str | date | None
) -> tuple[str | None, str | None]:
    """Validate and normalize (valid_from, valid_until), enforcing valid_from <= valid_until."""
    vf = _normalize_bound(valid_from, "valid_from")
    vu = _normalize_bound(valid_until, "valid_until")
    if vf is not None and vu is not None and vf[:10] > vu[:10]:
        raise ValueError(f"valid_from ({vf}) must not be after valid_until ({vu})")
    return vf, vu


def extract_validity_from_tags(tags: Sequence[str]) -> tuple[str | None, str | None]:
    """Parse valid-from:<date> and valid-until:<date> tags and validate valid_from <= valid_until."""
    vf: str | None = None
    vu: str | None = None
    for raw in tags:
        text = str(raw).strip()
        low = text.lower()
        if low.startswith("valid-from:") and vf is None:
            vf = _normalize_bound(text.split(":", 1)[1], "valid-from tag")
        elif low.startswith("valid-until:") and vu is None:
            vu = _normalize_bound(text.split(":", 1)[1], "valid-until tag")
    if vf is not None and vu is not None and vf[:10] > vu[:10]:
        raise ValueError(f"valid_from ({vf}) must not be after valid_until ({vu})")
    return vf, vu


def is_valid_at(
    valid_from: str | None, valid_until: str | None, as_of_day: str
) -> bool:
    """Whether a [valid_from, valid_until] interval covers as_of_day (YYYY-MM-DD)."""
    day = as_of_day.strip()[:10]
    if valid_from and valid_from.strip()[:10] > day:
        return False
    if valid_until and day > valid_until.strip()[:10]:
        return False
    return True


def is_currently_expired_validity(valid_until: str | None, today_iso: str) -> bool:
    """Whether valid_until is strictly before today_iso (YYYY-MM-DD)."""
    if not valid_until:
        return False
    return valid_until.strip()[:10] < today_iso.strip()[:10]


def normalize_relation(rel: str) -> str:
    """Normalize a relation predicate to lowercase [a-z0-9_]{1,40}."""
    norm = re.sub(r"[\s\-]+", "_", (rel or "").strip().lower()).strip("_")
    if not _REL_RE.fullmatch(norm):
        raise ValueError(
            f"Invalid relation {rel!r}: expected 1-40 lowercase alphanumeric or underscore chars"
        )
    return norm


def _resolve_ref_from_matcher(
    ref: str,
    known_ids: set[str],
    entity_matcher: EntityMatcher | None,
) -> str | None:
    cleaned = ref.strip()
    if not cleaned:
        return None
    slug = slugify(cleaned)
    if slug in known_ids:
        return slug
    if entity_matcher is not None:
        hits = entity_matcher.match(cleaned)
        if len(hits) == 1:
            return hits[0]
    return None


def extract_relations_for_memory(
    content: str,
    tags: Sequence[str],
    linked_entity_ids: Sequence[str],
    entity_matcher: EntityMatcher | None = None,
) -> list[tuple[str, str, str]]:
    """Extract deterministic (source_entity, relation, target_entity) triples for a memory."""
    linked = list(dict.fromkeys(str(e) for e in linked_entity_ids if e))
    known_ids = set(linked)
    if entity_matcher is not None:
        known_ids.update(eid for eid, _pat in getattr(entity_matcher, "_patterns", ()))
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(src: str, pred: str, tgt: str) -> None:
        if not src or not tgt or src == tgt:
            return
        triple = (src, pred, tgt)
        if triple not in seen:
            seen.add(triple)
            out.append(triple)

    for raw_tag in tags:
        tag = str(raw_tag).strip()
        if not tag.lower().startswith("rel:"):
            continue
        parts = [p.strip() for p in tag.split(":")]
        if len(parts) == 3:
            try:
                pred = normalize_relation(parts[1])
            except ValueError:
                continue
            tgt_id = _resolve_ref_from_matcher(parts[2], known_ids, entity_matcher)
            if tgt_id is None:
                continue
            for src_id in linked:
                _add(src_id, pred, tgt_id)
        elif len(parts) == 4:
            src_id = _resolve_ref_from_matcher(parts[1], known_ids, entity_matcher)
            tgt_id = _resolve_ref_from_matcher(parts[3], known_ids, entity_matcher)
            if src_id is None or tgt_id is None:
                continue
            try:
                pred = normalize_relation(parts[2])
            except ValueError:
                continue
            _add(src_id, pred, tgt_id)

    if len(linked) >= 2 and entity_matcher is not None and content:
        linked_set = set(linked)
        patterns = [
            (eid, pat)
            for eid, pat in getattr(entity_matcher, "_patterns", ())
            if eid in linked_set
        ]
        if len(patterns) >= 2:
            norm_pat_re = re.compile(rf"^\s+(?:{_PHRASE_ALTS})\s+(?:(?:the|a|an)\s+)?", re.IGNORECASE)
            phrase_only_re = re.compile(rf"({_PHRASE_ALTS})", re.IGNORECASE)
            for sentence in _SENTENCE_SPLIT_RE.split(content):
                norm_s = re.sub(r"[\s_\-]+", " ", sentence.lower()).strip()
                if not norm_s:
                    continue
                mentions: list[tuple[int, int, str]] = []
                for eid, pat in patterns:
                    for m in pat.finditer(norm_s):
                        mentions.append((m.start(), m.end(), eid))
                mentions.sort()
                for i in range(len(mentions) - 1):
                    _s1, e1, id1 = mentions[i]
                    for j in range(i + 1, len(mentions)):
                        s2, _e2, id2 = mentions[j]
                        if s2 < e1 or id1 == id2:
                            continue
                        between = norm_s[e1:s2]
                        if norm_pat_re.fullmatch(between):
                            pm = phrase_only_re.search(between)
                            if pm:
                                _add(id1, normalize_relation(pm.group(1)), id2)
                            break
    return out


def _hop_weight(hop: int) -> float:
    return _HOP_WEIGHTS.get(hop, 0.20 * (0.45 ** max(0, hop - 3)))


def _insert_sqlite_relation(
    conn: sqlite3.Connection,
    source_entity: str,
    relation: str,
    target_entity: str,
    *,
    memory_id: str | None = None,
    valid_from: str | None = None,
    valid_until: str | None = None,
    weight: float = 1.0,
    created_at: str | None = None,
) -> str:
    vf, vu = validate_validity(valid_from, valid_until)
    rel = normalize_relation(relation)
    w = float(weight)
    if not math.isfinite(w) or w <= 0.0:
        raise ValueError(f"weight must be a positive finite number, got {weight!r}")
    stamp = created_at or utc_now_iso()
    if memory_id is None:
        existing = conn.execute(
            "SELECT id FROM entity_relations "
            "WHERE source_entity = ? AND relation = ? AND target_entity = ? AND memory_id IS NULL "
            "LIMIT 1",
            (source_entity, rel, target_entity),
        ).fetchone()
        if existing is not None:
            conn.execute(
                "UPDATE entity_relations SET valid_from = COALESCE(?, valid_from), "
                "valid_until = COALESCE(?, valid_until), weight = ? WHERE id = ?",
                (vf, vu, w, str(existing[0])),
            )
            return str(existing[0])
    else:
        existing = conn.execute(
            "SELECT id FROM entity_relations "
            "WHERE source_entity = ? AND relation = ? AND target_entity = ? AND memory_id = ? "
            "LIMIT 1",
            (source_entity, rel, target_entity, memory_id),
        ).fetchone()
        if existing is not None:
            return str(existing[0])
    edge_id = str(uuid.uuid4())
    conn.execute(
        "INSERT OR IGNORE INTO entity_relations ("
        "id, source_entity, relation, target_entity, memory_id, valid_from, valid_until, weight, created_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (edge_id, source_entity, rel, target_entity, memory_id, vf, vu, w, stamp),
    )
    return edge_id


def _record_memory_relations_in_tx(
    conn: sqlite3.Connection,
    memory_id: str,
    content: str,
    tags: Sequence[str],
    linked_entity_ids: Sequence[str],
    matcher: EntityMatcher,
    *,
    valid_from: str | None,
    valid_until: str | None,
    created_at: str,
) -> list[str]:
    triples = extract_relations_for_memory(content, tags, linked_entity_ids, matcher)
    edge_ids: list[str] = []
    for src, pred, tgt in triples:
        edge_ids.append(
            _insert_sqlite_relation(
                conn,
                src,
                pred,
                tgt,
                memory_id=memory_id,
                valid_from=valid_from,
                valid_until=valid_until,
                created_at=created_at,
            )
        )
    return edge_ids


def _memory_alive_and_valid_sqlite(
    conn: sqlite3.Connection,
    mem_row: sqlite3.Row,
    *,
    as_of_day: str | None,
    today_iso: str,
) -> bool:
    if row_get(mem_row, "forgotten_at") is not None:
        return False
    if row_get(mem_row, "hidden_by") is not None:
        return False
    vf = row_get(mem_row, "valid_from")
    vu = row_get(mem_row, "valid_until")
    sup = row_get(mem_row, "superseded_by")
    if as_of_day is None:
        if sup is not None:
            return False
        return not is_currently_expired_validity(vu, today_iso)
    created = str(row_get(mem_row, "created_at") or "")
    if created[:10] > as_of_day:
        return False
    if sup is not None:
        succ = conn.execute(
            "SELECT created_at FROM memories WHERE id = ?", (str(sup),)
        ).fetchone()
        if succ is None or str(succ["created_at"])[:10] <= as_of_day:
            return False
    return is_valid_at(vf, vu, as_of_day)


class StoreGraphMixin:
    """SQLite mixin providing bi-temporal validity-aware, visibility-gated entity graph queries."""

    _conn: sqlite3.Connection

    if TYPE_CHECKING:
        def _can_view(self, row: Any, viewer: str | None, client_id: str) -> bool: ...
        def _can_view_entity(self, entity_id: str, viewer: str | None, client_id: str) -> bool: ...
        def _hold_write_lock(self) -> AbstractContextManager[None]: ...
        def _write_transaction(
            self, *, touches_memories: bool = True
        ) -> AbstractContextManager[None]: ...

    def _resolve_visible_entity_id(
        self, ref: str, viewer: str | None, client_id: str
    ) -> str | None:
        row = resolve_entity(self._conn, ref)
        if row is None:
            return None
        eid = str(row["id"])
        return eid if self._can_view_entity(eid, viewer, client_id) else None

    def _relation_visible(
        self,
        edge: sqlite3.Row,
        *,
        as_of_day: str | None,
        today_iso: str,
        viewer: str | None,
        client_id: str,
    ) -> bool:
        mid = row_get(edge, "memory_id")
        evf = row_get(edge, "valid_from")
        evu = row_get(edge, "valid_until")
        if mid is not None:
            mem = self._conn.execute(
                "SELECT * FROM memories WHERE id = ?", (str(mid),)
            ).fetchone()
            if mem is None or not self._can_view(mem, viewer, client_id):
                return False
            if not _memory_alive_and_valid_sqlite(
                self._conn, mem, as_of_day=as_of_day, today_iso=today_iso
            ):
                return False
            if as_of_day is None:
                return not is_currently_expired_validity(evu, today_iso)
            return is_valid_at(evf, evu, as_of_day)
        src = str(edge["source_entity"])
        tgt = str(edge["target_entity"])
        if not (
            self._can_view_entity(src, viewer, client_id)
            and self._can_view_entity(tgt, viewer, client_id)
        ):
            return False
        if as_of_day is None:
            return not is_currently_expired_validity(evu, today_iso)
        if str(row_get(edge, "created_at") or "")[:10] > as_of_day:
            return False
        return is_valid_at(evf, evu, as_of_day)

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
    ) -> str:
        rel = normalize_relation(relation)
        vf, vu = validate_validity(valid_from, valid_until)
        with self._hold_write_lock():
            with self._write_transaction():
                src_id = self._resolve_visible_entity_id(source_entity, viewer, client_id)
                if src_id is None:
                    raise ValueError(f"Unknown entity {source_entity!r}")
                tgt_id = self._resolve_visible_entity_id(target_entity, viewer, client_id)
                if tgt_id is None:
                    raise ValueError(f"Unknown entity {target_entity!r}")
                if src_id == tgt_id:
                    raise ValueError("source_entity and target_entity must differ")
                if memory_id is not None:
                    mem = self._conn.execute(
                        "SELECT * FROM memories WHERE id = ?", (str(memory_id),)
                    ).fetchone()
                    if mem is None or not self._can_view(mem, viewer, client_id):
                        raise ValueError(f"Memory not found: {memory_id}")
                return _insert_sqlite_relation(
                    self._conn,
                    src_id,
                    rel,
                    tgt_id,
                    memory_id=memory_id,
                    valid_from=vf,
                    valid_until=vu,
                    weight=weight,
                    created_at=created_at,
                )

    @_read_locked
    def entity_neighbors(
        self,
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
        start = self._resolve_visible_entity_id(entity_ref, viewer, client_id)
        if start is None:
            return []
        visited: set[str] = {start}
        seen_edges: set[str] = set()
        queue: deque[tuple[str, int]] = deque([(start, 0)])
        results: list[dict[str, Any]] = []
        while queue:
            cur, depth = queue.popleft()
            if depth >= max_hops:
                continue
            edges = self._conn.execute(
                "SELECT * FROM entity_relations "
                "WHERE source_entity = ? OR target_entity = ? "
                "ORDER BY created_at, id",
                (cur, cur),
            ).fetchall()
            for edge in edges:
                edge_id = str(edge["id"])
                if edge_id in seen_edges:
                    continue
                if not self._relation_visible(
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
                if src == cur:
                    nbr, direction = tgt, "outgoing"
                else:
                    nbr, direction = src, "incoming"
                next_hop = depth + 1
                results.append(
                    {
                        "entity": nbr,
                        "relation": str(edge["relation"]),
                        "direction": direction,
                        "from": cur,
                        "hop": next_hop,
                        "weight": round(_hop_weight(next_hop) * float(edge["weight"]), 4),
                        "memory_id": row_get(edge, "memory_id"),
                        "valid_from": row_get(edge, "valid_from"),
                        "valid_until": row_get(edge, "valid_until"),
                    }
                )
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, next_hop))
        return results

    @_read_locked
    def graph_candidate_memory_ids(
        self,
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
        seeds: list[str] = []
        for ref in seed_entities:
            eid = self._resolve_visible_entity_id(str(ref), viewer, client_id)
            if eid is not None and eid not in seeds:
                seeds.append(eid)
        if not seeds:
            return {}
        visited_depth: dict[str, int] = {s: 0 for s in seeds}
        seen_edges: set[str] = set()
        queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
        scores: dict[str, float] = {}
        while queue:
            cur, depth = queue.popleft()
            if depth >= max_hops:
                continue
            edges = self._conn.execute(
                "SELECT * FROM entity_relations "
                "WHERE source_entity = ? OR target_entity = ? "
                "ORDER BY created_at, id",
                (cur, cur),
            ).fetchall()
            for edge in edges:
                edge_id = str(edge["id"])
                if edge_id in seen_edges:
                    continue
                if not self._relation_visible(
                    edge,
                    as_of_day=as_of_day,
                    today_iso=today_iso,
                    viewer=viewer,
                    client_id=client_id,
                ):
                    continue
                seen_edges.add(edge_id)
                next_hop = depth + 1
                w = round(_hop_weight(next_hop) * float(edge["weight"]), 4)
                mid = row_get(edge, "memory_id")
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
                    # Include visible memories directly linked to reached neighbor entities.
                    linked_rows = self._conn.execute(
                        "SELECT m.* FROM memories m "
                        "JOIN memory_entities me ON me.memory_id = m.id "
                        "WHERE me.entity_id = ?",
                        (nbr,),
                    ).fetchall()
                    hw = _hop_weight(next_hop)
                    for mr in linked_rows:
                        if not self._can_view(mr, viewer, client_id):
                            continue
                        if not _memory_alive_and_valid_sqlite(
                            self._conn, mr, as_of_day=as_of_day, today_iso=today_iso
                        ):
                            continue
                        lm = str(mr["id"])
                        if hw > scores.get(lm, 0.0):
                            scores[lm] = hw
        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]
        return dict(ordered)
