"""Tests for v1.2.0 Wave 2B: migration v12, bi-temporal validity, entity graph, JSONL v2, and Postgres parity."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.entities import EntityMatcher
from recallkeeper_mcp.entity_graph import (
    extract_relations_for_memory,
    extract_validity_from_tags,
    is_currently_expired_validity,
    is_valid_at,
    normalize_relation,
)
from recallkeeper_mcp.jsonl_io import ImportFormatError, export_lines, import_lines
from recallkeeper_mcp.migrations import (
    M12_COLUMNS,
    applied_versions,
    apply_migrations,
    rollback_migration,
)
from recallkeeper_mcp.postgres_backend import PostgresMemoryStore, postgres_schema_sql
from recallkeeper_mcp.scopes import WriteScope, call_scope
from recallkeeper_mcp.store import MemoryStore


def _off_emb() -> EmbeddingService:
    return EmbeddingService(model_name="off", enabled=False, provider="disabled")


class _Emb3(EmbeddingService):
    dimension: int = 3

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [np.array([0.2, 0.4, 0.8], dtype=np.float32) for _ in texts]


def test_migration_v12_upgrade_and_rollback(tmp_path: Path) -> None:
    db = tmp_path / "m12.db"
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(
        "CREATE TABLE memories ("
        "id TEXT PRIMARY KEY, content TEXT NOT NULL, kind TEXT NOT NULL, "
        "source_bot TEXT NOT NULL, source_bot_raw TEXT, subject TEXT, "
        "tags TEXT NOT NULL DEFAULT '[]', content_hash TEXT NOT NULL, "
        "created_at TEXT NOT NULL, superseded_by TEXT REFERENCES memories(id), "
        "forgotten_at TEXT, forget_reason TEXT, forget_source_bot TEXT, "
        "forget_source_bot_raw TEXT)"
    )
    conn.commit()
    try:
        versions = apply_migrations(conn, db)
        assert 12 in versions
        assert applied_versions(conn)[-1] == 12
        cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)")}
        for col, _ddl in M12_COLUMNS:
            assert col in cols
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='entity_relations'"
        ).fetchone()
        assert tbl is not None

        # Roll back v12 -> exact v11 schema (columns, table, indexes gone).
        rollback_migration(conn, 12)
        assert applied_versions(conn)[-1] == 11
        cols_after = {r[1] for r in conn.execute("PRAGMA table_info(memories)")}
        for col, _ddl in M12_COLUMNS:
            assert col not in cols_after
        assert (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='entity_relations'"
            ).fetchone()
            is None
        )
        # Re-apply v12 cleanly.
        assert apply_migrations(conn, db) == [12]
        assert applied_versions(conn)[-1] == 12
    finally:
        conn.close()


def test_validity_helpers_and_relation_extraction() -> None:
    vf, vu = extract_validity_from_tags(["valid-from:2025-01-10", "valid-until:2025-06-30"])
    assert (vf, vu) == ("2025-01-10", "2025-06-30")
    assert is_valid_at(vf, vu, "2025-01-10") is True
    assert is_valid_at(vf, vu, "2025-03-01") is True
    assert is_valid_at(vf, vu, "2025-06-30") is True
    assert is_valid_at(vf, vu, "2025-01-09") is False
    assert is_valid_at(vf, vu, "2025-07-01") is False
    assert is_currently_expired_validity("2025-06-30", "2025-07-01") is True
    assert is_currently_expired_validity("2025-06-30", "2025-06-30") is False
    assert is_currently_expired_validity(None, "2025-07-01") is False

    with pytest.raises(ValueError, match="valid_from"):
        extract_validity_from_tags(["valid-from:2026-02-01", "valid-until:2026-01-01"])
    with pytest.raises(ValueError, match="Invalid relation"):
        normalize_relation("bad!rel!!")

    matcher = EntityMatcher.from_rows(
        [
            ("svc-a", "Service A", ["svc a"]),
            ("svc-b", "Service B", ["svc b"]),
            ("svc-c", "Service C", ["svc c"]),
        ]
    )
    triples = extract_relations_for_memory(
        "Service A depends on Service B. Service B deployed on Service C.",
        ["rel:calls:svc-c", "rel:svc-a:owns:svc-b"],
        ["svc-a", "svc-b"],
        matcher,
    )
    assert ("svc-a", "calls", "svc-c") in triples
    assert ("svc-b", "calls", "svc-c") in triples
    assert ("svc-a", "owns", "svc-b") in triples
    assert ("svc-a", "depends_on", "svc-b") in triples
    assert ("svc-b", "deployed_on", "svc-c") not in triples  # svc-c not in linked_entity_ids


def test_sqlite_bitemporal_graph_bfs_and_non_oracle_isolation(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "graph.db", _off_emb())
    limited = ClientPolicy(
        client_id="alpha-only",
        allowed_bots=frozenset({"claude-code"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
        projects=frozenset({"alpha"}),
        teams=frozenset({"eng"}),
    )
    install_policies({"fleet": FLEET_DEFAULT, "alpha-only": limited})
    try:
        ea = store.add_entity("Gateway", "thing")["id"]
        eb = store.add_entity("Auth API", "thing")["id"]
        ec = store.add_entity("Token DB", "thing")["id"]
        esec = store.add_entity("Secret Vault", "org")["id"]

        # Valid-from / valid-until tag validation & exposure only when non-null.
        with pytest.raises(ValueError, match="valid_from"):
            store.remember_detailed(
                "Bad range",
                "fact",
                "claude-code",
                tags=["valid-from:2026-05-01", "valid-until:2026-01-01"],
            )
        plain = store.remember_detailed("Plain note", "fact", "claude-code")
        assert "valid_from" not in plain and "valid_until" not in plain

        m1 = store.remember_detailed(
            "Gateway depends on Auth API.",
            "fact",
            "claude-code",
            entities=[ea, eb],
            tags=["valid-from:2025-01-01", "valid-until:2027-12-31"],
            write_scope=WriteScope("project", "alpha"),
            created_at="2025-01-01T00:00:00+00:00",
        )
        assert m1["valid_from"] == "2025-01-01" and m1["valid_until"] == "2027-12-31"
        m2 = store.remember_detailed(
            "Auth API uses Token DB.",
            "fact",
            "claude-code",
            entities=[eb, ec],
            write_scope=WriteScope("project", "alpha"),
            created_at="2025-01-02T00:00:00+00:00",
        )
        m3_token = store.remember_detailed(
            "Token DB rotates keys weekly.",
            "fact",
            "claude-code",
            entities=[ec],
            write_scope=WriteScope("project", "alpha"),
            created_at="2025-01-03T00:00:00+00:00",
        )

        # Duplicate guard for memory_id IS NULL edges (separate pair so ec stays strictly 2 hops from ea).
        ex = store.add_entity("Edge X", "thing")["id"]
        ey = store.add_entity("Edge Y", "thing")["id"]
        e_null_1 = store.add_entity_relation(ex, "uses", ey, valid_from="2025-01-01")
        e_null_2 = store.add_entity_relation(ex, "uses", ey, valid_from="2025-01-01")
        assert e_null_1 == e_null_2
        assert (
            store._conn.execute(
                "SELECT COUNT(*) FROM entity_relations WHERE memory_id IS NULL"
            ).fetchone()[0]
            == 1
        )

        # Restricted edges that alpha-only must NEVER discover (private, beta, team-other, medical).
        m_priv = store.remember_detailed(
            "Gateway depends on Secret Vault privately.",
            "fact",
            "robin",
            entities=[ea, esec],
            write_scope=WriteScope("private", None),
        )["id"]
        m_beta = store.remember_detailed(
            "Gateway calls Secret Vault in beta.",
            "fact",
            "robin",
            entities=[ea, esec],
            write_scope=WriteScope("project", "beta"),
        )["id"]
        m_med = store.remember_detailed(
            "Gateway blocks Secret Vault medical record.",
            "fact",
            "robin",
            entities=[ea, esec],
            sensitivity="medical",
        )["id"]

        # Fleet sees secret links; alpha-only inside project alpha sees ONLY alpha project links.
        fleet_nbrs = store.entity_neighbors(ea, hops=2, viewer="robin", client_id="fleet")
        assert any(n["entity"] == esec for n in fleet_nbrs)
        with call_scope(project="alpha"):
            lim_nbrs = store.entity_neighbors(ea, hops=2, viewer="claude-code", client_id="alpha-only")
            assert not any(n["entity"] == esec for n in lim_nbrs)
            assert any(n["entity"] == eb and n["hop"] == 1 and n["weight"] == 1.0 for n in lim_nbrs)
            assert any(n["entity"] == ec and n["hop"] == 2 and n["weight"] == 0.45 for n in lim_nbrs)

            cands = store.graph_candidate_memory_ids([ea], hops=2, viewer="claude-code", client_id="alpha-only")
            assert cands[m1["id"]] == 1.0
            assert cands[m2["id"]] == 1.0  # linked directly to 1-hop neighbor eb
            assert cands[m3_token["id"]] == 0.45  # linked only to 2-hop neighbor ec
            assert m_priv not in cands and m_beta not in cands and m_med not in cands

            # Hidden/unknown entity returns empty list (no oracle).
            assert store.entity_neighbors(esec, viewer="claude-code", client_id="alpha-only") == []

        # Supersede + as_of recovers old edge on earlier date and hides after superseding date.
        m1_new = store.supersede_detailed(
            m1["id"],
            "Gateway integrates with Auth API v2.",
            "claude-code",
        )
        # Force deterministic timestamps: old created 2025-01-01, new created 2025-06-01.
        store._conn.execute(
            "UPDATE memories SET created_at = '2025-06-01T00:00:00+00:00' WHERE id = ?",
            (m1_new["id"],),
        )
        store._conn.commit()
        old_nbrs = store.entity_neighbors(ea, hops=1, as_of="2025-03-01", viewer="robin")
        assert any(n["relation"] == "depends_on" and n["memory_id"] == m1["id"] for n in old_nbrs)
        cur_nbrs = store.entity_neighbors(ea, hops=1, as_of="2025-07-01", viewer="robin")
        assert not any(n["memory_id"] == m1["id"] for n in cur_nbrs)
        assert any(n["relation"] == "integrates_with" and n["memory_id"] == m1_new["id"] for n in cur_nbrs)

        # JSONL v2 export/import round-trip preserves valid_from/valid_until and entity_relations.
        lines = export_lines(store)
        rel_objs = [
            json.loads(line)
            for line in lines
            if json.loads(line).get("record_type") == "entity_relation"
        ]
        assert rel_objs
        store2 = MemoryStore(tmp_path / "graph_copy.db", _off_emb())
        try:
            imp = import_lines(store2, lines)
            assert imp.imported >= 4
            assert (
                store2._conn.execute("SELECT COUNT(*) FROM entity_relations").fetchone()[0]
                == store._conn.execute("SELECT COUNT(*) FROM entity_relations").fetchone()[0]
            )
            # Backward compat: loading old v2 memory record without valid_from/valid_until works.
            old_v2 = {
                "export_version": 2,
                "id": "legacy-v2-id-1",
                "content": "Old v2 fact without temporal columns",
                "kind": "fact",
                "source_bot": "claude-code",
                "created_at": "2024-01-01T00:00:00+00:00",
                "tags": [],
                "note": 0,
                "scope": "shared",
                "entities": [],
            }
            assert import_lines(store2, [json.dumps(old_v2)]).imported == 1
            # Invalid validity interval rejected on import.
            bad_v2 = dict(old_v2, id="bad-v2-id", valid_from="2026-05-01", valid_until="2026-01-01")
            with pytest.raises(ImportFormatError):
                import_lines(store2, [json.dumps(bad_v2)])
        finally:
            store2.close()

        # hard_purge_detailed and purge_subject explicitly delete entity_relations.
        assert store.hard_purge_detailed(m1_new["id"])["purged"] is True
        assert (
            store._conn.execute(
                "SELECT COUNT(*) FROM entity_relations WHERE memory_id = ?", (m1_new["id"],)
            ).fetchone()[0]
            == 0
        )
        m_prin = store.remember_detailed(
            "Gateway uses Auth API for alice.",
            "fact",
            "claude-code",
            entities=[ea, eb],
            principal="alice",
        )["id"]
        from recallkeeper_mcp.compliance import purge_subject

        purge_subject(store, principal="alice", dry_run=False)
        assert (
            store._conn.execute(
                "SELECT COUNT(*) FROM entity_relations WHERE memory_id = ?", (m_prin,)
            ).fetchone()[0]
            == 0
        )
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        store.close()


class _PgGraphState:
    def __init__(self) -> None:
        self.memories: dict[str, dict[str, Any]] = {}
        self.entities: dict[str, dict[str, Any]] = {}
        self.memory_entities: list[tuple[str, str, str]] = []
        self.entity_relations: dict[str, dict[str, Any]] = {}
        self.queries: list[str] = []


class _PgGraphCursor:
    def __init__(self, state: _PgGraphState) -> None:
        self._s = state
        self._rows: list[dict[str, Any]] = []
        self.rowcount = -1

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        self._s.queries.append(norm)
        self.rowcount = -1
        if norm.startswith("CREATE EXTENSION") or norm.startswith("ALTER TABLE memories ADD COLUMN"):
            self._rows = []
            return
        if norm.startswith("SELECT * FROM rejected_values"):
            self._rows = []
            return
        if norm.startswith("SELECT id FROM entities WHERE id = %s OR LOWER(name) = LOWER(%s)"):
            ref = str(params[0]).lower()
            self._rows = [
                {"id": eid}
                for eid, e in self._s.entities.items()
                if eid.lower() == ref or e["name"].lower() == ref
            ][:1]
            return
        if norm.startswith("SELECT id, name, aliases FROM entities"):
            self._rows = [
                {"id": e["id"], "name": e["name"], "aliases": e["aliases"]}
                for e in self._s.entities.values()
            ]
            return
        if norm.startswith("SELECT * FROM entities WHERE id = %s"):
            e = self._s.entities.get(str(params[0]))
            self._rows = [dict(e)] if e else []
            return
        if norm.startswith("INSERT INTO entities"):
            eid, name, etype, aliases, desc, created_at = params
            self._s.entities[str(eid)] = {
                "id": str(eid),
                "name": str(name),
                "type": str(etype),
                "aliases": str(aliases),
                "description": str(desc),
                "created_at": str(created_at),
                "source": "manual",
            }
            self._rows = []
            return
        if norm.startswith("SELECT 1 FROM memory_entities me JOIN memories m"):
            eid = str(params[0])
            self._rows = (
                [{"ok": 1}]
                if any(
                    leid == eid
                    and mid in self._s.memories
                    and self._s.memories[mid].get("forgotten_at") is None
                    and self._s.memories[mid].get("sensitivity", "normal") == "normal"
                    for mid, leid, _s in self._s.memory_entities
                )
                else []
            )
            return
        if norm.startswith("INSERT INTO memory_entities"):
            pair = (str(params[0]), str(params[1]))
            if not any((m, e) == pair for m, e, _s in self._s.memory_entities):
                self._s.memory_entities.append((pair[0], pair[1], str(params[2])))
            self._rows = []
            return
        if norm.startswith("SELECT entity_id FROM memory_entities WHERE memory_id = %s"):
            mid = str(params[0])
            self._rows = [{"entity_id": e} for m, e, _s in self._s.memory_entities if m == mid]
            return
        if norm.startswith("SELECT me.source, me.created_at AS link_created_at, e.*"):
            mid = str(params[0])
            self._rows = [
                {**self._s.entities[e], "source": src, "link_created_at": "2025-01-01T00:00:00+00:00"}
                for m, e, src in self._s.memory_entities
                if m == mid and e in self._s.entities
            ]
            return
        if norm.startswith("SELECT id FROM entity_relations"):
            src, rel, tgt = str(params[0]), str(params[1]), str(params[2])
            mid = str(params[3]) if len(params) > 3 else None
            self._rows = [
                {"id": er["id"]}
                for er in self._s.entity_relations.values()
                if er["source_entity"] == src
                and er["relation"] == rel
                and er["target_entity"] == tgt
                and er.get("memory_id") == mid
            ][:1]
            return
        if norm.startswith("INSERT INTO entity_relations"):
            eid, src, rel, tgt, mid, vf, vu, weight, ts = params
            self._s.entity_relations[str(eid)] = {
                "id": str(eid),
                "source_entity": str(src),
                "relation": str(rel),
                "target_entity": str(tgt),
                "memory_id": mid,
                "valid_from": vf,
                "valid_until": vu,
                "weight": float(weight),
                "created_at": str(ts),
            }
            self._rows = []
            return
        if norm.startswith("SELECT * FROM entity_relations WHERE source_entity = %s OR target_entity = %s"):
            cur = str(params[0])
            self._rows = [
                dict(er)
                for er in self._s.entity_relations.values()
                if er["source_entity"] == cur or er["target_entity"] == cur
            ]
            return
        if norm.startswith("SELECT * FROM entity_relations ORDER BY"):
            self._rows = [dict(er) for er in self._s.entity_relations.values()]
            return
        if norm.startswith("DELETE FROM entity_relations WHERE memory_id = %s"):
            mid = str(params[0])
            self._s.entity_relations = {
                k: v for k, v in self._s.entity_relations.items() if v.get("memory_id") != mid
            }
            self._rows = []
            return
        if norm.startswith("SELECT * FROM memories WHERE id = %s"):
            r = self._s.memories.get(str(params[0]))
            self._rows = [dict(r)] if r else []
            return
        if norm.startswith("SELECT id, superseded_by, legal_hold FROM memories WHERE id = %s"):
            r = self._s.memories.get(str(params[0]))
            self._rows = (
                [{"id": r["id"], "superseded_by": r.get("superseded_by"), "legal_hold": r.get("legal_hold", 0)}]
                if r
                else []
            )
            return
        if norm.startswith("SELECT id FROM memories WHERE superseded_by = %s AND id != %s"):
            tid = str(params[0])
            self._rows = [
                {"id": r["id"]}
                for r in self._s.memories.values()
                if r.get("superseded_by") == tid and r["id"] != tid
            ]
            return
        if norm.startswith("SELECT * FROM memories ORDER BY"):
            self._rows = [dict(r) for r in self._s.memories.values()]
            return
        if norm.startswith("SELECT m.* FROM memories m JOIN memory_entities"):
            eid = str(params[0])
            linked = {m for m, e, _s in self._s.memory_entities if e == eid}
            self._rows = [dict(r) for mid, r in self._s.memories.items() if mid in linked]
            return
        if norm.startswith("SELECT m.* FROM memories m WHERE m.content_hash"):
            self._rows = []
            return
        if norm.startswith("INSERT INTO memories"):
            cols = [c.strip() for c in norm.split("(", 1)[1].split(")", 1)[0].split(",")]
            row = dict(zip(cols, params, strict=False))
            row.setdefault("superseded_by", None)
            row.setdefault("forgotten_at", None)
            row.setdefault("hidden_by", None)
            row.setdefault("legal_hold", 0)
            self._s.memories[str(row["id"])] = row
            self.rowcount = 1
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET superseded_by = %s WHERE id = %s"):
            r = self._s.memories.get(str(params[1]))
            if r is not None:
                r["superseded_by"] = params[0]
                self.rowcount = 1
            else:
                self.rowcount = 0
            self._rows = []
            return
        if norm.startswith("DELETE FROM memories WHERE id = %s"):
            self._s.memories.pop(str(params[0]), None)
            self._rows = []
            return
        if norm.startswith("UPDATE ingest_log SET memory_id = NULL"):
            self._rows = []
            return
        if norm.startswith("DELETE FROM feedback") or norm.startswith("DELETE FROM summary_state"):
            self._rows = []
            return
        if norm.startswith("SELECT id, memory_ids, summary FROM pending_review"):
            self._rows = []
            return
        if norm.startswith("SELECT id, entity_id, memory_ids FROM pending_review"):
            self._rows = []
            return
        if norm.startswith("SELECT id, memory_ids, ref FROM auto_changes"):
            self._rows = []
            return
        if "m.embedding <=> %s::vector" in norm:
            rows = [
                {**r, "cosine": 0.85}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None
            ]
            rows = self._apply_pg_temporal_sql(norm, params, rows, start_idx=1)
            rows = self._apply_pg_filter_sql(norm, params, rows)
            self._rows = rows[: int(params[-1])]
            return
        if "plainto_tsquery" in norm:
            q = str(params[0]).lower()
            rows = [
                {**r, "rank": 0.4}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and q in str(r.get("content") or "").lower()
            ]
            rows = self._apply_pg_temporal_sql(norm, params, rows, start_idx=1)
            rows = self._apply_pg_filter_sql(norm, params, rows)
            self._rows = rows[: int(params[-1])]
            return
        if norm.startswith("SELECT m.* FROM memories m WHERE m.id = %s"):
            r = self._s.memories.get(str(params[0]))
            self._rows = self._apply_pg_filter_sql(norm, params, [dict(r)] if r is not None else [])
            return
        if norm.startswith("SELECT m.* FROM memories m WHERE "):
            rows = [
                dict(r)
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and r.get("hidden_by") is None
            ]
            if "m.kind IN ('decision', 'rule')" in norm:
                rows = [r for r in rows if not r.get("note") and r["kind"] in ("decision", "rule")]
            rows = self._apply_pg_temporal_sql(norm, params, rows, start_idx=0)
            rows = self._apply_pg_filter_sql(norm, params, rows)
            if "ORDER BY m.created_at DESC, m.id LIMIT %s" in norm:
                rows.sort(key=lambda r: (str(r.get("created_at") or ""), str(r["id"])), reverse=True)
                rows = rows[: int(params[-1])]
            self._rows = rows
            return
        raise AssertionError(f"Unexpected SQL: {norm}")

    def _apply_pg_filter_sql(
        self, norm: str, params: list[Any], rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if "AND m.note = 1" in norm:
            rows = [r for r in rows if r.get("note")]
        kind_tok = "AND m.kind = %s AND m.note = 0"
        if kind_tok in norm:
            want_kind = str(params[norm[: norm.index(kind_tok)].count("%s")])
            rows = [r for r in rows if not r.get("note") and str(r.get("kind") or "") == want_kind]
        subj_tok = "LOWER(COALESCE(m.subject, '')) = %s"
        if subj_tok in norm:
            want_subj = str(params[norm[: norm.index(subj_tok)].count("%s")]).lower()
            rows = [r for r in rows if str(r.get("subject") or "").strip().lower() == want_subj]
        tag_tok = "m.tags @> %s::jsonb"
        pos = 0
        while True:
            found = norm.find(tag_tok, pos)
            if found == -1:
                break
            need = str(json.loads(str(params[norm[:found].count("%s")]))[0]).lower()
            rows = [
                r
                for r in rows
                if need
                in {
                    t.lower()
                    for t in (
                        json.loads(r["tags"])
                        if isinstance(r.get("tags"), str)
                        else list(r.get("tags") or [])
                    )
                }
            ]
            pos = found + len(tag_tok)
        ent_tok = "me.entity_id = %s"
        if ent_tok in norm:
            want_eid = str(params[norm[: norm.index(ent_tok)].count("%s")])
            linked_mids = {m for m, e, _s in self._s.memory_entities if e == want_eid}
            rows = [r for r in rows if str(r["id"]) in linked_mids]
        return rows

    def _apply_pg_temporal_sql(
        self, norm: str, params: list[Any], rows: list[dict[str, Any]], *, start_idx: int
    ) -> list[dict[str, Any]]:
        if "SUBSTRING(m.created_at, 1, 10) <= %s" in norm:
            as_of = str(params[start_idx])
            out: list[dict[str, Any]] = []
            for r in rows:
                if str(r.get("created_at") or "")[:10] > as_of:
                    continue
                vf = r.get("valid_from")
                vu = r.get("valid_until")
                if vf and str(vf)[:10] > as_of:
                    continue
                if vu and str(vu)[:10] < as_of:
                    continue
                sup = r.get("superseded_by")
                if sup is not None:
                    succ = self._s.memories.get(str(sup))
                    if succ is None or str(succ.get("created_at") or "")[:10] <= as_of:
                        continue
                out.append(r)
            return out
        if "AND m.superseded_by IS NULL" in norm:
            rows = [r for r in rows if r.get("superseded_by") is None]
        if "SUBSTRING(m.valid_until, 1, 10) >= %s" in norm:
            today_iso = str(params[start_idx])
            rows = [r for r in rows if not r.get("valid_until") or str(r["valid_until"])[:10] >= today_iso]
        return rows

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _PgGraphConn:
    def __init__(self, state: _PgGraphState) -> None:
        self._s = state

    def cursor(self) -> _PgGraphCursor:
        return _PgGraphCursor(self._s)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        return None


def test_postgres_ddl_and_bitemporal_graph_parity() -> None:
    ddl = postgres_schema_sql(384)
    for token in (
        "valid_from TEXT",
        "valid_until TEXT",
        "CREATE TABLE IF NOT EXISTS entity_relations",
        "idx_memories_validity",
        "idx_er_source",
        "idx_er_target",
        "idx_er_memory",
    ):
        assert token in ddl

    state = _PgGraphState()
    emb = _Emb3(model_name="emb3", enabled=True, _model=object(), provider="fastembed")
    pg = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb,
        connect_fn=lambda _u: _PgGraphConn(state),
        init_schema=True,
        vector_dim=3,
    )
    try:
        assert any("ADD COLUMN IF NOT EXISTS valid_from" in q for q in state.queries)
        assert any("ADD COLUMN IF NOT EXISTS valid_until" in q for q in state.queries)
        ea = pg.add_entity("API", "thing")["id"]
        eb = pg.add_entity("DB", "thing")["id"]
        m1 = pg.remember_detailed(
            "API depends on DB.",
            "rule",
            "robin",
            provenance="owner_words",
            entities=[ea, eb],
            tags=["valid-from:2025-01-01", "valid-until:2025-12-31"],
            created_at="2025-01-01T00:00:00+00:00",
        )
        assert m1["valid_from"] == "2025-01-01" and m1["valid_until"] == "2025-12-31"
        assert len(state.entity_relations) == 1

        # as_of recall / ask / timeline / decisions and virtual as-of tag.
        assert pg.recall("API", tags=["as-of:2025-06-01"], viewer="robin")
        assert pg.recall("API", tags=["as-of:2026-06-01"], viewer="robin") == []
        assert pg.ask("API", viewer="robin", as_of="2025-06-01")["answered"] is True
        assert pg.ask("API", viewer="robin", as_of="2026-06-01")["answered"] is False
        assert pg.decisions(viewer="robin", as_of="2025-06-01")
        assert pg.decisions(viewer="robin", as_of="2026-06-01") == []
        assert pg.timeline(viewer="robin", as_of="2025-06-01")["count"] == 1
        assert pg.timeline(viewer="robin", as_of="2026-06-01")["count"] == 0

        # Graph neighbors + candidate map + JSONL export + hard_purge cleanup.
        nbrs = pg.entity_neighbors(ea, as_of="2025-06-01", viewer="robin")
        assert len(nbrs) == 1 and nbrs[0]["entity"] == eb
        cands = pg.graph_candidate_memory_ids([ea], as_of="2025-06-01", viewer="robin")
        assert cands[m1["id"]] == 1.0
        exported = pg.export_jsonl()
        assert any(json.loads(line).get("record_type") == "entity_relation" for line in exported)
        pg.hard_purge_detailed(m1["id"])
        assert state.entity_relations == {}
    finally:
        pg.close()


def test_postgres_wave2b_findings_regressions() -> None:
    emb = _Emb3(model_name="emb3", enabled=True, _model=object(), provider="fastembed")

    # W2B-1: graph_rows must obey kind/subject/tags filters.
    s1 = _PgGraphState()
    pg1 = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb,
        connect_fn=lambda _u: _PgGraphConn(s1),
        init_schema=True,
        vector_dim=3,
    )
    try:
        ea = pg1.add_entity("SvcA", "thing")["id"]
        eb = pg1.add_entity("SvcB", "thing")["id"]
        pg1.remember_detailed(
            "SvcA fact on api.",
            "fact",
            "robin",
            provenance="owner_words",
            subject="api",
            tags=["tier:gold"],
            entities=[ea],
        )
        m_rule = pg1.remember_detailed(
            "SvcB rule on other.",
            "rule",
            "robin",
            provenance="owner_words",
            subject="other",
            entities=[eb],
        )
        m_fact_b = pg1.remember_detailed(
            "SvcB fact on api.",
            "fact",
            "robin",
            provenance="owner_words",
            subject="api",
            tags=["tier:gold"],
            entities=[eb],
        )
        pg1.add_entity_relation(ea, "calls", eb, memory_id=m_rule["id"])
        hits = pg1.recall(
            "SvcA",
            kind="fact",
            subject="api",
            tags=["tier:gold"],
            entity=ea,
            viewer="robin",
        )
        hit_ids = {h["id"] for h in hits}
        assert m_rule["id"] not in hit_ids
        assert m_fact_b["id"] in hit_ids
        assert {h["id"]: h["matched_by"] for h in hits}[m_fact_b["id"]] == "graph"

        # W2B-3: conflicting or empty as-of tags must raise ValueError.
        with pytest.raises(ValueError, match="Conflicting as-of"):
            pg1.recall("x", tags=["as-of:2026-02-01"], as_of="2026-03-01", viewer="robin")
        with pytest.raises(ValueError, match="Conflicting as-of"):
            pg1.recall("x", tags=["as-of:2026-02-01", "as-of:2026-03-01"], viewer="robin")
        with pytest.raises(ValueError):
            pg1.recall("x", tags=["as-of:"], viewer="robin")
        assert pg1.recall("SvcA", tags=["as-of:2026-02-01"], as_of="2026-02-01", viewer="robin") == []
    finally:
        pg1.close()

    # W2B-2: SQL WHERE temporal predicate must run BEFORE LIMIT in decisions/recall/timeline.
    s2 = _PgGraphState()
    pg2 = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb,
        connect_fn=lambda _u: _PgGraphConn(s2),
        init_schema=True,
        vector_dim=3,
    )
    try:
        old_ok = pg2.remember_detailed(
            "Rule old valid.",
            "rule",
            "robin",
            provenance="owner_words",
            created_at="2026-01-10T00:00:00+00:00",
        )
        pg2.remember_detailed(
            "Rule newer 1.",
            "rule",
            "robin",
            provenance="owner_words",
            created_at="2026-06-01T00:00:00+00:00",
        )
        pg2.remember_detailed(
            "Rule newer 2.",
            "rule",
            "robin",
            provenance="owner_words",
            created_at="2026-06-02T00:00:00+00:00",
        )
        decs = pg2.decisions(limit=2, as_of="2026-02-15", viewer="robin")
        assert [d["id"] for d in decs] == [old_ok["id"]]
        assert any(
            "SUBSTRING(m.created_at, 1, 10) <= %s" in q
            and q.index("SUBSTRING(m.created_at, 1, 10) <= %s") < q.index("LIMIT %s")
            for q in s2.queries
            if "m.kind IN ('decision', 'rule')" in q
        )
        rec = pg2.recall("Rule", limit=1, as_of="2026-02-15", viewer="robin")
        assert [r["id"] for r in rec] == [old_ok["id"]]
        tl = pg2.timeline(viewer="robin", as_of="2026-02-15")
        assert [e["id"] for e in tl["events"]] == [old_ok["id"]]
    finally:
        pg2.close()

    # W2B-4: import_jsonl remaps memory_id and entity IDs onto a fresh DB, skips dangling refs,
    # and rejects malformed entity_relation intervals before partial writes.
    s_src = _PgGraphState()
    s_dst = _PgGraphState()
    pg_src = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb,
        connect_fn=lambda _u: _PgGraphConn(s_src),
        init_schema=True,
        vector_dim=3,
    )
    pg_dst = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb,
        connect_fn=lambda _u: _PgGraphConn(s_dst),
        init_schema=True,
        vector_dim=3,
    )
    try:
        ea = pg_src.add_entity("Gateway", "thing")["id"]
        eb = pg_src.add_entity("Auth", "thing")["id"]
        m_rule = pg_src.remember_detailed(
            "Gateway routes via Auth.",
            "rule",
            "robin",
            provenance="owner_words",
            entities=[ea, eb],
            created_at="2025-05-01T00:00:00+00:00",
        )
        pg_src.add_entity_relation(ea, "depends_on", eb, memory_id=m_rule["id"])
        exported = pg_src.export_jsonl()
        # Append a dangling entity_relation line that must be skipped cleanly.
        dangling = json.dumps(
            {
                "export_version": 2,
                "record_type": "entity_relation",
                "source_entity": "missing-a",
                "relation": "calls",
                "target_entity": "missing-b",
                "memory_id": "missing-mem",
                "weight": 1.0,
                "created_at": "2025-05-01T00:00:00+00:00",
            }
        )
        # Malformed entity_relation must fail before inserting any memory.
        bad = json.dumps(
            {
                "export_version": 2,
                "record_type": "entity_relation",
                "source_entity": ea,
                "relation": "calls",
                "target_entity": eb,
                "valid_from": "2026-06-01",
                "valid_until": "2026-01-01",
                "weight": 1.0,
                "created_at": "2025-05-01T00:00:00+00:00",
            }
        )
        with pytest.raises(ValueError, match="valid_from"):
            pg_dst.import_jsonl([*exported, bad])
        assert s_dst.memories == {}

        summary = pg_dst.import_jsonl([*exported, dangling])
        assert summary["imported"] == 1
        assert summary["relations"] == 1
        dst_mem_ids = set(s_dst.memories.keys())
        assert m_rule["id"] not in dst_mem_ids
        imported_rels = list(s_dst.entity_relations.values())
        assert len(imported_rels) == 1
        assert imported_rels[0]["memory_id"] in dst_mem_ids
    finally:
        pg_src.close()
        pg_dst.close()
