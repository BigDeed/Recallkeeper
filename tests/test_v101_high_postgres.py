"""Regression tests for v1.0.1 Wave 1 High fixes (H02-H07, H10)."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.ingest import ref_hash as ingest_ref_hash
from recallkeeper_mcp.postgres_backend import PostgresMemoryStore
from recallkeeper_mcp.rejections import RejectedValueError
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import MemoryStore, content_hash


class _Emb3(EmbeddingService):
    dimension: int = 3

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [np.array([0.2, 0.4, 0.8], dtype=np.float32) for _ in texts]


class _StrictPgState:
    def __init__(self) -> None:
        self.memories: dict[str, dict[str, Any]] = {}
        self.entities: dict[str, dict[str, Any]] = {}
        self.memory_entities: list[tuple[str, str, str]] = []
        self.pending_review: dict[int, dict[str, Any]] = {}
        self.ingest_log: dict[str, dict[str, Any]] = {}
        self.rejected_values: list[dict[str, Any]] = []
        self.queries: list[tuple[str, tuple[Any, ...]]] = []
        self.fail_on_ingest_log = False
        self.concurrent_forget_id: str | None = None
        self.commits = 0
        self.rollbacks = 0
        self._next_rv_id = 1


def _sens_allowed(row: dict[str, Any], norm: str, params: tuple[Any, ...]) -> bool:
    if "m.sensitivity = 'normal'" in norm:
        if str(row.get("sensitivity") or "normal") != "normal":
            return False
    m = re.search(r"m\.sensitivity IN \(([^)]+)\)", norm)
    if m:
        cnt = m.group(1).count("%s")
        idx = norm[: m.start()].count("%s")
        allowed = {str(p) for p in params[idx : idx + cnt]}
        if str(row.get("sensitivity") or "normal") not in allowed:
            return False
    return True


def _scope_allowed(row: dict[str, Any], norm: str, params: tuple[Any, ...]) -> bool:
    # Filter expires_at > %s when explicitly present in SQL.
    for m in re.finditer(r"m\.expires_at > %s", norm):
        idx = norm[: m.start()].count("%s")
        bound = str(params[idx])
        exp = row.get("expires_at")
        if exp is not None and str(exp) <= bound:
            return False
    if "m.scope = 'project' AND m.scope_key <> %s" in norm:
        idx = norm[: norm.index("m.scope = 'project' AND m.scope_key <> %s")].count("%s")
        excl = str(params[idx])
        if row.get("scope") != "project" or str(row.get("scope_key") or "") == excl:
            return False
    elif "m.scope = 'project' AND m.scope_key IN (" in norm:
        m = re.search(r"m\.scope = 'project' AND m\.scope_key IN \(([^)]+)\)", norm)
        if m:
            cnt = m.group(1).count("%s")
            idx = norm[: m.start()].count("%s")
            allowed = {str(p) for p in params[idx : idx + cnt]}
            if row.get("scope") != "project" or str(row.get("scope_key") or "") not in allowed:
                return False
    elif "AND m.scope = 'project'" in norm:
        if row.get("scope") != "project":
            return False
        m_eq = re.search(r"m\.scope = 'project' AND m\.scope_key = %s", norm)
        if m_eq:
            idx = norm[: m_eq.start()].count("%s")
            if str(row.get("scope_key") or "") != str(params[idx]):
                return False
    elif "AND m.scope = 'team'" in norm:
        if row.get("scope") != "team":
            return False
    elif "AND m.scope = 'shared'" in norm:
        if str(row.get("scope") or "shared") != "shared":
            return False
    return True


def _tag_filter(rows: list[dict[str, Any]], norm: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
    # Incoming applies-to-<project> query.
    if "WHERE LOWER(t) = %s)" in norm and "CASE WHEN" not in norm:
        matches = list(re.finditer(r"WHERE LOWER\(t\) = %s\)", norm))
        if matches:
            last = matches[-1]
            idx = norm[: last.start()].count("%s")
            want = str(params[idx]).lower()
            rows = [
                r
                for r in rows
                if want in {str(t).lower() for t in json.loads(str(r.get("tags") or "[]"))}
            ]
    # Priority tag filter (before ORDER BY).
    if "ORDER BY CASE WHEN" in norm:
        before_order = norm.split("ORDER BY", 1)[0]
        matches = list(re.finditer(r"WHERE LOWER\(t\) = %s\)", before_order))
        if matches:
            wanted = {str(params[before_order[: m.start()].count("%s")]).lower() for m in matches}
            rows = [
                r
                for r in rows
                if wanted & {str(t).lower() for t in json.loads(str(r.get("tags") or "[]"))}
            ]
        # Extract priority list in ORDER BY clause.
        order_part = norm.split("ORDER BY", 1)[1]
        base_idx = before_order.count("%s")
        order_matches = list(re.finditer(r"WHERE LOWER\(t\) = %s\)", order_part))
        prio = [str(params[base_idx + i]).lower() for i in range(len(order_matches))]

        def _rank(row: dict[str, Any]) -> int:
            tags = {str(t).lower() for t in json.loads(str(row.get("tags") or "[]"))}
            for i, p in enumerate(prio):
                if p in tags:
                    return i
            return len(prio)

        rows.sort(key=lambda r: (str(r.get("id") or "")))
        rows.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
        rows.sort(key=_rank)
    elif "ORDER BY CASE WHEN m.kind = 'rule' THEN 0 ELSE 1 END" in norm:
        rows.sort(
            key=lambda r: (
                0 if r.get("kind") == "rule" else 1,
                str(r.get("created_at") or ""),
                str(r.get("id") or ""),
            )
        )
    if "LIMIT %s" in norm:
        lim = int(params[-1])
        rows = rows[:lim]
    return rows


class _StrictPgCursor:
    def __init__(self, state: _StrictPgState) -> None:
        self._s = state
        self._rows: list[dict[str, Any]] = []
        self.rowcount = -1

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        self._s.queries.append((norm, params))
        self.rowcount = -1

        if norm.startswith("CREATE EXTENSION") or norm.startswith("ALTER TABLE memories ADD COLUMN"):
            self._rows = []
            return
        if norm.startswith("SELECT id FROM entities ORDER BY id"):
            self._rows = [{"id": eid} for eid in sorted(self._s.entities)]
            return
        if norm.startswith("SELECT id, name, aliases FROM entities"):
            self._rows = [
                {"id": e["id"], "name": e["name"], "aliases": e["aliases"]}
                for e in self._s.entities.values()
            ]
            return
        if norm.startswith("SELECT id FROM entities WHERE id = %s OR LOWER(name) = LOWER(%s)"):
            ref = str(params[0]).lower()
            self._rows = [
                {"id": eid}
                for eid, e in self._s.entities.items()
                if eid.lower() == ref or e["name"].lower() == ref
            ][:1]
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
            ok = False
            for mid, leid, _src in self._s.memory_entities:
                if leid != eid:
                    continue
                r = self._s.memories.get(mid)
                if (
                    r is None
                    or r.get("forgotten_at") is not None
                    or r.get("superseded_by") is not None
                    or r.get("hidden_by") is not None
                ):
                    continue
                if not _sens_allowed(r, norm, params):
                    continue
                ok = True
                break
            self._rows = [{"ok": 1}] if ok else []
            return
        if norm.startswith("SELECT DISTINCT me.entity_id FROM memory_entities"):
            out = set()
            for mid, leid, _src in self._s.memory_entities:
                r = self._s.memories.get(mid)
                if (
                    r is not None
                    and r.get("forgotten_at") is None
                    and r.get("superseded_by") is None
                    and r.get("hidden_by") is None
                    and _sens_allowed(r, norm, params)
                ):
                    out.add(leid)
            self._rows = [{"entity_id": e} for e in sorted(out)]
            return
        if norm.startswith("SELECT entity_id FROM memory_entities WHERE memory_id = %s"):
            mid = str(params[0])
            self._rows = [
                {"entity_id": leid}
                for m, leid, _src in sorted(self._s.memory_entities)
                if m == mid
            ]
            return
        if norm.startswith("INSERT INTO memory_entities"):
            pair = (str(params[0]), str(params[1]))
            if not any((m, e) == pair for m, e, _s in self._s.memory_entities):
                self._s.memory_entities.append((pair[0], pair[1], str(params[2])))
            self._rows = []
            return
        if norm.startswith("SELECT * FROM memories WHERE id = %s"):
            r = self._s.memories.get(str(params[0]))
            self._rows = [dict(r)] if r else []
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
            new_id, old_id = str(params[0]), str(params[1])
            r = self._s.memories.get(old_id)
            if self._s.concurrent_forget_id == old_id and r is not None:
                r["forgotten_at"] = "2026-01-02T00:00:00+00:00"
            if (
                r is not None
                and r.get("superseded_by") is None
                and r.get("forgotten_at") is None
                and not r.get("legal_hold")
            ):
                r["superseded_by"] = new_id
                self.rowcount = 1
            else:
                self.rowcount = 0
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET forgotten_at = %s"):
            stamp, reason, _bot, _raw, _wb, mid = params
            r = self._s.memories.get(str(mid))
            if r is not None and not r.get("legal_hold"):
                r["forgotten_at"] = stamp
                r["forget_reason"] = reason
            self._rows = []
            return
        if norm.startswith("SELECT m.* FROM memories m WHERE m.content_hash"):
            ch = str(params[0])
            self._rows = [
                dict(r)
                for r in self._s.memories.values()
                if r.get("content_hash") == ch
                and r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
                and _sens_allowed(r, norm, params)
            ]
            return
        if "m.embedding <=> %s::vector" in norm:
            self._rows = [
                {**r, "cosine": 0.9}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
                and _sens_allowed(r, norm, params)
            ]
            return
        if "plainto_tsquery" in norm:
            q = str(params[0]).lower()
            self._rows = [
                {**r, "rank": 0.5}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
                and q in str(r.get("content") or "").lower()
                and _sens_allowed(r, norm, params)
            ]
            return
        if norm.startswith("SELECT m.* FROM memories m WHERE "):
            rows = [
                dict(r)
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None
                and r.get("hidden_by") is None
                and _sens_allowed(r, norm, params)
                and _scope_allowed(r, norm, params)
            ]
            if "m.superseded_by IS NULL" in norm:
                rows = [r for r in rows if r.get("superseded_by") is None]
            if "m.provenance = 'owner_words'" in norm and "AND NOT (m.provenance = 'owner_words'" not in norm:
                rows = [
                    r
                    for r in rows
                    if str(r.get("provenance") or "") == "owner_words"
                    and r.get("kind") in ("rule", "decision")
                    and not r.get("note")
                ]
            if "LOWER(COALESCE(m.subject, '')) = LOWER(%s)" in norm:
                needle = str(params[0]).lower()
                rows = [r for r in rows if str(r.get("subject") or "").lower() == needle]
            if "me.entity_id = %s" in norm:
                linked = {m for m, e, _s in self._s.memory_entities if e == str(params[0])}
                rows = [r for r in rows if r["id"] in linked]
            if "AND (LOWER(TRIM(COALESCE(m.subject, ''))) = %s" in norm:
                m_rel = re.search(
                    r"AND \(LOWER\(TRIM\(COALESCE\(m\.subject, ''\)\)\) = %s "
                    r"OR LOWER\(TRIM\(COALESCE\(m\.subject, ''\)\)\) = %s "
                    r"OR EXISTS \(SELECT 1 FROM jsonb_array_elements_text\(m\.tags\) t "
                    r"WHERE LOWER\(t\) IN \(%s, 'global'\)\)\)",
                    norm,
                )
                if m_rel:
                    idx = norm[: m_rel.start()].count("%s")
                    p_subj = str(params[idx]).lower()
                    t_subj = str(params[idx + 1]).lower()
                    p_tag = str(params[idx + 2]).lower()
                    rows = [
                        r
                        for r in rows
                        if str(r.get("subject") or "").strip().lower() in (p_subj, t_subj)
                        or {
                            str(t).strip().lower() for t in json.loads(str(r.get("tags") or "[]"))
                        }
                        & {p_tag, "global"}
                    ]
            self._rows = _tag_filter(rows, norm, params)
            return
        if norm.startswith("SELECT ref_hash, outcome, memory_id FROM ingest_log WHERE ref_hash IN"):
            self._rows = [
                {
                    "ref_hash": rec["ref_hash"],
                    "outcome": rec["outcome"],
                    "memory_id": rec["memory_id"],
                }
                for p in params
                if (rec := self._s.ingest_log.get(str(p))) is not None
            ]
            return
        if norm.startswith("INSERT INTO ingest_log"):
            if self._s.fail_on_ingest_log:
                raise RuntimeError("simulated ingest_log failure")
            rh, sr, bot, mid, outcome, ts = params
            if "DO NOTHING" in norm and str(rh) in self._s.ingest_log:
                self._rows = []
                return
            self._s.ingest_log[str(rh)] = {
                "ref_hash": str(rh),
                "source_ref": str(sr),
                "source_bot": str(bot),
                "memory_id": mid,
                "outcome": outcome,
                "created_at": ts,
            }
            self._rows = []
            return
        if norm.startswith("SELECT * FROM rejected_values WHERE content_hash = %s"):
            ch = str(params[0])
            self._rows = [
                dict(r)
                for r in self._s.rejected_values
                if r.get("content_hash") == ch and r.get("removed_at") is None
            ]
            return
        if norm.startswith("SELECT * FROM rejected_values WHERE value_key = %s"):
            vk = str(params[0])
            self._rows = [
                dict(r)
                for r in self._s.rejected_values
                if r.get("value_key") == vk and r.get("removed_at") is None
            ]
            return
        if norm.startswith("INSERT INTO rejected_values"):
            key, ch, subj_key, val_key, mid, reason, ts, by, wb = params
            existing = next((r for r in self._s.rejected_values if r.get("key") == key), None)
            if existing is not None:
                existing.update(reason=reason, removed_at=None, removed_by=None)
            else:
                self._s.rejected_values.append(
                    {
                        "id": self._s._next_rv_id,
                        "key": key,
                        "content_hash": ch,
                        "subject_key": subj_key,
                        "value_key": val_key,
                        "memory_id": mid,
                        "reason": reason,
                        "created_at": ts,
                        "created_by": by,
                        "written_by": wb,
                        "removed_at": None,
                        "removed_by": None,
                    }
                )
                self._s._next_rv_id += 1
            self._rows = []
            return
        if norm.startswith("SELECT * FROM pending_review WHERE id = %s"):
            r = self._s.pending_review.get(int(params[0]))
            if r and ("status = 'pending'" not in norm or r.get("status") == "pending"):
                self._rows = [dict(r)]
            else:
                self._rows = []
            return
        if norm.startswith("SELECT memory_ids FROM pending_review WHERE status = 'pending'"):
            self._rows = [
                {"memory_ids": r["memory_ids"]}
                for r in self._s.pending_review.values()
                if r.get("status") == "pending" and r.get("flag_type") == "conflict"
            ]
            return
        if norm.startswith("UPDATE pending_review SET status = 'resolved'"):
            ts, by, note, fid = params
            self._s.pending_review[int(fid)].update(
                status="resolved", resolved_at=ts, resolved_by=by, resolution_note=note
            )
            self._rows = []
            return
        raise AssertionError(f"Unexpected SQL: {norm}")

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _StrictPgConn:
    """In-memory transactional fake supporting commit/rollback snapshots."""

    def __init__(self, state: _StrictPgState) -> None:
        self._s = state
        self._snap: dict[str, Any] | None = None

    def _ensure_snap(self) -> None:
        if self._snap is None:
            self._snap = {
                "memories": {k: dict(v) for k, v in self._s.memories.items()},
                "ingest_log": {k: dict(v) for k, v in self._s.ingest_log.items()},
                "memory_entities": list(self._s.memory_entities),
                "pending_review": {k: dict(v) for k, v in self._s.pending_review.items()},
                "rejected_values": [dict(r) for r in self._s.rejected_values],
            }

    def cursor(self) -> _StrictPgCursor:
        self._ensure_snap()
        return _StrictPgCursor(self._s)

    def commit(self) -> None:
        self._s.commits += 1
        self._snap = None

    def rollback(self) -> None:
        self._s.rollbacks += 1
        if self._snap is not None:
            self._s.memories = self._snap["memories"]
            self._s.ingest_log = self._snap["ingest_log"]
            self._s.memory_entities = self._snap["memory_entities"]
            self._s.pending_review = self._snap["pending_review"]
            self._s.rejected_values = self._snap["rejected_values"]
            self._snap = None

    def close(self) -> None:
        self._snap = None


def _make_pg() -> tuple[_StrictPgState, PostgresMemoryStore]:
    state = _StrictPgState()
    emb = _Emb3(model_name="emb3", enabled=True, _model=object(), provider="fastembed")
    pg = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb,
        connect_fn=lambda _u: _StrictPgConn(state),
        init_schema=True,
        vector_dim=3,
    )
    return state, pg


def _seed_policies() -> None:
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "lim": ClientPolicy(
                client_id="lim",
                allowed_bots=frozenset({"claude-code"}),
                owner_words=False,
                sensitivity_read=frozenset(),
                write=True,
                tools_denied=frozenset(),
                projects=frozenset({"alpha"}),
                teams=frozenset({"eng"}),
            ),
            "lim-no-owner": ClientPolicy(
                client_id="lim-no-owner",
                allowed_bots=frozenset({"claude-code"}),
                owner_words=False,
                sensitivity_read=frozenset({"medical"}),
                write=True,
                tools_denied=frozenset(),
            ),
        }
    )


def test_h02_ingest_batch_cap_ref_hash_dry_run_visibility_and_atomicity() -> None:
    state, pg = _make_pg()
    _seed_policies()
    try:
        # Batch limit matches MAX_BATCH = 200.
        with pytest.raises(ValueError, match="200"):
            pg.ingest([{"content": f"x{i}", "source_ref": f"r:{i}"} for i in range(201)])

        # Missing source_ref fails per item.
        missing = pg.ingest([{"content": "No ref here", "source_bot": "claude-code"}])
        assert missing["error"] == 1 and missing["imported"] == 0

        # dry_run validates secrets, bot, kind, entity visibility, and redacts secret source_ref.
        fake_tok = "sk_" + "live_" + "abcdefghijklmnopqrstuvwx"
        dry = pg.ingest(
            [
                {"content": f"token {fake_tok}", "source_ref": "d:1", "source_bot": "claude-code"},
                {"content": "bad ref", "source_ref": f"ref:{fake_tok}", "source_bot": "claude-code"},
                {"content": "bad bot", "source_ref": "d:2", "source_bot": "no-such-bot"},
                {"content": "bad kind", "source_ref": "d:3", "source_bot": "claude-code", "kind": "bogus"},
                {"content": "ok item", "source_ref": "d:4", "source_bot": "claude-code"},
            ],
            dry_run=True,
        )
        assert dry["dry_run"] is True
        assert dry["error"] == 4 and dry["imported"] == 1
        assert dry["results"][1]["source_ref"] == "<redacted>"
        assert dry["results"][4]["outcome"] == "would_import"
        assert not state.memories

        # Full 64-char ref_hash matches ingest.py and content edits are NOT dropped.
        r1 = pg.ingest(
            [{"content": "Original body", "source_ref": "doc:edit", "source_bot": "claude-code"}]
        )
        assert r1["imported"] == 1
        expected_rh = ingest_ref_hash("doc:edit", "Original body")
        assert len(expected_rh) == 64
        assert expected_rh in state.ingest_log
        r2 = pg.ingest(
            [{"content": "Edited body", "source_ref": "doc:edit", "source_bot": "claude-code"}]
        )
        assert r2["imported"] == 1

        # Cross-tenant scoped_rh prevents retry oracle and never leaks hidden medical memory_id.
        med_res = pg.ingest(
            [
                {
                    "content": "Private clinic diagnosis",
                    "source_ref": "shared-ref:1",
                    "source_bot": "robin",
                    "sensitivity": "medical",
                }
            ],
            client_id="fleet",
        )
        assert med_res["imported"] == 1
        med_id = med_res["results"][0]["id"]
        lim_first = pg.ingest(
            [
                {
                    "content": "Private clinic diagnosis",
                    "source_ref": "shared-ref:1",
                    "source_bot": "claude-code",
                }
            ],
            client_id="lim",
        )
        assert lim_first["imported"] == 1
        assert lim_first["results"][0]["id"] != med_id
        # Retry by limited caller hits scoped_rh -> already_ingested (same as a fresh ref).
        lim_retry = pg.ingest(
            [
                {
                    "content": "Private clinic diagnosis",
                    "source_ref": "shared-ref:1",
                    "source_bot": "claude-code",
                }
            ],
            client_id="lim",
        )
        assert lim_retry["already_ingested"] == 1
        assert lim_retry["results"][0]["id"] != med_id
        expected_scoped = hashlib.sha256(
            f"lim\x00claude-code\x00shared-ref:1\x00{content_hash('Private clinic diagnosis')}".encode()
        ).hexdigest()
        assert expected_scoped in state.ingest_log
        # Original fleet global_rh was NOT overwritten.
        assert state.ingest_log[ingest_ref_hash("shared-ref:1", "Private clinic diagnosis")]["memory_id"] == med_id

        # Atomicity: ingest_log failure rolls back the memory insert too.
        before_mems = set(state.memories)
        state.fail_on_ingest_log = True
        try:
            fail_res = pg.ingest(
                [{"content": "Rollback me", "source_ref": "atomic:1", "source_bot": "claude-code"}]
            )
            assert fail_res["error"] == 1
        finally:
            state.fail_on_ingest_log = False
        assert set(state.memories) == before_mems
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        pg.close()


def test_h03_bubble_normal_owner_second_expiry_priority_and_applies_to() -> None:
    state, pg = _make_pg()
    _seed_policies()
    try:
        soon_expired = (datetime.now(timezone.utc) - timedelta(seconds=2)).replace(microsecond=0).isoformat()
        valid_exp = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(microsecond=0).isoformat()
        pg.remember_detailed(
            "Valid alpha owner rule",
            "rule",
            "robin",
            provenance="owner_words",
            write_scope=WriteScope("project", "alpha", expires_at=valid_exp),
        )
        pg.remember_detailed(
            "Non-owner alpha rule",
            "rule",
            "claude-code",
            provenance="bot_inferred",
            write_scope=WriteScope("project", "alpha"),
        )
        # Force a bot_inferred row stored with kind=rule, note=0 to confirm SQL checks provenance.
        bad_non_owner = pg.remember_detailed(
            "Forced non-owner rule text",
            "fact",
            "claude-code",
            write_scope=WriteScope("project", "alpha"),
        )["id"]
        state.memories[bad_non_owner]["kind"] = "rule"
        state.memories[bad_non_owner]["note"] = 0
        pg.remember_detailed(
            "Expired alpha medical rule",
            "rule",
            "robin",
            provenance="owner_words",
            sensitivity="medical",
            write_scope=WriteScope("project", "alpha", expires_at=soon_expired),
        )
        pg.remember_detailed(
            "Second-expired alpha detail",
            "fact",
            "claude-code",
            tags=["blocker"],
            write_scope=WriteScope("project", "alpha", expires_at=soon_expired),
        )
        pg.remember_detailed(
            "Medical alpha detail",
            "fact",
            "robin",
            tags=["blocker"],
            sensitivity="medical",
            write_scope=WriteScope("project", "alpha"),
        )
        pg.remember_detailed(
            "Foreign beta rule for alpha",
            "rule",
            "robin",
            provenance="owner_words",
            tags=["applies-to-alpha"],
            write_scope=WriteScope("project", "beta"),
        )
        pg.remember_detailed(
            "Alpha active goal",
            "fact",
            "claude-code",
            tags=["goal"],
            write_scope=WriteScope("project", "alpha"),
        )
        pg.remember_detailed(
            "Alpha active blocker",
            "fact",
            "claude-code",
            tags=["blocker"],
            write_scope=WriteScope("project", "alpha"),
        )
        bub = pg.bubble(project="alpha", topic="alpha", viewer="robin", client_id="fleet")
        core_texts = [c["text"] for c in bub["core"]]
        detail_texts = [d["text"] for d in bub["details"]]
        assert "Valid alpha owner rule" in core_texts
        assert "Foreign beta rule for alpha" in core_texts
        assert "Forced non-owner rule text" not in core_texts
        assert "Expired alpha medical rule" not in core_texts
        assert "Second-expired alpha detail" not in detail_texts
        assert "Medical alpha detail" not in detail_texts
        # In BUBBLE_PRIORITY_TAGS, 'goal' precedes 'blocker' even when 'blocker' is newer.
        assert detail_texts.index("Alpha active goal") < detail_texts.index("Alpha active blocker")
        # Restricted caller limited to {"alpha"} must NOT receive foreign project beta rule.
        bub_lim = pg.bubble(project="alpha", topic="alpha", viewer="claude-code", client_id="lim")
        assert "Foreign beta rule for alpha" not in [c["text"] for c in bub_lim["core"]]
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        pg.close()


def test_h04_h05_entity_oracles_and_hidden_linking() -> None:
    _state, pg = _make_pg()
    _seed_policies()
    try:
        pub = pg.add_entity("Public App", "thing")["id"]
        pg.remember_detailed("Public App status", "fact", "claude-code", entities=[pub], write_scope=WriteScope("project", "alpha"))
        sec = pg.add_entity("Secret Clinic", "org")["id"]
        pg.remember_detailed("Clinic visit", "fact", "robin", entities=[sec], sensitivity="medical")

        # H04: timeline matches nonexistent and hidden entities identically (match="subject", events=[]).
        tl_missing = pg.timeline(subject="no-such-entity", viewer="claude-code", client_id="lim")
        tl_hidden = pg.timeline(subject=sec, viewer="claude-code", client_id="lim")
        assert tl_missing["match"] == tl_hidden["match"] == "subject"
        assert tl_missing["events"] == tl_hidden["events"] == []

        # H05: add_entity hides unreadable canonical entity ID.
        with pytest.raises(ValueError, match="unavailable") as exc_info:
            pg.add_entity("Secret Clinic", "org", viewer="claude-code", client_id="lim")
        assert sec not in str(exc_info.value)

        # H05: remember_detailed refuses linking to hidden entity and lists only visible IDs.
        with pytest.raises(ValueError, match="Unknown entity") as link_exc:
            pg.remember_detailed(
                "Attempt to attach hidden clinic",
                "fact",
                "claude-code",
                entities=[sec],
                client_id="lim",
            )
        msg = str(link_exc.value)
        valid_list = msg.split("Valid entities:", 1)[1]
        assert pub in valid_list
        assert sec not in valid_list
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        pg.close()


def test_h06_answer_card_replace_hardening() -> None:
    state, pg = _make_pg()
    _seed_policies()
    try:
        ea = pg.add_entity("Service A", "thing")["id"]
        eb = pg.add_entity("Service B", "thing")["id"]

        # Max sensitivity + private scope preserved + union of entities + non-owner strips owner_words.
        m1 = pg.remember_detailed(
            "Service A normal note",
            "fact",
            "claude-code",
            entities=[ea],
            sensitivity="normal",
            write_scope=WriteScope("private", None),
        )["id"]
        m2 = pg.remember_detailed(
            "Service B medical note",
            "fact",
            "claude-code",
            entities=[eb],
            sensitivity="medical",
            write_scope=WriteScope("shared", None),
        )["id"]
        state.pending_review[10] = {
            "id": 10,
            "flag_type": "conflict",
            "memory_ids": json.dumps([m1, m2]),
            "status": "pending",
        }
        res = pg.answer_card(
            "pg-10",
            "replace",
            "claude-code",
            new_text="Combined safe summary",
            provenance="owner_words",
            client_id="lim-no-owner",
        )
        assert res["memories_replaced"] == 2
        winner_id = state.memories[m1]["superseded_by"]
        assert winner_id is not None and state.memories[m2]["superseded_by"] == winner_id
        winner = state.memories[winner_id]
        assert winner["sensitivity"] == "medical"
        assert winner["scope"] == "private"
        assert winner["provenance"] == "bot_inferred"
        linked = {e for m, e, _s in state.memory_entities if m == winner_id}
        assert linked == {ea, eb}

        # Incompatible scopes (two private authors / two projects) are rejected.
        pa = pg.remember_detailed("P1", "fact", "claude-code", write_scope=WriteScope("private", None))["id"]
        pb = pg.remember_detailed("P2", "fact", "robin", write_scope=WriteScope("private", None))["id"]
        state.pending_review[11] = {
            "id": 11,
            "flag_type": "conflict",
            "memory_ids": json.dumps([pa, pb]),
            "status": "pending",
        }
        with pytest.raises(ValueError, match="different authors"):
            pg.answer_card("pg-11", "replace", "robin", new_text="Merged", client_id="fleet")

        ja = pg.remember_detailed("Alpha fact", "fact", "claude-code", write_scope=WriteScope("project", "alpha"))["id"]
        jb = pg.remember_detailed("Beta fact", "fact", "claude-code", write_scope=WriteScope("project", "beta"))["id"]
        state.pending_review[12] = {
            "id": 12,
            "flag_type": "conflict",
            "memory_ids": json.dumps([ja, jb]),
            "status": "pending",
        }
        with pytest.raises(ValueError, match="different project scopes"):
            pg.answer_card("pg-12", "replace", "robin", new_text="Merged", client_id="fleet")

        # Concurrent modification triggers rowcount != 1 ValueError and rolls back.
        ca = pg.remember_detailed("CA", "fact", "claude-code")["id"]
        cb = pg.remember_detailed("CB", "fact", "claude-code")["id"]
        state.pending_review[13] = {
            "id": 13,
            "flag_type": "conflict",
            "memory_ids": json.dumps([ca, cb]),
            "status": "pending",
        }
        state.concurrent_forget_id = cb
        with pytest.raises(ValueError, match="changed concurrently"):
            pg.answer_card("pg-13", "replace", "robin", new_text="Winner C", client_id="fleet")
        assert state.pending_review[13]["status"] == "pending"
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        pg.close()


def test_h07_remember_detailed_enforces_visibility_gated_rejected_values() -> None:
    _state, pg = _make_pg()
    _seed_policies()
    try:
        # Normal rejected memory blocks re-storing exact text and same labelled value for non-owner.
        norm_id = pg.remember_detailed(
            "API timeout is 15s",
            "fact",
            "claude-code",
            subject="api",
            write_scope=WriteScope("project", "alpha"),
        )["id"]
        pg.forget(norm_id, "wrong value", "robin", client_id="fleet", rejected=True)
        with pytest.raises(RejectedValueError):
            pg.remember_detailed(
                "API timeout is 15s",
                "fact",
                "claude-code",
                subject="api",
                client_id="lim",
                write_scope=WriteScope("project", "alpha"),
            )
        # Different subject is still permitted.
        other_subj = pg.remember_detailed(
            "API timeout is 15s",
            "fact",
            "claude-code",
            subject="worker",
            client_id="lim",
            write_scope=WriteScope("project", "alpha"),
        )
        assert other_subj["id"]

        # Medical rejection is invisible to limited token without medical read.
        med_id = pg.remember_detailed(
            "Clinic dosage is 5mg",
            "fact",
            "robin",
            sensitivity="medical",
        )["id"]
        pg.forget(med_id, "wrong dose", "robin", client_id="fleet", rejected=True)
        with pytest.raises(RejectedValueError):
            pg.remember_detailed("Clinic dosage is 5mg", "fact", "robin", client_id="fleet")
        allowed_for_lim = pg.remember_detailed(
            "Clinic dosage is 5mg",
            "fact",
            "claude-code",
            client_id="lim",
        )
        assert allowed_for_lim["id"] != med_id
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        pg.close()


def test_h10_sqlite_store_require_entities_hides_unreadable_ids(tmp_path: Path) -> None:
    db_path = tmp_path / "rk.db"
    store = MemoryStore(db_path, EmbeddingService(model_name="off", enabled=False))
    limited = ClientPolicy(
        client_id="lim-sqlite",
        allowed_bots=frozenset({"claude-code"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
    )
    install_policies({"fleet": FLEET_DEFAULT, "lim-sqlite": limited})
    try:
        pub = store.add_entity("Public Box", "thing")["id"]
        store.remember("Public Box note", "fact", "claude-code", entities=[pub])
        sec = store.add_entity("Hidden Clinic", "org")["id"]
        store.remember("Clinic note", "fact", "robin", entities=[sec], sensitivity="medical")

        with pytest.raises(ValueError, match="Unknown entity") as exc_info:
            store.remember(
                "Bad ref write",
                "fact",
                "claude-code",
                entities=["does-not-exist"],
                client_id="lim-sqlite",
            )
        msg = str(exc_info.value)
        assert pub in msg
        assert sec not in msg
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        store.close()
