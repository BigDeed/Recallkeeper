"""Comprehensive Wave 2 parity tests for PostgresMemoryStore + PostgresOpsMixin."""

from __future__ import annotations

import json
import threading
from datetime import date
from typing import Any

import numpy as np
import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.postgres_backend import (
    POSTGRES_SCHEMA_SQL,
    PostgresMemoryStore,
    postgres_schema_sql,
)
from recallkeeper_mcp.scopes import WriteScope, call_scope
from recallkeeper_mcp.storage_backend import StorageBackend


class _FullPgState:
    def __init__(self) -> None:
        self.memories: dict[str, dict[str, Any]] = {}
        self.entities: dict[str, dict[str, Any]] = {}
        self.memory_entities: list[tuple[str, str, str]] = []
        self.pending_review: dict[int, dict[str, Any]] = {}
        self.audit_runs: dict[int, dict[str, Any]] = {}
        self.ingest_log: dict[str, dict[str, Any]] = {}
        self.feedback: list[dict[str, Any]] = []
        self.auto_changes: dict[str, dict[str, Any]] = {}
        self.summary_state: dict[str, dict[str, Any]] = {}
        self.rejected_values: list[dict[str, Any]] = []
        self.audit_log: list[dict[str, Any]] = []
        self.queries: list[tuple[str, tuple[Any, ...]]] = []
        self._ids = {"run": 1, "flag": 1, "audit": 1, "ac": 1}
        self._xact_lock = threading.Lock()


def _row_visible_for_test(row: dict[str, Any], norm_sql: str, params: tuple[Any, ...]) -> bool:
    if "m.sensitivity IN (%s)" in norm_sql and "normal" in params:
        sens = str(row.get("sensitivity") or "normal")
        if sens != "normal" and sens not in params:
            return False
    return True


class _FullPgCursor:
    def __init__(self, state: _FullPgState, locked: list[bool]) -> None:
        self._s = state
        self._locked = locked
        self._rows: list[dict[str, Any]] = []
        self.rowcount = -1

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        self._s.queries.append((norm, params))
        self.rowcount = -1

        if norm.startswith("CREATE EXTENSION") or norm.startswith("ALTER TABLE memories ADD COLUMN"):
            self._rows = []
            return
        if norm == "SELECT 1 AS ok":
            self._rows = [{"ok": 1}]
            return
        if norm.startswith("SELECT pg_advisory_xact_lock("):
            if not self._locked[0]:
                self._s._xact_lock.acquire()
                self._locked[0] = True
            self._rows = [{"pg_advisory_xact_lock": ""}]
            return
        if norm.startswith("SELECT entry_hash FROM access_audit_log"):
            self._rows = (
                [{"entry_hash": self._s.audit_log[-1]["entry_hash"]}]
                if self._s.audit_log
                else []
            )
            return
        if norm.startswith("INSERT INTO access_audit_log"):
            seq = self._s._ids["audit"]
            self._s._ids["audit"] += 1
            cols = [c.strip() for c in norm.split("(", 1)[1].split(")", 1)[0].split(",")]
            rec = dict(zip(cols, params))
            rec["seq"] = seq
            self._s.audit_log.append(rec)
            self._rows = [{"seq": seq}]
            return
        if norm.startswith("SELECT * FROM access_audit_log"):
            rows = list(reversed(self._s.audit_log)) if "DESC" in norm else list(self._s.audit_log)
            if "action = %s" in norm:
                rows = [r for r in rows if r["action"] == params[0]]
            self._rows = rows
            return
        if norm == "SELECT DISTINCT source_bot FROM memories":
            bots = sorted({str(r["source_bot"]) for r in self._s.memories.values()})
            self._rows = [{"source_bot": b} for b in bots]
            return
        if "COUNT(*) FILTER (WHERE forgotten_at IS NULL) AS active" in norm:
            vals = list(self._s.memories.values())
            active = sum(1 for r in vals if r.get("forgotten_at") is None)
            missing = sum(
                1 for r in vals if r.get("forgotten_at") is None and r.get("embedding") is None
            )
            self._rows = [{"active": active, "missing": missing}]
            return
        if norm.startswith("UPDATE memories SET use_count = use_count + 1"):
            stamp = params[0]
            for mid in params[1:]:
                if mid in self._s.memories:
                    self._s.memories[mid]["use_count"] = self._s.memories[mid].get("use_count", 0) + 1
                    self._s.memories[mid]["last_used_at"] = stamp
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
        if norm == "SELECT * FROM entities ORDER BY type, id":
            self._rows = sorted(
                (dict(e) for e in self._s.entities.values()),
                key=lambda r: (r["type"], r["id"]),
            )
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
        if norm.startswith("UPDATE entities SET name = %s"):
            name, desc, aliases, eid = params
            e = self._s.entities[str(eid)]
            e.update(name=str(name), description=str(desc), aliases=str(aliases))
            self._rows = []
            return
        if norm.startswith("DELETE FROM entities WHERE id = %s"):
            self._s.entities.pop(str(params[0]), None)
            self._rows = []
            return
        if norm.startswith("SELECT 1 FROM memory_entities me JOIN memories m"):
            eid = str(params[0])
            ok = False
            for mid, leid, _s in self._s.memory_entities:
                if leid != eid:
                    continue
                r = self._s.memories.get(mid)
                if r is None or r.get("forgotten_at") is not None:
                    continue
                if "m.superseded_by IS NULL" in norm and r.get("superseded_by") is not None:
                    continue
                if "m.hidden_by IS NULL" in norm and r.get("hidden_by") is not None:
                    continue
                if not _row_visible_for_test(r, norm, params):
                    continue
                ok = True
                break
            self._rows = [{"ok": 1}] if ok else []
            return
        if norm.startswith("SELECT DISTINCT me.entity_id FROM memory_entities"):
            out = set()
            for mid, leid, _s in self._s.memory_entities:
                r = self._s.memories.get(mid)
                if (
                    r is not None
                    and r.get("forgotten_at") is None
                    and r.get("superseded_by") is None
                    and r.get("hidden_by") is None
                    and _row_visible_for_test(r, norm, params)
                ):
                    out.add(leid)
            self._rows = [{"entity_id": e} for e in sorted(out)]
            return
        if norm.startswith("SELECT COUNT(*) AS cnt FROM memory_entities me JOIN memories m"):
            eid = str(params[0])
            cnt = sum(
                1
                for mid, leid, _s in self._s.memory_entities
                if leid == eid
                and mid in self._s.memories
                and self._s.memories[mid].get("forgotten_at") is None
                and self._s.memories[mid].get("superseded_by") is None
                and self._s.memories[mid].get("hidden_by") is None
            )
            self._rows = [{"cnt": cnt}]
            return
        if norm.startswith("SELECT m.* FROM memories m JOIN memory_entities me ON me.memory_id = m.id"):
            eid = str(params[0])
            rows = []
            for mid, leid, _s in self._s.memory_entities:
                if leid != eid or mid not in self._s.memories:
                    continue
                r = self._s.memories[mid]
                if "m.forgotten_at IS NULL" in norm and r.get("forgotten_at") is not None:
                    continue
                if "m.superseded_by IS NULL" in norm and r.get("superseded_by") is not None:
                    continue
                if "m.hidden_by IS NULL" in norm and r.get("hidden_by") is not None:
                    continue
                if _row_visible_for_test(r, norm, params):
                    rows.append(dict(r))
            self._rows = rows
            return
        if norm.startswith("SELECT entity_id, source FROM memory_entities WHERE memory_id = %s"):
            mid = str(params[0])
            self._rows = [
                {"entity_id": leid, "source": src}
                for m, leid, src in self._s.memory_entities
                if m == mid
            ]
            return
        if norm.startswith("DELETE FROM memory_entities WHERE memory_id = %s AND entity_id = %s"):
            mid, leid = str(params[0]), str(params[1])
            self._s.memory_entities = [
                x for x in self._s.memory_entities if not (x[0] == mid and x[1] == leid and x[2] == "auto")
            ]
            self._rows = []
            return
        if norm.startswith("DELETE FROM entity_relations"):
            self._rows = []
            return
        if norm.startswith("SELECT entity_id FROM memory_entities WHERE memory_id = %s"):
            mid = str(params[0])
            self._rows = [
                {"entity_id": leid} for m, leid, _s in self._s.memory_entities if m == mid
            ]
            return
        if norm.startswith("INSERT INTO memory_entities"):
            self._s.memory_entities.append((str(params[0]), str(params[1]), str(params[2])))
            self._rows = []
            return
        if norm.startswith("SELECT m.* FROM memories m WHERE m.content_hash"):
            ch = str(params[0])
            self._rows = [
                dict(r)
                for r in self._s.memories.values()
                if r["content_hash"] == ch
                and r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
            ]
            return
        if norm.startswith("SELECT * FROM memories WHERE principal = %s"):
            self._rows = [
                dict(r)
                for r in self._s.memories.values()
                if r.get("principal") == params[0]
            ]
            return
        if norm.startswith("SELECT * FROM memories WHERE id = %s"):
            r = self._s.memories.get(str(params[0]))
            self._rows = [dict(r)] if r else []
            return
        if norm.startswith("SELECT id, legal_hold FROM memories WHERE id = %s"):
            r = self._s.memories.get(str(params[0]))
            self._rows = [{"id": r["id"], "legal_hold": r.get("legal_hold", 0)}] if r else []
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
        if norm.startswith("SELECT * FROM memories WHERE forgotten_at IS NULL"):
            rows = [
                dict(r)
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None
            ]
            if "AND superseded_by IS NULL" in norm:
                rows = [r for r in rows if r.get("superseded_by") is None]
            if "AND hidden_by IS NULL" in norm:
                rows = [r for r in rows if r.get("hidden_by") is None]
            if "AND legal_hold = 0" in norm:
                rows = [r for r in rows if not r.get("legal_hold")]
            self._rows = rows
            return
        if norm.startswith("SELECT id, content FROM memories WHERE forgotten_at IS NULL AND embedding IS NULL"):
            self._rows = [
                {"id": r["id"], "content": r["content"]}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and r.get("embedding") is None
            ]
            return
        if norm.startswith("SELECT COUNT(*) AS cnt FROM memories WHERE forgotten_at IS NULL AND legal_hold = 0"):
            stamp = str(params[0])
            cnt = sum(
                1
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None
                and not r.get("legal_hold")
                and r.get("expires_at") is not None
                and str(r["expires_at"]) <= stamp
            )
            self._rows = [{"cnt": cnt}]
            return
        if norm.startswith("INSERT INTO memories"):
            cols = [c.strip() for c in norm.split("(", 1)[1].split(")", 1)[0].split(",")]
            row = dict(zip(cols, params))
            row.setdefault("superseded_by", None)
            row.setdefault("forgotten_at", None)
            row.setdefault("hidden_by", None)
            row.setdefault("legal_hold", 0)
            row.setdefault("legal_hold_reason", None)
            row.setdefault("use_count", 0)
            row.setdefault("last_used_at", None)
            self._s.memories[row["id"]] = row
            self._rows = []
            self.rowcount = 1
            return
        if norm.startswith("UPDATE memories SET superseded_by = %s WHERE superseded_by = %s"):
            new_s, old_s = params[0], str(params[1])
            for r in self._s.memories.values():
                if r.get("superseded_by") == old_s:
                    r["superseded_by"] = new_s
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET superseded_by = NULL WHERE id = %s"):
            r = self._s.memories.get(str(params[0]))
            if r and r.get("superseded_by") == params[1]:
                r["superseded_by"] = None
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET superseded_by = %s WHERE id = %s"):
            new_id, old_id = str(params[0]), str(params[1])
            r = self._s.memories.get(old_id)
            if (
                r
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
        if norm.startswith("UPDATE memories SET hidden_by = NULL WHERE hidden_by = %s"):
            sid = str(params[0])
            for r in self._s.memories.values():
                if r.get("hidden_by") == sid:
                    r["hidden_by"] = None
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET legal_hold = %s"):
            lh, reason, mid = params
            r = self._s.memories[str(mid)]
            r["legal_hold"] = int(lh)
            r["legal_hold_reason"] = reason
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET sensitivity = %s"):
            sens, src, mid = params
            self._s.memories[str(mid)]["sensitivity"] = sens
            self._s.memories[str(mid)]["sensitivity_source"] = src
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET embedding = %s::vector"):
            lit, mid = params
            self._s.memories[str(mid)]["embedding"] = lit
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET forgotten_at = %s, forget_reason = 'expired'"):
            stamp = str(params[0])
            cnt = 0
            for r in self._s.memories.values():
                if (
                    r.get("forgotten_at") is None
                    and not r.get("legal_hold")
                    and r.get("expires_at") is not None
                    and str(r["expires_at"]) <= stamp
                ):
                    r["forgotten_at"] = stamp
                    r["forget_reason"] = "expired"
                    cnt += 1
            self.rowcount = cnt
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET forgotten_at = %s") and "WHERE id IN (" in norm:
            stamp, reason = params[0], params[1]
            for mid in params[2:]:
                r = self._s.memories.get(str(mid))
                if r and r.get("forgotten_at") is None and not r.get("legal_hold"):
                    r["forgotten_at"] = stamp
                    r["forget_reason"] = reason
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET forgotten_at = %s"):
            stamp, reason, _bot, _raw, _wb, mid = params
            r = self._s.memories.get(str(mid))
            if r and not r.get("legal_hold"):
                r["forgotten_at"] = stamp
                r["forget_reason"] = reason
            self._rows = []
            return
        if norm.startswith("DELETE FROM memories WHERE id = %s"):
            mid = str(params[0])
            self._s.memories.pop(mid, None)
            self._s.memory_entities = [x for x in self._s.memory_entities if x[0] != mid]
            self._rows = []
            return
        if "m.embedding <=> %s::vector" in norm:
            self._rows = [
                {**r, "cosine": 0.91}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and r.get("embedding") is not None
                and _row_visible_for_test(r, norm, params)
            ]
            return
        if "plainto_tsquery" in norm:
            q = str(params[0]).lower()
            self._rows = [
                {**r, "rank": 0.5}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and q in str(r["content"]).lower()
                and _row_visible_for_test(r, norm, params)
            ]
            return
        if norm.startswith("SELECT m.* FROM memories m WHERE "):
            rows = [
                dict(r)
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and r.get("hidden_by") is None
                and _row_visible_for_test(r, norm, params)
            ]
            if "m.superseded_by IS NULL" in norm:
                rows = [r for r in rows if r.get("superseded_by") is None]
            if "m.sensitivity = 'normal'" in norm:
                rows = [r for r in rows if str(r.get("sensitivity") or "normal") == "normal"]
            if "m.provenance = 'owner_words'" in norm and "AND NOT (m.provenance = 'owner_words'" not in norm:
                rows = [
                    r
                    for r in rows
                    if str(r.get("provenance") or "") == "owner_words"
                    and r.get("kind") in ("rule", "decision")
                    and not r.get("note")
                ]
            if "AND m.scope = 'project'" in norm and "m.scope_key <> %s" in norm:
                excl = str(params[-2]) if "applies-to-" in str(params[-1]) else str(params[0])
                rows = [
                    r
                    for r in rows
                    if r.get("scope") == "project" and str(r.get("scope_key") or "") != excl
                ]
            elif "AND m.scope = 'project'" in norm:
                rows = [r for r in rows if r.get("scope") == "project"]
            elif "AND m.scope = 'team'" in norm:
                rows = [r for r in rows if r.get("scope") == "team"]
            elif "AND m.scope = 'shared'" in norm:
                rows = [r for r in rows if str(r.get("scope") or "shared") == "shared"]
            if "me.entity_id = %s" in norm:
                marker = "me.entity_id = %s"
                idx = norm.count("%s", 0, norm.index(marker))
                eid_param = str(params[idx])
                linked = {m for m, e, _s in self._s.memory_entities if e == eid_param}
                rows = [r for r in rows if r["id"] in linked]
            if "LOWER(COALESCE(m.subject, '')) = LOWER(%s)" in norm:
                needle = str(params[0]).lower()
                rows = [r for r in rows if str(r.get("subject") or "").lower() == needle]
            if "jsonb_array_elements_text(m.tags)" in norm and "applies-to-" in str(params):
                tag_needle = next(str(p).lower() for p in params if str(p).lower().startswith("applies-to-"))
                rows = [
                    r
                    for r in rows
                    if tag_needle in {str(t).lower() for t in json.loads(str(r.get("tags") or "[]"))}
                ]
            self._rows = rows
            return
        if norm.startswith("INSERT INTO audit_runs"):
            rid = self._s._ids["run"]
            self._s._ids["run"] += 1
            self._s.audit_runs[rid] = {"id": rid, "started_at": params[0], "trigger": params[1]}
            self._rows = [{"id": rid}]
            return
        if norm.startswith("UPDATE audit_runs"):
            fin, found, new, obs, rid = params
            self._s.audit_runs[int(rid)].update(
                finished_at=fin, flags_found=found, flags_new=new, flags_obsolete=obs
            )
            self._rows = []
            return
        if norm.startswith("SELECT * FROM audit_runs ORDER BY id DESC LIMIT 1"):
            self._rows = [self._s.audit_runs[max(self._s.audit_runs)]] if self._s.audit_runs else []
            return
        if norm.startswith("SELECT id, status FROM pending_review WHERE fingerprint = %s"):
            fp = str(params[0])
            hits = [
                {"id": r["id"], "status": r["status"]}
                for r in self._s.pending_review.values()
                if r["fingerprint"] == fp
            ]
            self._rows = hits[:1]
            return
        if norm.startswith("INSERT INTO pending_review"):
            fid = self._s._ids["flag"]
            self._s._ids["flag"] += 1
            fp, ftype, sev, mids, summary, ts1, ts2, r1, r2 = params
            self._s.pending_review[fid] = {
                "id": fid,
                "fingerprint": str(fp),
                "flag_type": str(ftype),
                "severity": str(sev),
                "entity_id": None,
                "memory_ids": str(mids),
                "summary": str(summary),
                "detail": "{}",
                "status": "pending",
                "created_at": str(ts1),
                "last_seen_at": str(ts2),
                "first_run_id": r1,
                "last_run_id": r2,
            }
            self._rows = []
            return
        if norm.startswith("UPDATE pending_review SET last_seen_at"):
            ts, rid, fp = params
            for r in self._s.pending_review.values():
                if r["fingerprint"] == str(fp):
                    r["last_seen_at"] = ts
                    r["last_run_id"] = rid
            self._rows = []
            return
        if norm.startswith("SELECT id, fingerprint, memory_ids FROM pending_review WHERE status = 'pending'"):
            self._rows = [
                dict(r) for r in self._s.pending_review.values() if r["status"] == "pending"
            ]
            return
        if norm.startswith("SELECT memory_ids FROM pending_review WHERE status = 'pending'"):
            self._rows = [
                {"memory_ids": r["memory_ids"]}
                for r in self._s.pending_review.values()
                if r["status"] == "pending" and r["flag_type"] == "conflict"
            ]
            return
        if norm.startswith("SELECT id, memory_ids, summary FROM pending_review"):
            self._rows = [
                {"id": r["id"], "memory_ids": r["memory_ids"], "summary": r["summary"]}
                for r in self._s.pending_review.values()
                if r["status"] == "pending" and r["flag_type"] == "conflict"
            ]
            return
        if norm.startswith("SELECT id, entity_id, memory_ids FROM pending_review"):
            self._rows = [dict(r) for r in self._s.pending_review.values()]
            return
        if norm.startswith("SELECT id, memory_ids FROM pending_review"):
            self._rows = [dict(r) for r in self._s.pending_review.values()]
            return
        if norm.startswith("SELECT * FROM pending_review WHERE id = %s"):
            r = self._s.pending_review.get(int(params[0]))
            if r and ("status = 'pending'" not in norm or r["status"] == "pending"):
                self._rows = [dict(r)]
            else:
                self._rows = []
            return
        if norm.startswith("SELECT * FROM pending_review WHERE status = 'pending'"):
            self._rows = [
                dict(r) for r in self._s.pending_review.values() if r["status"] == "pending"
            ]
            return
        if norm.startswith("SELECT * FROM pending_review ORDER BY id DESC"):
            self._rows = [dict(r) for r in reversed(list(self._s.pending_review.values()))]
            return
        if norm.startswith("UPDATE pending_review SET status ="):
            if len(params) == 2:
                ts, fid = params
                self._s.pending_review[int(fid)].update(status="obsolete", resolved_at=ts)
            elif "status = 'resolved'" in norm:
                ts, by, note, fid = params
                self._s.pending_review[int(fid)].update(
                    status="resolved", resolved_at=ts, resolved_by=by, resolution_note=note
                )
            else:
                status, ts, by, note, fid = params
                self._s.pending_review[int(fid)].update(
                    status=status, resolved_at=ts, resolved_by=by, resolution_note=note
                )
            self._rows = []
            return
        if norm.startswith("DELETE FROM pending_review WHERE id = %s"):
            self._s.pending_review.pop(int(params[0]), None)
            self._rows = []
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
        if norm.startswith("SELECT memory_id FROM ingest_log WHERE ref_hash = %s"):
            rec = self._s.ingest_log.get(str(params[0]))
            self._rows = [{"memory_id": rec["memory_id"]}] if rec else []
            return
        if norm.startswith("INSERT INTO ingest_log"):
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
        if norm.startswith("UPDATE ingest_log SET memory_id = NULL WHERE memory_id = %s"):
            for r in self._s.ingest_log.values():
                if r.get("memory_id") == params[0]:
                    r["memory_id"] = None
            self._rows = []
            return
        if norm.startswith("INSERT INTO feedback"):
            self._s.feedback.append(
                {
                    "created_at": params[0],
                    "rating": params[1],
                    "about": params[2],
                    "confidence": params[3],
                    "memory_id": params[4],
                    "note": params[5],
                    "written_by": params[6],
                }
            )
            self._rows = []
            return
        if norm.startswith("DELETE FROM feedback WHERE memory_id = %s"):
            self._s.feedback = [f for f in self._s.feedback if f.get("memory_id") != params[0]]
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
                        "id": len(self._s.rejected_values) + 1,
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
            self._rows = []
            return
        if norm.startswith("DELETE FROM rejected_values WHERE memory_id = %s"):
            self._s.rejected_values = [
                r for r in self._s.rejected_values if r.get("memory_id") != params[0]
            ]
            self._rows = []
            return
        if norm.startswith("SELECT m.source_bot, m.provenance, m.sensitivity"):
            self._rows = [
                {
                    "source_bot": r.get("source_bot"),
                    "provenance": r.get("provenance"),
                    "sensitivity": r.get("sensitivity"),
                    "no_vec": r.get("embedding") is None,
                }
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and _row_visible_for_test(r, norm, params)
            ]
            return
        if norm.startswith("SELECT pg_database_size("):
            self._rows = [{"sz": 4096}]
            return
        if norm.startswith("SELECT memory_ids, ref FROM auto_changes"):
            self._rows = [
                {"memory_ids": r.get("memory_ids"), "ref": r.get("ref")}
                for r in self._s.auto_changes.values()
                if r.get("kind") in ("summary_built", "summary_unfolded")
            ]
            return
        if norm.startswith("SELECT * FROM auto_changes WHERE key = %s"):
            ac = self._s.auto_changes.get(str(params[0]))
            self._rows = [dict(ac)] if ac else []
            return
        if norm.startswith("SELECT * FROM auto_changes"):
            rows = list(reversed(list(self._s.auto_changes.values())))
            if "WHERE kind = %s" in norm:
                rows = [r for r in rows if r["kind"] == params[0]]
            self._rows = rows
            return
        if norm.startswith("SELECT id, memory_ids, ref FROM auto_changes"):
            self._rows = [dict(r) for r in self._s.auto_changes.values()]
            return
        if norm.startswith("UPDATE auto_changes SET undone_at"):
            stamp, by, key = params
            self._s.auto_changes[str(key)].update(undone_at=stamp, undone_by=by)
            self._rows = []
            return
        if norm.startswith("DELETE FROM auto_changes WHERE id = %s"):
            target_id = int(params[0])
            self._s.auto_changes = {
                k: v for k, v in self._s.auto_changes.items() if int(v["id"]) != target_id
            }
            self._rows = []
            return
        if norm.startswith("SELECT name FROM entities WHERE id = %s"):
            e = self._s.entities.get(str(params[0]))
            self._rows = [{"name": e["name"]}] if e else []
            return
        if norm.startswith("SELECT id, subject_key FROM rejected_values"):
            self._rows = [
                {"id": r["id"], "subject_key": r.get("subject_key")}
                for r in self._s.rejected_values
            ]
            return
        if norm.startswith("DELETE FROM rejected_values WHERE id = %s"):
            rid = params[0]
            self._s.rejected_values = [
                r for r in self._s.rejected_values if r.get("id") != rid
            ]
            self._rows = []
            return
        if norm.startswith("DELETE FROM summary_state WHERE scope = %s OR scope LIKE"):
            exact_s, pref_s, proj_exact_s, proj_pref_s = (str(p) for p in params)

            def _sql_like_match(val: str, pat: str) -> bool:
                import re as _re

                rx = "^"
                i = 0
                while i < len(pat):
                    ch = pat[i]
                    if ch == "\\" and i + 1 < len(pat):
                        rx += _re.escape(pat[i + 1])
                        i += 2
                    elif ch == "%":
                        rx += ".*"
                        i += 1
                    elif ch == "_":
                        rx += "."
                        i += 1
                    else:
                        rx += _re.escape(ch)
                        i += 1
                rx += "$"
                return _re.match(rx, val) is not None

            self._s.summary_state = {
                k: v
                for k, v in self._s.summary_state.items()
                if not (
                    k == exact_s
                    or _sql_like_match(k, pref_s)
                    or _sql_like_match(k, proj_exact_s)
                    or _sql_like_match(k, proj_pref_s)
                )
            }
            self._rows = []
            return
        if norm.startswith("DELETE FROM summary_state WHERE scope = %s"):
            target_scope = str(params[0])
            self._s.summary_state.pop(target_scope, None)
            self._rows = []
            return
        if norm.startswith("DELETE FROM summary_state WHERE summary_id = %s"):
            target_sid = str(params[0])
            self._s.summary_state = {
                k: v for k, v in self._s.summary_state.items() if v.get("summary_id") != target_sid
            }
            self._rows = []
            return
        if norm.startswith("DELETE FROM summary_state"):
            eid = str(params[2]).removeprefix("entity:")
            self._s.summary_state = {
                k: v for k, v in self._s.summary_state.items() if eid not in k
            }
            self._rows = []
            return
        raise AssertionError(f"Unexpected SQL: {norm}")

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FullPgConn:
    def __init__(self, state: _FullPgState) -> None:
        self._s = state
        self._locked = [False]

    def cursor(self) -> _FullPgCursor:
        return _FullPgCursor(self._s, self._locked)

    def _release(self) -> None:
        if self._locked[0]:
            self._locked[0] = False
            self._s._xact_lock.release()

    def commit(self) -> None:
        self._release()

    def rollback(self) -> None:
        self._release()

    def close(self) -> None:
        self._release()


class _Emb3(EmbeddingService):
    dimension: int = 3

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [np.array([0.2, 0.4, 0.8], dtype=np.float32) for _ in texts]


def test_postgres_schema_v100_upgrade_tables_and_columns() -> None:
    assert POSTGRES_SCHEMA_SQL == postgres_schema_sql(384)
    for token in (
        "use_count INTEGER NOT NULL DEFAULT 0",
        "last_used_at TEXT",
        "CREATE TABLE IF NOT EXISTS pending_review",
        "CREATE TABLE IF NOT EXISTS audit_runs",
        "CREATE TABLE IF NOT EXISTS ingest_log",
        "CREATE TABLE IF NOT EXISTS feedback",
        "CREATE TABLE IF NOT EXISTS auto_changes",
        "CREATE TABLE IF NOT EXISTS summary_state",
        "CREATE TABLE IF NOT EXISTS rejected_values",
    ):
        assert token in POSTGRES_SCHEMA_SQL


def test_postgres_full_26_tool_runtime_and_compliance_parity() -> None:
    state = _FullPgState()
    emb = _Emb3(model_name="emb3", enabled=True, _model=object(), provider="fastembed")
    pg = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb,
        connect_fn=lambda _u: _FullPgConn(state),
        init_schema=True,
        vector_dim=3,
    )
    assert isinstance(pg, StorageBackend)
    assert pg.db_path is None
    assert pg.database_present() is True
    assert pg.probe_ready() is True
    assert any("ALTER TABLE memories ADD COLUMN IF NOT EXISTS use_count" in q[0] for q in state.queries)

    limited = ClientPolicy(
        client_id="limited",
        allowed_bots=frozenset({"claude-code"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=False,
        tools_denied=frozenset(),
        projects=frozenset({"alpha"}),
        teams=frozenset({"eng"}),
    )
    install_policies({"fleet": FLEET_DEFAULT, "limited": limited})
    try:
        # Entities: add, update, list, about, timeline + hidden-row _can_view_entity invariance.
        ent = pg.add_entity("Alpha Service", "thing", aliases=["alpha-svc"], description="Main API")
        eid = ent["id"]
        upd = pg.update_entity(eid, add_aliases=["primary-api"], dry_run=False)
        assert "primary-api" in upd["entity"]["aliases"]
        m_pub = pg.remember_detailed(
            "Alpha Service runs on port 8080",
            "fact",
            "claude-code",
            entities=[eid],
            subject="alpha",
            tags=["goal"],
            write_scope=WriteScope("project", "alpha"),
            principal="alice",
        )["id"]
        m_hidden_ent = pg.add_entity("Secret Clinic", "org")["id"]
        m_med = pg.remember_detailed(
            "Medical record at clinic",
            "fact",
            "robin",
            entities=[m_hidden_ent],
            sensitivity="medical",
        )["id"]
        assert m_med in state.memories
        # Superseded-only entity must not be visible to limited client either (#183 note).
        m_sup_ent = pg.add_entity("Old Vendor", "org")["id"]
        m_old = pg.remember_detailed(
            "Old vendor fact", "fact", "claude-code", entities=[m_sup_ent]
        )["id"]
        state.memories[m_old]["superseded_by"] = m_pub
        vis_eids = {e["id"] for e in pg.list_entities(viewer="claude-code", client_id="limited")}
        assert eid in vis_eids
        assert m_hidden_ent not in vis_eids
        assert m_sup_ent not in vis_eids

        ab = pg.about(eid, viewer="claude-code", client_id="limited")
        assert ab["counts"]["active"] == 1
        tl = pg.timeline(subject=eid, viewer="claude-code", client_id="limited")
        assert tl["match"] == "entity" and tl["count"] == 1
        tl_hidden = pg.timeline(subject=m_hidden_ent, viewer="claude-code", client_id="limited")
        assert tl_hidden["match"] == "subject" and tl_hidden["count"] == 0 and tl_hidden["events"] == []

        # Audit, review_queue, resolve_review, review_cards, answer_card.
        pg.remember_detailed(
            "Deploy alpha on Tuesday",
            "rule",
            "robin",
            subject="alpha",
            provenance="owner_words",
            write_scope=WriteScope("project", "alpha"),
        )
        pg.remember_detailed(
            "Deploy alpha on Friday",
            "rule",
            "robin",
            subject="alpha",
            provenance="owner_words",
            write_scope=WriteScope("project", "alpha"),
        )
        run = pg.run_audit(trigger="tool", viewer="robin")
        assert run["found"] >= 1 and run["new"] >= 1
        q = pg.review_queue(status="pending", viewer="robin")
        assert q["items"]
        cards = pg.review_cards(limit=5, viewer="robin")
        assert cards["cards"] and cards["pending_cards"] >= 1
        cid = cards["cards"][0]["card_id"]

        # ask / brief / bubble with frozen keys and cursor round-trip.
        asked = pg.ask("deploy alpha", viewer="robin")
        for key in ("status", "confidence", "answered", "why", "current", "earlier", "related", "also", "sources", "warnings"):
            assert key in asked
        assert asked["disputed"] is True
        briefed = pg.brief(viewer="robin", topic="alpha")
        for key in ("status", "rules", "recent", "open_cards", "warnings"):
            assert key in briefed
        with call_scope(project="alpha", team="eng"):
            bub = pg.bubble(project="alpha", topic="alpha", viewer="robin", client_id="fleet")
            assert bub["version"] == 1 and bub["core"] and bub["details"]
            bub_same = pg.bubble(
                project="alpha", topic="alpha", viewer="robin", client_id="fleet", since=bub["cursor"]
            )
            assert bub_same["mode"] == "unchanged"

        # Non-owner cannot answer card replacing governed owner rules.
        with pytest.raises(ValueError, match="owner-level"):
            pg.answer_card(cid, "pick_1", "claude-code", client_id="limited")
        ans = pg.answer_card(cid, "pick_1", "robin", client_id="fleet")
        assert ans["flags_closed"] == 1 and ans["memories_replaced"] == 1

        # Sensitivity, feedback, receipts, undo.
        sens_res = pg.set_sensitivity(m_pub, "internal", as_bot="robin")
        assert sens_res["sensitivity"] == "internal"
        assert pg.feedback("right", "ask", confidence="sure", memory_id=m_pub, note="accurate")["ok"] is True
        state.memories[m_pub]["superseded_by"] = m_med
        state.auto_changes["rcpt-1"] = {
            "id": 1,
            "key": "rcpt-1",
            "created_at": "2026-01-01T00:00:00+00:00",
            "kind": "goal_superseded",
            "description": "Replaced goal",
            "memory_ids": json.dumps([m_pub]),
            "ref": json.dumps({"old_id": m_pub, "new_id": m_med}),
            "actor": "system",
            "undone_at": None,
            "undone_by": None,
        }
        assert pg.receipts(viewer="robin")["total"] == 1
        assert pg.undo("rcpt-1", client_id="fleet")["undone"] is True
        assert state.memories[m_pub]["superseded_by"] is None

        # Ingest, markdown bullets, backfill, note_use, gauges, unregistered_author_count.
        ing = pg.ingest(
            [{"content": "Ingested note one", "source_bot": "claude-code", "source_ref": "doc:1"}],
            default_bot="claude-code",
        )
        assert ing["imported"] == 1
        ing2 = pg.ingest(
            [{"content": "Ingested note one", "source_bot": "claude-code", "source_ref": "doc:1"}],
            default_bot="claude-code",
        )
        assert ing2["already_ingested"] == 1
        md_ids = pg.import_markdown_bullets("- Bullet A\n* Bullet B\nplain text", {"source_bot": "claude-code"})
        assert len(md_ids) == 2
        pg.note_use([m_pub])
        assert state.memories[m_pub]["use_count"] == 1
        no_vec_id = pg.remember_detailed("Needs vector", "fact", "claude-code")["id"]
        state.memories[no_vec_id]["embedding"] = None
        assert pg.metrics_gauges()[1] == 1
        bf = pg.backfill_embeddings()
        assert bf["embedded"] == 1 and bf["remaining"] == 0
        assert pg.unregistered_author_count() == 0

        # Legal hold authorization, expiry, retention (governed note=1 & folded preserved).
        with pytest.raises(PermissionError):
            pg.set_legal_hold(m_pub, True, reason="unauthorized", client_id="limited", actor_bot="claude-code")
        assert pg.set_legal_hold(m_pub, True, reason="hold-1")["legal_hold"] is True
        assert pg.list_audit_events(action="legal_hold_set")
        old_note = pg.remember_detailed(
            "Old note", "note", "claude-code", created_at="2020-01-01T00:00:00+00:00"
        )["id"]
        gov_note = pg.remember_detailed(
            "Old governed owner note",
            "note",
            "robin",
            provenance="owner_words",
            created_at="2020-01-01T00:00:00+00:00",
        )["id"]
        folded_note = pg.remember_detailed(
            "Old folded note", "note", "claude-code", created_at="2020-01-01T00:00:00+00:00"
        )["id"]
        state.memories[folded_note]["hidden_by"] = "sum-1"
        ret = pg.apply_retention_policy(note_max_days=30, today=date(2026, 1, 1))
        assert ret["notes_retired"] == 1
        assert state.memories[old_note]["forgotten_at"] is not None
        assert state.memories[gov_note]["forgotten_at"] is None
        assert state.memories[folded_note]["forgotten_at"] is None

        # Cross-module compliance delegation matches apply_retention_policy(note_days=...) contract.
        from recallkeeper_mcp import compliance

        ret_via_comp = compliance.apply_retention_policy(pg, note_max_days=30, dry_run=True)
        assert ret_via_comp["dry_run"] is True

        exp_id = pg.remember_detailed(
            "Expiring fact",
            "fact",
            "claude-code",
            write_scope=WriteScope("shared", None, expires_at="2025-01-01T00:00:00+00:00"),
        )["id"]
        assert pg.count_expired_due("2026-01-01T00:00:00+00:00") == 1
        assert pg.expire_due("2026-01-01T00:00:00+00:00") == 1
        assert state.memories[exp_id]["forgotten_at"] is not None

        # purge_subject refuses legal hold; succeeds after clear and scrubs aux tables.
        with pytest.raises(ValueError, match="legal hold"):
            pg.purge_subject(principal="alice", dry_run=False)
        pg.set_legal_hold(m_pub, False, reason="released")
        state.summary_state[f"project:alpha:series:{eid}:x"] = {"scope": f"project:alpha:series:{eid}:x"}
        dry = pg.purge_subject(entity=eid, principal="alice", dry_run=True)
        assert dry["dry_run"] is True and dry["matched"] >= 1
        done = pg.purge_subject(entity=eid, principal="alice", dry_run=False)
        assert done["purged"] >= 1 and done["entity_deleted"] is True
        assert state.summary_state == {}
        assert m_pub not in state.memories
        assert pg.verify_audit_chain()["ok"] is True

        # hard_purge_detailed relinks predecessors cleanly.
        c1 = pg.remember_detailed("Chain 1", "fact", "claude-code")["id"]
        c2 = pg.supersede_detailed(c1, "Chain 2", "claude-code")["id"]
        c3 = pg.supersede_detailed(c2, "Chain 3", "claude-code")["id"]
        hp = pg.hard_purge_detailed(c2)
        assert hp["purged"] is True
        assert state.memories[c1]["superseded_by"] == c3

        # Lifecycle hooks are safe no-ops on Postgres.
        pg.start_embedding_maintenance(allow_download=False)
        pg.start_use_flush()
        pg.checkpoint("PASSIVE")
        pg.stop_embedding_maintenance()
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        pg.close()
    assert pg.database_present() is False
    assert pg.probe_ready() is False


def test_postgres_hidden_conflict_flag_and_principal_purge_with_missing_entity() -> None:
    state = _FullPgState()
    emb = _Emb3(model_name="emb3", enabled=True, _model=object(), provider="fastembed")
    pg = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb,
        connect_fn=lambda _u: _FullPgConn(state),
        init_schema=True,
        vector_dim=3,
    )
    limited = ClientPolicy(
        client_id="res-tok",
        allowed_bots=frozenset({"claude-code"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=False,
        tools_denied=frozenset(),
        projects=frozenset({"alpha"}),
    )
    install_policies({"fleet": FLEET_DEFAULT, "res-tok": limited})
    try:
        norm_id = pg.remember_detailed(
            "Clinic visit scheduled Monday",
            "fact",
            "claude-code",
            write_scope=WriteScope("project", "alpha"),
            principal="bob",
        )["id"]
        med_id = pg.remember_detailed(
            "Clinic visit medical diagnosis",
            "fact",
            "robin",
            sensitivity="medical",
            write_scope=WriteScope("project", "alpha"),
        )["id"]
        # Conflict flag pairs a normal row with a hidden medical row.
        state.pending_review[99] = {
            "id": 99,
            "fingerprint": "fp-hidden-99",
            "flag_type": "conflict",
            "severity": "warning",
            "entity_id": None,
            "memory_ids": json.dumps([norm_id, med_id]),
            "summary": "HIDDEN MEDICAL CONFLICT DETAIL",
            "detail": "{}",
            "status": "pending",
            "created_at": "2026-01-01T00:00:00+00:00",
            "last_seen_at": "2026-01-01T00:00:00+00:00",
            "first_run_id": 1,
            "last_run_id": 1,
        }
        # ask() must not leak hidden conflict status or summary to res-tok.
        asked = pg.ask("clinic visit", viewer="claude-code", client_id="res-tok")
        assert asked["disputed"] is False
        assert asked["dispute"] is None
        assert asked["confidence"] != "uncertain"

        # bubble() must neither leak hidden conflict flags nor query pending_review when review_cards is denied.
        bub_res = pg.bubble(
            project="alpha", topic="clinic visit", viewer="claude-code", client_id="res-tok"
        )
        assert not any(item["unresolved"] for item in bub_res["details"])
        assert bub_res["follow_up"] is None or "unresolved" not in bub_res["follow_up"]
        q_before = len(state.queries)
        bub_denied = pg.bubble(
            project="alpha",
            topic="clinic visit",
            viewer="claude-code",
            client_id="res-tok",
            denied=frozenset({"review_cards"}),
        )
        assert not any("pending_review" in q[0] for q in state.queries[q_before:])
        assert bub_denied["follow_up"] is None or "unresolved" not in bub_denied["follow_up"]

        # purge_subject() must still purge matching principal rows when entity does not exist,
        # and remove summary_state rows referencing purged summary_ids.
        summ_id = pg.remember_detailed("Bob summary", "note", "system", tags=["summary"])["id"]
        state.memories[norm_id]["hidden_by"] = summ_id
        state.summary_state["series:bob:1"] = {"scope": "series:bob:1", "summary_id": summ_id}
        res = pg.purge_subject(entity="already-deleted-org", principal="bob", dry_run=False)
        assert res["purged"] == 2 and res["summaries_purged"] == 1
        assert norm_id not in state.memories
        assert summ_id not in state.memories
        assert "series:bob:1" not in state.summary_state
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        pg.close()


def test_postgres_w5b_purge_escape_answer_replace_self_cycle_and_single_read_conn() -> None:
    state = _FullPgState()
    emb = _Emb3(model_name="emb3", enabled=True, _model=object(), provider="fastembed")
    pg = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb,
        connect_fn=lambda _u: _FullPgConn(state),
        init_schema=True,
        vector_dim=3,
        pool_max_size=4,
    )
    limited = ClientPolicy(
        client_id="lim-w5b",
        allowed_bots=frozenset({"claude-code"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=False,
        tools_denied=frozenset(),
    )
    install_policies({"fleet": FLEET_DEFAULT, "lim-w5b": limited})
    try:
        # 1. purge_subject escapes LIKE wildcards, scrubs exact series/name/rejected_values/auto_changes.
        state.entities["a_b"] = {
            "id": "a_b",
            "name": "Alpha Beta Org",
            "type": "org",
            "aliases": "[]",
            "description": "",
            "created_at": "2026-01-01T00:00:00+00:00",
            "source": "manual",
        }
        m_ab = pg.remember_detailed("A_B note", "fact", "claude-code", entities=["a_b"])["id"]
        state.summary_state["series:a_b"] = {"scope": "series:a_b", "summary_id": None}
        state.summary_state["series:a_b:1"] = {"scope": "series:a_b:1", "summary_id": None}
        state.summary_state["project:p1:series:a_b"] = {"scope": "project:p1:series:a_b", "summary_id": None}
        state.summary_state["series:axb:1"] = {"scope": "series:axb:1", "summary_id": None}
        state.summary_state["entity:alpha beta org"] = {"scope": "entity:alpha beta org", "summary_id": None}
        state.rejected_values.append(
            {"id": 10, "memory_id": None, "subject_key": json.dumps({"entities": ["a_b"]})}
        )
        state.rejected_values.append(
            {"id": 11, "memory_id": None, "subject_key": json.dumps({"entities": ["other"]})}
        )
        state.auto_changes["ac-folded"] = {
            "id": 1,
            "key": "ac-folded",
            "created_at": "2026-01-01T00:00:00+00:00",
            "kind": "summary_built",
            "description": "built",
            "memory_ids": "[]",
            "ref": json.dumps({"folded": [m_ab]}),
            "actor": "system",
            "undone_at": None,
            "undone_by": None,
        }
        res_p = pg.purge_subject(entity="a_b", dry_run=False)
        assert res_p["purged"] == 1 and res_p["entity_deleted"] is True
        assert "series:axb:1" in state.summary_state
        for removed in ("series:a_b", "series:a_b:1", "project:p1:series:a_b", "entity:alpha beta org"):
            assert removed not in state.summary_state
        assert [r["id"] for r in state.rejected_values] == [11]
        assert "ac-folded" not in state.auto_changes

        # 2. answer_card(choice="replace") with duplicate text of m1 must NOT self-supersede m1.
        m1 = pg.remember_detailed("Duplicate rule text", "rule", "robin", provenance="owner_words")["id"]
        m2 = pg.remember_detailed("Other rule text", "rule", "robin", provenance="owner_words")["id"]
        state.pending_review[5] = {
            "id": 5,
            "fingerprint": "fp-self-5",
            "flag_type": "conflict",
            "severity": "warning",
            "entity_id": None,
            "memory_ids": json.dumps([m1, m2]),
            "summary": "conflict",
            "detail": "{}",
            "status": "pending",
            "created_at": "2026-01-01T00:00:00+00:00",
            "last_seen_at": "2026-01-01T00:00:00+00:00",
            "first_run_id": 1,
            "last_run_id": 1,
        }
        ans = pg.answer_card("pg-5", "replace", "robin", new_text="Duplicate rule text", provenance="owner_words")
        assert ans["memories_replaced"] == 1
        assert state.memories[m1]["superseded_by"] is None
        assert state.memories[m2]["superseded_by"] == m1

        # 3. review_queue, review_cards, and receipts execute _flag_visible on one read conn.
        real_acquire = pg.pool.acquire
        checkouts = [0]

        def _counting_acquire(timeout: float | None = None) -> Any:
            checkouts[0] += 1
            return real_acquire(timeout=timeout)

        pg.pool.acquire = _counting_acquire
        state.pending_review[6] = {
            "id": 6,
            "fingerprint": "fp-vis-6",
            "flag_type": "duplicate",
            "severity": "warning",
            "entity_id": None,
            "memory_ids": json.dumps([m1]),
            "summary": "s",
            "detail": "{}",
            "status": "pending",
            "created_at": "2026-01-01T00:00:00+00:00",
            "last_seen_at": "2026-01-01T00:00:00+00:00",
            "first_run_id": 1,
            "last_run_id": 1,
        }
        state.auto_changes["rcpt-vis"] = {
            "id": 2,
            "key": "rcpt-vis",
            "created_at": "2026-01-01T00:00:00+00:00",
            "kind": "goal_superseded",
            "description": "d",
            "memory_ids": json.dumps([m1]),
            "ref": "{}",
            "actor": "system",
            "undone_at": None,
            "undone_by": None,
        }
        for call in (
            lambda: pg.review_queue(viewer="claude-code", client_id="lim-w5b"),
            lambda: pg.review_cards(viewer="claude-code", client_id="lim-w5b"),
            lambda: pg.receipts(viewer="claude-code", client_id="lim-w5b"),
        ):
            checkouts[0] = 0
            call()
            assert checkouts[0] == 1

        # 4. hard_purge_detailed cleans feedback/summary_state/auto_changes while keeping rejected_values tombstone (R3-d1).
        state.feedback.append({"memory_id": m2, "rating": "wrong"})
        state.rejected_values.append({"id": 12, "memory_id": m2, "subject_key": None})
        state.summary_state["sum-m2"] = {"scope": "sum-m2", "summary_id": m2}
        state.auto_changes["ac-m2"] = {
            "id": 3,
            "key": "ac-m2",
            "created_at": "2026-01-01T00:00:00+00:00",
            "kind": "owner_update",
            "description": "d",
            "memory_ids": "[]",
            "ref": json.dumps({"replaced": m2}),
            "actor": "system",
            "undone_at": None,
            "undone_by": None,
        }
        pg.hard_purge_detailed(m2)
        assert not any(f.get("memory_id") == m2 for f in state.feedback)
        assert any(r.get("memory_id") == m2 for r in state.rejected_values)
        assert "sum-m2" not in state.summary_state
        assert "ac-m2" not in state.auto_changes
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        pg.close()
