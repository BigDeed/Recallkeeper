"""Regression tests for v1.0.1 Wave 2 Medium storage fixes (M11-M13, M16-M24)."""

from __future__ import annotations

import json
import socket
import threading
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.embeddings import (
    EmbeddingService,
    _HttpEmbeddingModel,
    _validate_http_url,
)
from recallkeeper_mcp.postgres_backend import (
    PostgresMemoryStore,
    _format_vector_literal,
    postgres_schema_sql,
)
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import MemoryStore


class _Emb3(EmbeddingService):
    dimension: int = 3

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [np.array([0.2, 0.4, 0.8], dtype=np.float32) for _ in texts]


class _PgW2State:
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
        self._next_flag = 1
        self._next_run = 1
        self._next_seq = 1


class _PgW2Cursor:
    def __init__(self, state: _PgW2State) -> None:
        self._s = state
        self._rows: list[dict[str, Any]] = []
        self.rowcount = -1

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        self.rowcount = -1
        if norm.startswith("CREATE EXTENSION") or norm.startswith("ALTER TABLE memories ADD COLUMN"):
            self._rows = []
            return
        if norm.startswith("SELECT pg_advisory_xact_lock("):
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
            seq = self._s._next_seq
            self._s._next_seq += 1
            cols = [c.strip() for c in norm.split("(", 1)[1].split(")", 1)[0].split(",")]
            rec = dict(zip(cols, params, strict=False))
            rec["seq"] = seq
            self._s.audit_log.append(rec)
            self._rows = [{"seq": seq}]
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
        if norm.startswith("SELECT name FROM entities WHERE id = %s"):
            e = self._s.entities.get(str(params[0]))
            self._rows = [{"name": e["name"]}] if e else []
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
        if norm.startswith("DELETE FROM entities WHERE id = %s"):
            self._s.entities.pop(str(params[0]), None)
            self._rows = []
            return
        if norm.startswith("SELECT entity_id FROM memory_entities WHERE memory_id = %s"):
            mid = str(params[0])
            self._rows = [{"entity_id": e} for m, e, _s in self._s.memory_entities if m == mid]
            return
        if norm.startswith("INSERT INTO memory_entities"):
            pair = (str(params[0]), str(params[1]))
            if not any((m, e) == pair for m, e, _s in self._s.memory_entities):
                self._s.memory_entities.append((pair[0], pair[1], str(params[2])))
            self._rows = []
            return
        if norm.startswith("SELECT id, superseded_by, legal_hold FROM memories WHERE id = %s"):
            r = self._s.memories.get(str(params[0]))
            self._rows = (
                [{"id": r["id"], "superseded_by": r.get("superseded_by"), "legal_hold": r.get("legal_hold", 0)}]
                if r is not None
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
        if norm.startswith("SELECT * FROM memories WHERE id = %s"):
            r = self._s.memories.get(str(params[0]))
            self._rows = [dict(r)] if r else []
            return
        if norm.startswith("SELECT * FROM memories WHERE principal = %s"):
            self._rows = [dict(r) for r in self._s.memories.values() if r.get("principal") == params[0]]
            return
        if norm.startswith("SELECT * FROM memories WHERE forgotten_at IS NULL"):
            rows = [dict(r) for r in self._s.memories.values() if r.get("forgotten_at") is None]
            if "AND superseded_by IS NULL" in norm:
                rows = [r for r in rows if r.get("superseded_by") is None]
            if "AND hidden_by IS NULL" in norm:
                rows = [r for r in rows if r.get("hidden_by") is None]
            if "AND legal_hold = 0" in norm:
                rows = [r for r in rows if not r.get("legal_hold")]
            self._rows = rows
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
            ]
            return
        if norm.startswith("SELECT m.* FROM memories m JOIN memory_entities"):
            eid = str(params[0])
            linked = {m for m, e, _s in self._s.memory_entities if e == eid}
            self._rows = [dict(r) for mid, r in self._s.memories.items() if mid in linked]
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
        if norm.startswith("UPDATE memories SET superseded_by = NULL WHERE id = %s AND superseded_by = %s"):
            r = self._s.memories.get(str(params[0]))
            if r is not None and r.get("superseded_by") == params[1]:
                r["superseded_by"] = None
                self.rowcount = 1
            else:
                self.rowcount = 0
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET superseded_by = %s WHERE superseded_by = %s"):
            for r in self._s.memories.values():
                if r.get("superseded_by") == params[1]:
                    r["superseded_by"] = params[0]
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET superseded_by = %s WHERE id = %s"):
            new_id, old_id = str(params[0]), str(params[1])
            r = self._s.memories.get(old_id)
            if (
                r is not None
                and (r.get("superseded_by") is None or r.get("superseded_by") == new_id)
                and r.get("forgotten_at") is None
                and not r.get("legal_hold")
            ):
                r["superseded_by"] = new_id
                self.rowcount = 1
            else:
                self.rowcount = 0
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET sensitivity = %s"):
            r = self._s.memories.get(str(params[2]))
            if r is not None:
                r["sensitivity"] = params[0]
                r["sensitivity_source"] = params[1]
                self.rowcount = 1
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET hidden_by = NULL WHERE hidden_by = %s"):
            for r in self._s.memories.values():
                if r.get("hidden_by") == params[0]:
                    r["hidden_by"] = None
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET forgotten_at = %s") and "WHERE id IN (" in norm:
            stamp, reason = params[0], params[1]
            for mid in params[2:]:
                r = self._s.memories.get(str(mid))
                if r is not None and r.get("forgotten_at") is None and not r.get("legal_hold"):
                    r["forgotten_at"] = stamp
                    r["forget_reason"] = reason
            self._rows = []
            return
        if norm.startswith("UPDATE memories SET forgotten_at = %s"):
            stamp, reason, wb, mid = params
            r = self._s.memories.get(str(mid))
            if r is not None and r.get("forgotten_at") is None and not r.get("legal_hold"):
                r["forgotten_at"] = stamp
                r["forget_reason"] = reason
                r["forget_written_by"] = wb
                self.rowcount = 1
            else:
                self.rowcount = 0
            self._rows = []
            return
        if norm.startswith("DELETE FROM memories WHERE id = %s"):
            self._s.memories.pop(str(params[0]), None)
            self._rows = []
            return
        if norm.startswith("SELECT COUNT(*) AS total"):
            vals = list(self._s.memories.values())
            active = [
                r
                for r in vals
                if not r.get("forgotten_at") and not r.get("superseded_by") and not r.get("hidden_by")
            ]
            self._rows = [{"total": len(vals), "active": len(active)}]
            return
        if norm.startswith("SELECT CASE WHEN m.note = 1 THEN 'note'"):
            counts: dict[str, int] = {}
            for r in self._s.memories.values():
                if r.get("forgotten_at") is None:
                    k = "note" if r.get("note") else str(r["kind"])
                    counts[k] = counts.get(k, 0) + 1
            self._rows = [{"kind": k, "cnt": v} for k, v in counts.items()]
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
                if r.get("forgotten_at") is None
            ]
            return
        if norm.startswith("SELECT pg_database_size("):
            self._rows = [{"sz": 8192}]
            return
        if norm == "SELECT COUNT(*) AS cnt FROM entities":
            self._rows = [{"cnt": len(self._s.entities)}]
            return
        if norm == "SELECT COUNT(*) AS cnt FROM memory_entities":
            self._rows = [{"cnt": len(self._s.memory_entities)}]
            return
        if norm.startswith("SELECT COUNT(DISTINCT me.entity_id)"):
            self._rows = [{"cnt": len({e for _m, e, _s in self._s.memory_entities})}]
            return
        if norm.startswith("SELECT COUNT(*) AS cnt FROM memory_entities me JOIN memories m"):
            self._rows = [{"cnt": len(self._s.memory_entities)}]
            return
        if norm.startswith("INSERT INTO audit_runs"):
            rid = self._s._next_run
            self._s._next_run += 1
            self._s.audit_runs[rid] = {"id": rid}
            self._rows = [{"id": rid}]
            return
        if norm.startswith("UPDATE audit_runs"):
            self._rows = []
            return
        if norm.startswith("SELECT * FROM audit_runs ORDER BY id DESC LIMIT 1"):
            self._rows = []
            return
        if norm.startswith("SELECT id, status FROM pending_review WHERE fingerprint = %s"):
            fp = str(params[0])
            self._rows = [
                {"id": r["id"], "status": r["status"]}
                for r in self._s.pending_review.values()
                if r["fingerprint"] == fp
            ][:1]
            return
        if norm.startswith("INSERT INTO pending_review"):
            fid = self._s._next_flag
            self._s._next_flag += 1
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
        if norm.startswith("SELECT id, fingerprint, memory_ids FROM pending_review"):
            self._rows = [dict(r) for r in self._s.pending_review.values() if r["status"] == "pending"]
            return
        if norm.startswith("SELECT * FROM pending_review WHERE id = %s"):
            r = self._s.pending_review.get(int(params[0]))
            self._rows = [dict(r)] if r and ("status = 'pending'" not in norm or r["status"] == "pending") else []
            return
        if norm.startswith("SELECT * FROM pending_review WHERE status = 'pending'"):
            self._rows = [dict(r) for r in self._s.pending_review.values() if r["status"] == "pending"]
            return
        if norm.startswith("SELECT id, entity_id, memory_ids FROM pending_review"):
            self._rows = [dict(r) for r in self._s.pending_review.values()]
            return
        if norm.startswith("UPDATE pending_review SET status = 'resolved'"):
            ts, by, note, fid = params
            self._s.pending_review[int(fid)].update(
                status="resolved", resolved_at=ts, resolved_by=by, resolution_note=note
            )
            self._rows = []
            return
        if norm.startswith("DELETE FROM pending_review"):
            self._s.pending_review.pop(int(params[0]), None)
            self._rows = []
            return
        if norm.startswith("SELECT memory_ids, ref FROM auto_changes"):
            self._rows = [
                {"memory_ids": r.get("memory_ids"), "ref": r.get("ref")}
                for r in self._s.auto_changes.values()
                if r.get("kind") in ("summary_built", "summary_unfolded")
            ]
            return
        if norm.startswith("SELECT id, memory_ids, ref FROM auto_changes"):
            self._rows = [dict(r) for r in self._s.auto_changes.values()]
            return
        if norm.startswith("SELECT * FROM auto_changes WHERE key = %s"):
            ac = self._s.auto_changes.get(str(params[0]))
            self._rows = [dict(ac)] if ac else []
            return
        if norm.startswith("UPDATE auto_changes SET undone_at"):
            stamp, by, key = params
            self._s.auto_changes[str(key)].update(undone_at=stamp, undone_by=by)
            self._rows = []
            return
        if norm.startswith("DELETE FROM auto_changes WHERE id = %s"):
            ac_id = int(params[0])
            self._s.auto_changes = {k: v for k, v in self._s.auto_changes.items() if int(v["id"]) != ac_id}
            self._rows = []
            return
        if norm.startswith("UPDATE ingest_log SET memory_id = NULL"):
            self._rows = []
            return
        if norm.startswith("DELETE FROM feedback"):
            self._rows = []
            return
        if norm.startswith("DELETE FROM rejected_values"):
            self._s.rejected_values = [
                r for r in self._s.rejected_values if r.get("memory_id") != params[0]
            ]
            self._rows = []
            return
        if norm.startswith("DELETE FROM summary_state"):
            self._rows = []
            return
        if norm.startswith("SELECT id, subject_key FROM rejected_values"):
            self._rows = []
            return
        if norm.startswith("DELETE FROM entity_relations"):
            self._rows = []
            return
        if "m.embedding <=> %s::vector" in norm:
            self._rows = []
            return
        if "plainto_tsquery" in norm:
            self._rows = []
            return
        if norm.startswith("SELECT ref_hash, outcome, memory_id FROM ingest_log"):
            self._rows = []
            return
        raise AssertionError(f"Unexpected SQL: {norm}")

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _PgW2Conn:
    def __init__(self, state: _PgW2State) -> None:
        self._s = state

    def cursor(self) -> _PgW2Cursor:
        return _PgW2Cursor(self._s)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        return None


def _make_pg() -> tuple[_PgW2State, PostgresMemoryStore]:
    state = _PgW2State()
    emb = _Emb3(model_name="emb3", enabled=True, _model=object(), provider="fastembed")
    pg = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb,
        connect_fn=lambda _u: _PgW2Conn(state),
        init_schema=True,
        vector_dim=3,
    )
    return state, pg


def test_m11_sqlite_hard_purge_scrubs_aux_tables(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "rk.db", EmbeddingService(model_name="off", enabled=False))
    try:
        mid = store.remember("Purge target fact", "fact", "claude-code")
        store._conn.execute(
            "INSERT INTO feedback (created_at, rating, about, memory_id, written_by) "
            "VALUES ('2026-01-01T00:00:00+00:00', 'wrong', 'ask', ?, 'fleet')",
            (mid,),
        )
        store._conn.execute(
            "INSERT INTO rejected_values (key, content_hash, subject_key, memory_id, reason, created_at, created_by) "
            "VALUES ('rk-1', 'h', '{}', ?, 'bad', '2026-01-01T00:00:00+00:00', 'robin')",
            (mid,),
        )
        store._conn.execute(
            "INSERT INTO summary_state (scope, signature, built_at, summary_id) "
            "VALUES ('sum-1', 'sig', '2026-01-01T00:00:00+00:00', ?)",
            (mid,),
        )
        store._conn.execute(
            "INSERT INTO auto_changes (key, created_at, kind, description, memory_ids, ref, actor) "
            "VALUES ('ac-1', '2026-01-01T00:00:00+00:00', 'owner_update', 'd', ?, '{}', 'system')",
            (json.dumps([mid]),),
        )
        store._conn.commit()
        assert store.hard_purge_detailed(mid)["purged"] is True
        for tbl, col in (
            ("feedback", "memory_id"),
            ("summary_state", "summary_id"),
        ):
            assert store._conn.execute(f"SELECT COUNT(*) FROM {tbl} WHERE {col} = ?", (mid,)).fetchone()[0] == 0
        # R3-d1 privacy contract: hard_purge preserves rejected_values tombstone for privileged fleet writers.
        assert (
            store._conn.execute(
                "SELECT COUNT(*) FROM rejected_values WHERE memory_id = ?", (mid,)
            ).fetchone()[0]
            == 1
        )
        assert store._conn.execute("SELECT COUNT(*) FROM auto_changes WHERE key = 'ac-1'").fetchone()[0] == 0
    finally:
        store.close()


def test_m12_embeddings_ssrf_literal_and_dns_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in (
        "https://169.254.169.254/v1/embeddings",
        "http://169.254.169.254/v1/embeddings",
        "https://[::ffff:169.254.169.254]/v1/embeddings",
        "https://[fe80::1]/v1/embeddings",
        "https://0.0.0.0/v1/embeddings",
        "https://[::]/v1/embeddings",
        "https://224.0.0.1/v1/embeddings",
    ):
        url, err = _validate_http_url(bad, allow_http=True)
        assert url is None and err is not None

    # Trailing-dot loopback and RFC1918 HTTPS/allow-http remain permitted.
    assert _validate_http_url("http://localhost./v1/embeddings", allow_http=False)[1] is None
    assert _validate_http_url("https://10.0.0.5/v1/embeddings", allow_http=False)[1] is None
    assert _validate_http_url("http://192.168.1.5/v1/embeddings", allow_http=True)[1] is None

    # DNS resolving to metadata IP is blocked on live embed().
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))],
    )
    model = _HttpEmbeddingModel("https://evil.example.test/v1/embeddings", "m")
    with pytest.raises(RuntimeError, match="Blocked embedding endpoint"):
        model.embed(["hello"])


def test_m13_sqlite_embed_runs_outside_write_lock(tmp_path: Path) -> None:
    observed_locks: list[bool] = []
    store = MemoryStore(tmp_path / "rk.db", EmbeddingService(model_name="off", enabled=False))

    class _ProbeEmb(EmbeddingService):
        def embed(self, texts: list[str]) -> list[np.ndarray]:
            observed_locks.append(store._write_depth > 0)
            return [np.array([0.5, 0.5, 0.0], dtype=np.float32) for _ in texts]

    store.embeddings = _ProbeEmb(model_name="probe", enabled=True, _model=object(), provider="fastembed")
    try:
        m1 = store.remember("Old rule A", "rule", "robin", provenance="owner_words")
        observed_locks.clear()
        store.supersede_detailed(m1, "New rule B", "robin", provenance="owner_words")
        assert observed_locks == [False]

        # Pre-check rejects legal_hold before invoking embeddings.
        m2 = store.remember("Held rule", "rule", "robin", provenance="owner_words")
        store._conn.execute("UPDATE memories SET legal_hold = 1 WHERE id = ?", (m2,))
        store._conn.commit()
        observed_locks.clear()
        with pytest.raises(ValueError, match="legal hold"):
            store.supersede_detailed(m2, "Should not embed", "robin", provenance="owner_words")
        assert observed_locks == []

        # answer_card(choice="replace") also embeds outside _write_lock.
        from recallkeeper_mcp.cards import review_cards

        d1 = store.remember("Deploy Friday", "rule", "robin", subject="deploy", provenance="owner_words")
        d2 = store.remember("Deploy Monday", "rule", "robin", subject="deploy", provenance="owner_words")
        store._conn.execute(
            "INSERT INTO pending_review ("
            "fingerprint, flag_type, severity, memory_ids, summary, detail, status, created_at, last_seen_at"
            ") VALUES ('fp-m13', 'conflict', 'warning', ?, 'deploy conflict', '{}', 'pending', "
            "'2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')",
            (json.dumps(sorted([d1, d2])),),
        )
        store._conn.commit()
        cid = review_cards(store)["cards"][0]["card_id"]
        observed_locks.clear()
        store.answer_card(cid, "replace", "robin", new_text="Deploy Wednesday", provenance="owner_words")
        assert observed_locks == [False]
        assert threading.active_count() >= 1
    finally:
        store.close()


def test_m16_m17_m18_m19_m20_m21_m22_m23_m24_postgres_medium_fixes() -> None:
    state, pg = _make_pg()
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "ro": ClientPolicy(
                client_id="ro",
                allowed_bots=frozenset({"claude-code"}),
                owner_words=False,
                sensitivity_read=frozenset(),
                write=False,
                tools_denied=frozenset(),
                projects=frozenset({"alpha"}),
            ),
        }
    )
    try:
        # M21: zero-norm returns None; >2000 dim schema omits HNSW index.
        assert _format_vector_literal([0.0, 0.0, 0.0], expected_dim=3) is None
        assert "USING hnsw" in postgres_schema_sql(384)
        assert "USING hnsw" not in postgres_schema_sql(3072)
        zero_id = pg.remember_detailed("Zero vec fact", "fact", "claude-code", vector=[0.0, 0.0, 0.0])["id"]
        assert state.memories[zero_id]["embedding"] is None
        assert pg.recall("Zero vec fact", viewer="robin") == []

        # M20: supersede_detailed with identical text still updates tags/subject and supersedes old row.
        old_s = pg.remember_detailed("Same content text", "fact", "claude-code", tags=["v1"])["id"]
        sup = pg.supersede_detailed(old_s, "Same content text", "claude-code", tags=["v2"], subject="updated")
        assert sup["duplicate"] is False and sup["id"] != old_s
        assert state.memories[old_s]["superseded_by"] == sup["id"]
        assert state.memories[sup["id"]]["subject"] == "updated"

        # M19: run_audit partitions by scope/scope_key/author.
        pg.remember_detailed("Deploy alpha Tue", "rule", "robin", subject="deploy", provenance="owner_words", write_scope=WriteScope("project", "alpha"))
        pg.remember_detailed("Deploy beta Fri", "rule", "robin", subject="deploy", provenance="owner_words", write_scope=WriteScope("project", "beta"))
        pg.remember_detailed("Private A", "rule", "robin", subject="priv", provenance="owner_words", write_scope=WriteScope("private", None))
        pg.remember_detailed("Private B", "rule", "claude-code", subject="priv", provenance="owner_words", write_scope=WriteScope("private", None))
        assert pg.run_audit(viewer="robin")["new"] == 0

        # M22: review_cards populates topic, headline, question, answers, needs_text.
        c1 = pg.remember_detailed("Port 8080", "rule", "robin", subject="ports", provenance="owner_words", write_scope=WriteScope("project", "alpha"))["id"]
        c2 = pg.remember_detailed("Port 9090", "rule", "robin", subject="ports", provenance="owner_words", write_scope=WriteScope("project", "alpha"))["id"]
        state.pending_review[50] = {
            "id": 50,
            "fingerprint": "fp-50",
            "flag_type": "conflict",
            "severity": "warning",
            "memory_ids": json.dumps([c1, c2]),
            "summary": "Port conflict",
            "status": "pending",
        }
        cards = pg.review_cards(viewer="robin")["cards"]
        assert cards
        card = cards[0]
        assert card["topic"] == "ports"
        assert "disagree" in card["headline"]
        assert card["question"]
        assert len(card["answers"]) == 2
        assert card["needs_text"] == ["replace"]

        # M23: bubble raises ValueError on unauthorized project.
        with pytest.raises(ValueError, match="may not use project"):
            pg.bubble(project="beta", topic="x", viewer="claude-code", client_id="ro")

        # M17: apply_retention_policy checks superseded_by IS NULL, note created_at, and canonical keys.
        old_n = pg.remember_detailed("Old note", "note", "claude-code", created_at="2020-01-01T00:00:00+00:00", event_date="2025-12-31")["id"]
        sup_n = pg.remember_detailed("Superseded note", "note", "claude-code", created_at="2020-01-01T00:00:00+00:00")["id"]
        state.memories[sup_n]["superseded_by"] = c1
        dry_ret = pg.apply_retention_policy(note_days=30, dry_run=True, today=date(2026, 1, 1))
        assert dry_ret["notes_would_retire"] == 1 and dry_ret["events_would_retire"] == 0
        live_ret = pg.apply_retention_policy(note_days=30, dry_run=False, today=date(2026, 1, 1))
        assert live_ret["notes_retired"] == 1 and live_ret["events_retired"] == 0
        assert state.memories[old_n]["forgotten_at"] is not None
        assert state.memories[sup_n]["forgotten_at"] is None

        # M18: undo refuses missing/retired summaries and chained goal_superseded receipts.
        state.auto_changes["rcpt-sum-gone"] = {
            "id": 10,
            "key": "rcpt-sum-gone",
            "created_at": "2026-01-01T00:00:00+00:00",
            "kind": "summary_built",
            "description": "d",
            "memory_ids": "[]",
            "ref": json.dumps({"summary_id": "missing-sum"}),
            "actor": "system",
            "undone_at": None,
            "undone_by": None,
        }
        with pytest.raises(ValueError, match="already undone or retired"):
            pg.undo("rcpt-sum-gone", client_id="fleet")
        assert state.auto_changes["rcpt-sum-gone"]["undone_at"] is None

        g1 = pg.remember_detailed("Goal 1", "fact", "claude-code")["id"]
        g2 = pg.supersede_detailed(g1, "Goal 2", "claude-code")["id"]
        pg.supersede_detailed(g2, "Goal 3", "claude-code")
        state.auto_changes["rcpt-goal-chained"] = {
            "id": 11,
            "key": "rcpt-goal-chained",
            "created_at": "2026-01-01T00:00:00+00:00",
            "kind": "goal_superseded",
            "description": "d",
            "memory_ids": json.dumps([g1, g2]),
            "ref": json.dumps({"old_id": g1, "new_id": g2}),
            "actor": "system",
            "undone_at": None,
            "undone_by": None,
        }
        with pytest.raises(ValueError, match="changed again"):
            pg.undo("rcpt-goal-chained", client_id="fleet")
        assert state.auto_changes["rcpt-goal-chained"]["undone_at"] is None

        # M16: purge_subject enforces auth, discovers multi-hop + auto_changes summaries, returns keys.
        with pytest.raises(PermissionError):
            pg.purge_subject(principal="alice", dry_run=False, client_id="ro")
        p_row = pg.remember_detailed("Alice fact", "fact", "claude-code", principal="alice")["id"]
        s1 = pg.remember_detailed("Sum 1", "note", "system", tags=["summary"])["id"]
        s2 = pg.remember_detailed("Sum 2", "note", "system", tags=["summary"])["id"]
        state.memories[p_row]["hidden_by"] = s1
        state.memories[s1]["superseded_by"] = s2
        dry_p = pg.purge_subject(principal="alice", dry_run=True)
        assert dry_p["summaries_affected"] == 2 and len(dry_p["subject_hash"]) == 64
        done_p = pg.purge_subject(principal="alice", dry_run=False)
        assert done_p["summaries_affected"] == 2 and done_p["summaries_purged"] == 2
        assert len(done_p["subject_hash"]) == 64
        assert p_row not in state.memories and s1 not in state.memories and s2 not in state.memories

        # M24: stats populates all documented keys.
        st_fleet = pg.stats(viewer="robin", client_id="fleet")
        for key in ("by_bot", "by_provenance", "by_sensitivity", "embeddings_missing", "pending_review", "db_size_bytes"):
            assert key in st_fleet
        assert st_fleet["db_size_bytes"] == 8192
        assert st_fleet["embeddings_missing"] >= 1
        st_ro = pg.stats(viewer="claude-code", client_id="ro")
        assert st_ro["db_size_bytes"] is None

        # Bonus polish from #284: H02 dry_run shows downgraded kind; H06 duplicate reuse raises sensitivity.
        dry_ing = pg.ingest(
            [{"content": "Bot rule attempt", "kind": "rule", "source_ref": "pol:1", "source_bot": "claude-code"}],
            dry_run=True,
            client_id="fleet",
        )
        assert dry_ing["results"][0]["kind"] == "note"

        # Test duplicate=True reuse raising sensitivity when max_sens exceeds existing row.
        dup_norm = pg.remember_detailed(
            "Shared reuse text", "fact", "robin", provenance="owner_words", sensitivity="normal"
        )["id"]
        med_other = pg.remember_detailed("Other medical row", "fact", "robin", sensitivity="medical")["id"]
        state.pending_review[60] = {
            "id": 60,
            "fingerprint": "fp-60",
            "flag_type": "conflict",
            "severity": "warning",
            "memory_ids": json.dumps([dup_norm, med_other]),
            "summary": "s",
            "status": "pending",
        }
        pg.answer_card("pg-60", "replace", "robin", new_text="Shared reuse text", provenance="owner_words")
        assert state.memories[dup_norm]["sensitivity"] == "medical"

        # Test higher-authority upgrade inside answer_card(choice="replace") does not false-error.
        low_row = pg.remember_detailed("Upgrade me text", "fact", "claude-code", provenance="bot_inferred")["id"]
        other_row = pg.remember_detailed("Other conflict row", "fact", "claude-code", provenance="bot_inferred")["id"]
        state.pending_review[61] = {
            "id": 61,
            "fingerprint": "fp-61",
            "flag_type": "conflict",
            "severity": "warning",
            "memory_ids": json.dumps([low_row, other_row]),
            "summary": "s",
            "status": "pending",
        }
        up_res = pg.answer_card("pg-61", "replace", "robin", new_text="Upgrade me text", provenance="owner_words")
        assert up_res["memories_replaced"] == 2
        # Also confirm Postgres hard_purge_detailed preserves rejected_values tombstone (R3-d1 parity).
        hp_id = pg.remember_detailed("HP reject row", "fact", "claude-code")["id"]
        state.rejected_values.append({"id": 99, "memory_id": hp_id, "subject_key": None})
        pg.hard_purge_detailed(hp_id)
        assert any(r.get("memory_id") == hp_id for r in state.rejected_values)
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        pg.close()
