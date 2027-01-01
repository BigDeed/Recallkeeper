"""Regression tests for v1.0.0 GA Wave 1B storage, locks, embeddings, and Postgres fixes."""

from __future__ import annotations

import http.server
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recallkeeper_mcp import jsonl_io, site_profile
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.compliance import set_legal_hold
from recallkeeper_mcp.embeddings import EmbeddingService, _HttpEmbeddingModel
from recallkeeper_mcp.owner_updates import _live, apply_owner_updates
from recallkeeper_mcp.postgres_backend import (
    POSTGRES_SCHEMA_SQL,
    PostgresMemoryStore,
    _scrub_dsn,
)
from recallkeeper_mcp.receipts import undo, write_receipt
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.storage_backend import _sqlite_path_from_url
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.summaries import SUMMARY_BOT, SUMMARY_TAG, unfold


class _PgState:
    def __init__(self) -> None:
        self.memories: dict[str, dict[str, Any]] = {}
        self.entities: dict[str, dict[str, Any]] = {}
        self.memory_entities: list[tuple[str, str, str]] = []
        self.rejected_values: list[dict[str, Any]] = []
        self.audit: list[dict[str, Any]] = []
        self.queries: list[tuple[str, tuple[Any, ...]]] = []
        self.next_seq = 1
        self.xact_lock = threading.Lock()
        self.force_zero_update = False
        self.cosine_override: float | None = None
        self.vector_dim_override: int | None = None


class _PgCursor:
    def __init__(self, state: _PgState, locked: list[bool]) -> None:
        self._state = state
        self._locked = locked
        self._rows: list[dict[str, Any]] = []
        self.rowcount = -1
        self.description: list[tuple[str]] | None = None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        self._state.queries.append((norm, params))
        self.rowcount = -1
        if norm.startswith("SELECT pg_advisory_xact_lock("):
            if not self._locked[0]:
                self._state.xact_lock.acquire()
                self._locked[0] = True
            self._rows = [{"pg_advisory_xact_lock": ""}]
            return
        if norm.startswith("SELECT entry_hash FROM access_audit_log"):
            if self._state.audit:
                self._rows = [{"entry_hash": self._state.audit[-1]["entry_hash"]}]
            else:
                self._rows = []
            return
        if norm.startswith("INSERT INTO access_audit_log"):
            seq = self._state.next_seq
            self._state.next_seq += 1
            cols = [c.strip() for c in norm.split("(", 1)[1].split(")", 1)[0].split(",")]
            rec = dict(zip(cols, params))
            rec["seq"] = seq
            rec["target_ids"] = json.loads(rec["target_ids"])
            self._state.audit.append(rec)
            self._rows = [{"seq": seq}]
            return
        if norm.startswith("SELECT * FROM access_audit_log ORDER BY seq ASC"):
            self._rows = [dict(r) for r in self._state.audit]
            return
        if norm.startswith("SELECT id FROM entities WHERE id = %s OR LOWER(name) = LOWER(%s)"):
            ref = str(params[0])
            found = [
                {"id": eid}
                for eid, e in self._state.entities.items()
                if eid == ref or str(e["name"]).lower() == ref.lower()
            ]
            self._rows = found[:1]
            return
        if norm.startswith("SELECT 1 FROM memory_entities me JOIN memories m ON m.id = me.memory_id"):
            eid = str(params[0])
            allowed_sens = {"normal"} if "m.sensitivity IN (%s)" in norm and params[1] == "normal" else None
            hits = []
            for mid, link_eid, _src in self._state.memory_entities:
                if link_eid != eid:
                    continue
                row = self._state.memories.get(mid)
                if row is None or row.get("forgotten_at") is not None:
                    continue
                if allowed_sens is not None and row.get("sensitivity") not in allowed_sens:
                    continue
                hits.append({"?column?": 1})
            self._rows = hits[:1]
            return
        if norm.startswith("SELECT entity_id FROM memory_entities WHERE memory_id = %s"):
            mid = str(params[0])
            self._rows = [
                {"entity_id": eid}
                for m, eid, _src in sorted(self._state.memory_entities)
                if m == mid
            ]
            return
        if norm.startswith("SELECT m.* FROM memories m WHERE m.content_hash"):
            ch = params[0]
            self._rows = [
                dict(r)
                for r in self._state.memories.values()
                if r["content_hash"] == ch
                and r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
            ]
            return
        if norm.startswith("SELECT * FROM memories WHERE id = %s"):
            row = self._state.memories.get(str(params[0]))
            self._rows = [dict(row)] if row is not None else []
            return
        if norm.startswith("INSERT INTO memories"):
            cols = [c.strip() for c in norm.split("(", 1)[1].split(")", 1)[0].split(",")]
            row = dict(zip(cols, params))
            row.setdefault("superseded_by", None)
            row.setdefault("forgotten_at", None)
            row.setdefault("hidden_by", None)
            row.setdefault("legal_hold", 0)
            row.setdefault("legal_hold_reason", None)
            self._state.memories[row["id"]] = row
            self._rows = []
            self.rowcount = 1
            return
        if norm.startswith("UPDATE memories SET superseded_by"):
            new_id, old_id = str(params[0]), str(params[1])
            row = self._state.memories.get(old_id)
            if (
                self._state.force_zero_update
                or row is None
                or row.get("superseded_by") is not None
                or row.get("legal_hold")
            ):
                self.rowcount = 0
            else:
                row["superseded_by"] = new_id
                self.rowcount = 1
            self._rows = []
            return
        if norm.startswith("INSERT INTO memory_entities"):
            self._state.memory_entities.append((str(params[0]), str(params[1]), str(params[2])))
            self._rows = []
            self.rowcount = 1
            return
        if norm.startswith("INSERT INTO rejected_values"):
            self._state.rejected_values.append(
                {
                    "key": params[0],
                    "content_hash": params[1],
                    "subject_key": params[2],
                    "value_key": params[3],
                    "memory_id": params[4],
                    "reason": params[5],
                }
            )
            self._rows = []
            self.rowcount = 1
            return
        if norm.startswith("UPDATE memories SET forgotten_at"):
            now, reason, bot, raw_bot, written_by, mid = params
            row = self._state.memories[str(mid)]
            row.update(
                forgotten_at=now,
                forget_reason=reason,
                forget_source_bot=bot,
                forget_source_bot_raw=raw_bot,
                forget_written_by=written_by,
            )
            self._rows = []
            self.rowcount = 1
            return
        if "m.embedding <=> %s::vector" in norm:
            cos = 0.92 if self._state.cosine_override is None else self._state.cosine_override
            self._rows = [
                {**r, "cosine": cos}
                for r in self._state.memories.values()
                if r.get("forgotten_at") is None and r.get("embedding") is not None
            ]
            return
        if "plainto_tsquery" in norm:
            q = str(params[0]).lower()
            self._rows = [
                {**r, "rank": 0.5}
                for r in self._state.memories.values()
                if r.get("forgotten_at") is None and q in str(r["content"]).lower()
            ]
            return
        if "m.kind IN ('decision', 'rule')" in norm:
            rows = [
                dict(r)
                for r in self._state.memories.values()
                if r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and not r.get("note")
                and r["kind"] in ("decision", "rule")
            ]
            if "LOWER(COALESCE(m.subject, '')) = %s" in norm:
                rows = [r for r in rows if str(r.get("subject") or "").lower() == str(params[-2])]
            self._rows = rows
            return
        if "COUNT(*) AS total" in norm:
            vals = list(self._state.memories.values())
            active = [
                r
                for r in vals
                if not r.get("forgotten_at") and not r.get("superseded_by") and not r.get("hidden_by")
            ]
            self._rows = [{"total": len(vals), "active": len(active)}]
            return
        if "GROUP BY 1" in norm:
            counts: dict[str, int] = {}
            for r in self._state.memories.values():
                if r.get("forgotten_at") is None:
                    k = "note" if r.get("note") else str(r["kind"])
                    counts[k] = counts.get(k, 0) + 1
            self._rows = [{"kind": k, "cnt": v} for k, v in counts.items()]
            return
        if norm == "SELECT COUNT(*) AS cnt FROM entities":
            self._rows = [{"cnt": len(self._state.entities)}]
            return
        if norm == "SELECT COUNT(*) AS cnt FROM memory_entities":
            self._rows = [{"cnt": len(self._state.memory_entities)}]
            return
        if "COUNT(DISTINCT me.entity_id)" in norm:
            eids = {eid for mid, eid, _s in self._state.memory_entities if not self._state.memories[mid].get("forgotten_at")}
            self._rows = [{"cnt": len(eids)}]
            return
        if "SELECT COUNT(*) AS cnt FROM memory_entities me JOIN memories m" in norm:
            self._rows = [{"cnt": len(self._state.memory_entities)}]
            return
        if norm.startswith("SELECT m.source_bot, m.provenance, m.sensitivity"):
            self._rows = [
                {
                    "source_bot": r.get("source_bot"),
                    "provenance": r.get("provenance"),
                    "sensitivity": r.get("sensitivity"),
                    "no_vec": r.get("embedding") is None,
                }
                for r in self._state.memories.values()
                if r.get("forgotten_at") is None
            ]
            return
        if norm.startswith("SELECT pg_database_size("):
            self._rows = [{"sz": 4096}]
            return
        if norm.startswith("SELECT id, name, aliases FROM entities"):
            self._rows = [
                {
                    "id": e["id"],
                    "name": e["name"],
                    "aliases": e.get("aliases", "[]"),
                }
                for e in self._state.entities.values()
            ]
            return
        if norm.startswith("SELECT id FROM entities ORDER BY id"):
            self._rows = [{"id": eid} for eid in sorted(self._state.entities)]
            return
        if norm.startswith("SELECT * FROM rejected_values WHERE content_hash = %s") or norm.startswith(
            "SELECT * FROM rejected_values WHERE value_key = %s"
        ):
            self._rows = []
            return
        if norm.startswith("SELECT * FROM pending_review") or norm.startswith("SELECT id, memory_ids, summary FROM pending_review"):
            self._rows = []
            return
        raise AssertionError(f"Unexpected SQL: {norm}")

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _PgConn:
    def __init__(self, state: _PgState) -> None:
        self._state = state
        self._locked = [False]

    def cursor(self) -> _PgCursor:
        return _PgCursor(self._state, self._locked)

    def _release(self) -> None:
        if self._locked[0]:
            self._locked[0] = False
            self._state.xact_lock.release()

    def commit(self) -> None:
        self._release()

    def rollback(self) -> None:
        self._release()

    def close(self) -> None:
        self._release()


class _FixedDimEmb(EmbeddingService):
    def __init__(self, dim: int) -> None:
        super().__init__(model_name="fixed", enabled=True, _model=object(), provider="fastembed")
        self._dim = dim

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [np.ones(self._dim, dtype=np.float32) for _ in texts]


def test_store_set_sensitivity_uses_reloaded_privileged_viewers(
    tmp_path: Path, disabled_embeddings: EmbeddingService, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = Path(__file__).parent / "fixtures" / "profile.toml"
    text = fixture.read_text(encoding="utf-8")
    mod_path = tmp_path / "profile.toml"
    # Demote juno and promote otto in the reloaded profile.
    updated = text.replace(
        '[bots.juno]\nname = "Juno"\nprivileged = true',
        '[bots.juno]\nname = "Juno"\nprivileged = false',
    ).replace(
        '[bots.otto]\nname = "Otto"',
        '[bots.otto]\nname = "Otto"\nprivileged = true',
    )
    assert "privileged = false" in updated and '[bots.otto]\nname = "Otto"\nprivileged = true' in updated
    mod_path.write_text(updated, encoding="utf-8")

    st = MemoryStore(tmp_path / "rk.db", disabled_embeddings)
    orig_profile = site_profile.current_profile()
    try:
        mid = st.remember_detailed("Routine note", "fact", "claude-code")["id"]
        monkeypatch.setenv("RECALLKEEPER_PROFILE", str(mod_path))
        site_profile.reload_profile(force=True)
        with pytest.raises(ValueError, match="limited to"):
            st.set_sensitivity(mid, "medical", as_bot="juno")
        res = st.set_sensitivity(mid, "medical", as_bot="otto")
        assert res["sensitivity"] == "medical" and res["by"] == "otto"
    finally:
        monkeypatch.setenv("RECALLKEEPER_PROFILE", str(fixture))
        site_profile.reload_profile(force=True)
        assert site_profile.current_profile().owner_id == orig_profile.owner_id
        st.close()


def test_sqlite_legal_hold_blocks_supersede_tombstone_unfold_and_undo(
    tmp_path: Path, disabled_embeddings: EmbeddingService
) -> None:
    st = MemoryStore(tmp_path / "rk.db", disabled_embeddings)
    try:
        # _mark_superseded / supersede_detailed / remember(supersedes_id=...) / higher-authority replaces
        base = st.remember_detailed("Original rule text", "fact", "claude-code", subject="ops")["id"]
        set_legal_hold(st, base, hold=True, reason="matter-1")
        with pytest.raises(ValueError, match="legal hold"):
            st.supersede_detailed(base, "New rule text", "robin", provenance="owner_words")
        with pytest.raises(ValueError, match="legal hold"):
            st.remember_detailed(
                "Replacement text", "fact", "claude-code", supersedes_id=base
            )
        with pytest.raises(ValueError, match="legal hold"):
            st.remember_detailed(
                "Original rule text", "rule", "robin", subject="ops", provenance="owner_words"
            )
        row_base = st._conn.execute(
            "SELECT legal_hold, superseded_by, forgotten_at FROM memories WHERE id = ?", (base,)
        ).fetchone()
        assert tuple(row_base) == (1, None, None)

        # Project goal auto-supersede warns and leaves held goal active.
        g1 = st.remember_detailed(
            "Ship alpha v1",
            "decision",
            "robin",
            subject="roadmap",
            tags=["goal"],
            provenance="owner_words",
            write_scope=WriteScope("project", "alpha"),
            created_at="2026-01-01T00:00:00+00:00",
        )["id"]
        set_legal_hold(st, g1, hold=True, reason="audit")
        g2 = st.remember_detailed(
            "Ship alpha v2",
            "decision",
            "robin",
            subject="roadmap",
            tags=["goal"],
            provenance="owner_words",
            write_scope=WriteScope("project", "alpha"),
            created_at="2026-01-02T00:00:00+00:00",
        )
        assert any("already has an active goal" in w for w in g2["warnings"])
        g1_row = st._conn.execute(
            "SELECT legal_hold, superseded_by FROM memories WHERE id = ?", (g1,)
        ).fetchone()
        assert tuple(g1_row) == (1, None)

        # owner_updates._live() and apply_owner_updates() skip legal_hold=1 rows.
        ou1 = st.remember_detailed(
            "Always deploy Tuesday",
            "rule",
            "robin",
            subject="deploy",
            provenance="owner_words",
            created_at="2026-01-01T00:00:00+00:00",
        )["id"]
        ou2 = st.remember_detailed(
            "Always deploy Wednesday",
            "rule",
            "robin",
            subject="deploy",
            provenance="owner_words",
            created_at="2026-01-05T00:00:00+00:00",
        )["id"]
        set_legal_hold(st, ou1, hold=True, reason="freeze")
        ou1_row = st._conn.execute("SELECT * FROM memories WHERE id = ?", (ou1,)).fetchone()
        assert _live(ou1_row) is False
        from recallkeeper_mcp import audit as audit_mod
        from recallkeeper_mcp.audit import ConflictScan

        orig_scan = audit_mod.scan_conflicts
        try:
            audit_mod.scan_conflicts = lambda *_a, **_kw: ConflictScan(
                findings=[], owner_update_pairs=[(ou1, ou2)]
            )
            dry = apply_owner_updates(st, now="2026-01-10T00:00:00+00:00", dry_run=True)
            live = apply_owner_updates(st, now="2026-01-10T00:00:00+00:00")
        finally:
            audit_mod.scan_conflicts = orig_scan
        assert dry["would_replace"] == 0 and live["replaced"] == 0
        assert (
            st._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (ou1,)).fetchone()[0]
            is None
        )

        # summaries.unfold() preserves held summary while raising sensitivity and restoring originals.
        orig = st.remember_detailed(
            "Original private note", "note", "claude-code", subject="garden"
        )["id"]
        summ = st.remember_detailed(
            "Garden summary", "note", SUMMARY_BOT, tags=[SUMMARY_TAG], subject="garden"
        )["id"]
        with st._write_transaction():
            st._conn.execute("UPDATE memories SET hidden_by = ? WHERE id = ?", (summ, orig))
        set_legal_hold(st, summ, hold=True, reason="litigation")
        with st._write_transaction():
            unfold(st, summ, reason="private", now="2026-02-01T00:00:00+00:00")
        summ_after = st._conn.execute(
            "SELECT legal_hold, forgotten_at FROM memories WHERE id = ?", (summ,)
        ).fetchone()
        assert tuple(summ_after) == (1, None)
        assert (
            st._conn.execute("SELECT hidden_by FROM memories WHERE id = ?", (orig,)).fetchone()[0]
            is None
        )

        # set_sensitivity raising original to medical still raises held summary sensitivity without forgetting.
        orig2 = st.remember_detailed(
            "Original health note", "note", "claude-code", subject="health"
        )["id"]
        summ2 = st.remember_detailed(
            "Health summary", "note", SUMMARY_BOT, tags=[SUMMARY_TAG], subject="health"
        )["id"]
        with st._write_transaction():
            st._conn.execute("UPDATE memories SET hidden_by = ? WHERE id = ?", (summ2, orig2))
        set_legal_hold(st, summ2, hold=True, reason="litigation")
        st.set_sensitivity(orig2, "medical", as_bot="robin")
        summ2_after = st._conn.execute(
            "SELECT legal_hold, forgotten_at, sensitivity FROM memories WHERE id = ?", (summ2,)
        ).fetchone()
        assert tuple(summ2_after) == (1, None, "medical")

        # receipts.undo() refuses to retire a held summary.
        orig3 = st.remember_detailed(
            "Original bee note", "note", "claude-code", subject="bees"
        )["id"]
        summ3 = st.remember_detailed(
            "Bee summary", "note", SUMMARY_BOT, tags=[SUMMARY_TAG], subject="bees"
        )["id"]
        with st._write_transaction():
            st._conn.execute("UPDATE memories SET hidden_by = ? WHERE id = ?", (summ3, orig3))
            rid = write_receipt(
                st,
                "summary_built",
                "built",
                memory_ids=[orig3, summ3],
                ref={"summary_id": summ3, "scope": "test:bees"},
                now="2026-02-01T00:00:00+00:00",
            )
        set_legal_hold(st, summ3, hold=True, reason="litigation")
        with st._write_transaction():
            with pytest.raises(ValueError, match="legal hold"):
                undo(st, rid, by="robin", client_id="fleet")
        assert (
            st._conn.execute("SELECT forgotten_at FROM memories WHERE id = ?", (summ3,)).fetchone()[0]
            is None
        )

        # jsonl_io._tombstone() clears dangling superseded_by without forgetting a legal_hold=1 row.
        imp = jsonl_io.import_lines(
            st,
            [
                json.dumps(
                    {
                        "export_version": 2,
                        "id": "held-dangling-v2",
                        "content": "Held imported doc",
                        "kind": "fact",
                        "source_bot": "claude-code",
                        "created_at": "2026-01-01T00:00:00+00:00",
                        "legal_hold": 1,
                        "superseded_by": "missing-successor",
                    }
                )
            ],
        )
        assert imp.imported == 1 and imp.tombstoned == 0
        held_imp = st._conn.execute(
            "SELECT legal_hold, superseded_by, forgotten_at FROM memories WHERE id = 'held-dangling-v2'"
        ).fetchone()
        assert tuple(held_imp) == (1, None, None)

        # Legacy import rejects v11 governance fields instead of silently dropping them.
        for bad_key, bad_val in (
            ("legal_hold", 1),
            ("principal", "alice"),
            ("legal_hold_reason", "audit"),
        ):
            with pytest.raises(jsonl_io.ImportFormatError, match=bad_key):
                jsonl_io.import_lines(
                    st,
                    [
                        json.dumps(
                            {
                                "content": "Legacy row",
                                "kind": "fact",
                                "source_bot": "claude-code",
                                "created_at": "2026-01-02T00:00:00+00:00",
                                bad_key: bad_val,
                            }
                        )
                    ],
                )
    finally:
        st.close()


def test_sqlite_url_path_validation(tmp_path: Path) -> None:
    fallback = tmp_path / "live.db"
    assert _sqlite_path_from_url("sqlite://:memory:", fallback) == Path(":memory:")
    assert _sqlite_path_from_url("sqlite:///:memory:", fallback) == Path(":memory:")
    for bad in ("sqlite://rel/test.db", "sqlite://localhost/tmp/a.db"):
        with pytest.raises(ValueError, match="Invalid sqlite URL"):
            _sqlite_path_from_url(bad, fallback)


def test_postgres_audit_advisory_lock_and_dsn_scrub() -> None:
    assert "CREATE TABLE IF NOT EXISTS rejected_values" in POSTGRES_SCHEMA_SQL
    assert (
        _scrub_dsn("database connection failed", "postgresql://u@h/d?password=a")
        == "database connection failed"
    )
    scrubbed_pw = _scrub_dsn(
        "connect failed with password=a&sslmode=require",
        "postgresql://u@h/d?password=a&sslmode=require",
    )
    assert "password=<redacted>" in scrubbed_pw
    scrubbed_full = _scrub_dsn(
        "connect postgresql://u@h/d?password=a&sslmode=require failed",
        "postgresql://u@h/d?password=a&sslmode=require",
    )
    assert "password=a" not in scrubbed_full and "<redacted>" in scrubbed_full
    scrubbed_auth = _scrub_dsn(
        "auth error on postgresql://svc:a@db.example/rk database",
        "postgresql://svc:a@db.example/rk",
    )
    assert "svc:a@" not in scrubbed_auth and "<redacted>@db.example" in scrubbed_auth and "database" in scrubbed_auth
    scrubbed_auth_partial = _scrub_dsn(
        "auth error on postgresql://svc:a@db.example/other database",
        "postgresql://svc:a@db.example/rk",
    )
    assert "svc:<redacted>@db.example" in scrubbed_auth_partial and "database" in scrubbed_auth_partial
    scrubbed_unq = _scrub_dsn("bad secret p@ss!", "postgresql://u@h/d?password=p%40ss%21")
    assert "p@ss!" not in scrubbed_unq

    state = _PgState()
    emb = EmbeddingService(model_name="disabled", enabled=False, provider="disabled")
    p1 = PostgresMemoryStore("postgresql://u@h/d", emb, connect_fn=lambda _u: _PgConn(state))
    p2 = PostgresMemoryStore("postgresql://u@h/d", emb, connect_fn=lambda _u: _PgConn(state))
    try:
        t1 = threading.Thread(
            target=lambda: p1.record_audit_event(action="read", tool="recall", client_id="c1")
        )
        t2 = threading.Thread(
            target=lambda: p2.record_audit_event(action="read", tool="recall", client_id="c2")
        )
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert any(q[0].startswith("SELECT pg_advisory_xact_lock(") for q in state.queries)
        assert p1.verify_audit_chain()["ok"] is True
        assert len(state.audit) == 2
    finally:
        p1.close()
        p2.close()


def test_postgres_validation_legal_hold_and_parity() -> None:
    state = _PgState()
    state.entities["ent-1"] = {"id": "ent-1", "name": "AlphaSvc"}
    state.entities["ent-med"] = {"id": "ent-med", "name": "Clinic"}
    emb = _FixedDimEmb(3)
    pg = PostgresMemoryStore(
        "postgresql://u@h/d", emb, connect_fn=lambda _u: _PgConn(state), vector_dim=3
    )
    ro_policy = ClientPolicy(
        client_id="limited",
        allowed_bots=frozenset({"claude-code"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=False,
        tools_denied=frozenset(),
    )
    install_policies({"fleet": FLEET_DEFAULT, "limited": ro_policy})
    try:
        # Wrong vector dimension rejected on remember.
        with pytest.raises(ValueError, match="dimension"):
            pg.remember_detailed("bad dim", "fact", "robin", vector=[1.0, 2.0])

        # Unknown entity rejected before insert.
        with pytest.raises(ValueError, match="Unknown entity"):
            pg.remember_detailed("missing ent", "fact", "robin", entities=["nope"])

        # Future created_at clamped with warning.
        r1 = pg.remember_detailed(
            "Alpha rule one",
            "fact",
            "claude-code",
            entities=["ent-1"],
            created_at="2099-01-01T00:00:00+00:00",
        )
        assert any("future" in w for w in r1["warnings"])
        assert not state.memories[r1["id"]]["created_at"].startswith("2099")

        # Higher-authority same-text upgrade supersedes r1 instead of returning duplicate=True.
        r1_up = pg.remember_detailed(
            "Alpha rule one", "rule", "robin", provenance="owner_words"
        )
        assert not r1_up["duplicate"]
        assert state.memories[r1["id"]]["superseded_by"] == r1_up["id"]

        # Legal hold blocks supersede_detailed and direct supersedes_id.
        state.memories[r1_up["id"]]["legal_hold"] = 1
        with pytest.raises(ValueError, match="legal hold"):
            pg.supersede_detailed(r1_up["id"], "Alpha rule two", "robin", provenance="owner_words")
        with pytest.raises(ValueError, match="legal hold"):
            pg.remember_detailed(
                "Alpha rule three", "rule", "robin", supersedes_id=r1_up["id"], provenance="owner_words"
            )

        # Unheld supersede inherits entities and sensitivity floor.
        state.memories[r1_up["id"]]["legal_hold"] = 0
        state.memories[r1_up["id"]]["sensitivity"] = "medical"
        state.memory_entities.append((r1_up["id"], "ent-1", "manual"))
        r2 = pg.supersede_detailed(r1_up["id"], "Alpha rule two", "robin", provenance="owner_words")
        assert state.memories[r2["id"]]["sensitivity"] == "medical"
        assert any(m == r2["id"] and e == "ent-1" for m, e, _s in state.memory_entities)

        # Direct supersedes_id also preserves sensitivity floor and checks rowcount.
        r3 = pg.remember_detailed(
            "Direct follow-up", "rule", "robin", supersedes_id=r2["id"], provenance="owner_words"
        )
        assert state.memories[r3["id"]]["sensitivity"] == "medical"
        state.force_zero_update = True
        with pytest.raises(ValueError, match="Failed to supersede"):
            pg.remember_detailed(
                "Concurrent clash", "rule", "robin", supersedes_id=r3["id"], provenance="owner_words"
            )
        state.force_zero_update = False

        # NaN cosine is skipped even when min_cosine is specified.
        state.cosine_override = float("nan")
        assert pg.recall("nomatch", viewer="robin", min_cosine=0.9) == []
        state.cosine_override = None

        # recall(entity=...) enforces _can_view_entity.
        med = pg.remember_detailed(
            "Private medical fact", "fact", "robin", entities=["ent-med"], sensitivity="medical"
        )
        assert med["id"] in state.memories
        with pytest.raises(ValueError, match="Unknown entity"):
            pg.recall("Private", entity="ent-med", viewer="claude-code", client_id="limited")

        # ask() checks ask/decisions/recall in denied; brief() checks brief and includes null-subject rules.
        for denied_tool in ("ask", "decisions", "recall"):
            with pytest.raises(ValueError, match="may not use ask"):
                pg.ask("Alpha", viewer="robin", denied=frozenset({denied_tool}))
        q_before = len(state.queries)
        assert pg.brief(viewer="robin", denied=frozenset({"brief"}))["rules"] == []
        assert len(state.queries) == q_before
        pg.remember_detailed("Global rule", "rule", "robin", subject=None, provenance="owner_words")
        assert any(
            r["content"] == "Global rule"
            for r in pg.brief(viewer="robin", topic="unrelated")["rules"]
        )

        # forget(rejected=True) records tombstone for owner-level client, downgrades for non-owner.
        fg1 = pg.remember_detailed("Wrong value $42", "fact", "robin")["id"]
        assert pg.forget(fg1, "wrong", "robin", client_id="limited", rejected=True) == {
            "rejected": False
        }
        fg2 = pg.remember_detailed("Wrong value $99", "fact", "robin")["id"]
        assert pg.forget(fg2, "wrong", "robin", client_id="fleet", rejected=True) == {
            "rejected": True
        }
        assert len(state.rejected_values) == 1

        # stats() includes SQLite-aligned keys and counts note=1 as 'note' across non-forgotten rows.
        pg.remember_detailed("A note item", "note", "robin")
        st_out = pg.stats(viewer="robin")
        assert st_out["backend"] == "postgres"
        assert st_out["by_kind"].get("note", 0) >= 1
        assert {"entities", "entity_links", "embedding_model", "embeddings_enabled"} <= set(st_out)
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        pg.close()


def test_embeddings_http_close_loopback_proxy_and_uniform_dim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    loopback = _HttpEmbeddingModel("http://127.0.0.1:9/v1/embeddings", "m")
    remote = _HttpEmbeddingModel("https://embeddings.example.com/v1/embeddings", "m")
    loop_handlers: list[Any] = list(getattr(loopback._opener, "handlers", []))
    rem_handlers: list[Any] = list(getattr(remote._opener, "handlers", []))
    assert not any(
        isinstance(h, urllib.request.ProxyHandler) and getattr(h, "proxies", None)
        for h in loop_handlers
    )
    assert any(
        isinstance(h, urllib.request.ProxyHandler) and getattr(h, "proxies", None)
        for h in rem_handlers
    )
    monkeypatch.delenv("HTTP_PROXY", raising=False)

    class _ErrHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(500)
            self.send_header("Content-Length", "4")
            self.end_headers()
            self.wfile.write(b"fail")

        def log_message(self, *_args: Any) -> None:
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), _ErrHandler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    captured: list[urllib.error.HTTPError] = []
    orig_open = urllib.request.OpenerDirector.open

    def _spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return orig_open(self, *args, **kwargs)
        except urllib.error.HTTPError as exc:
            captured.append(exc)
            raise

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", _spy)
    try:
        m = _HttpEmbeddingModel(f"http://127.0.0.1:{srv.server_address[1]}/v1/embeddings", "m")
        with pytest.raises(RuntimeError, match="status 500"):
            m.embed(["hello"])
        assert captured and captured[0].fp is not None and captured[0].fp.closed is True
    finally:
        srv.shutdown()
        srv.server_close()

    class _MismatchModel:
        def embed(self, _texts: list[str]) -> list[np.ndarray]:
            return [np.array([1.0, 2.0], dtype=np.float32), np.array([1.0, 2.0, 3.0], dtype=np.float32)]

    svc = EmbeddingService(model_name="m", enabled=True, _model=_MismatchModel(), provider="fastembed")
    with pytest.raises(ValueError, match="inconsistent vector dimensions"):
        svc.embed(["a", "b"])
    assert svc.last_error is not None and "inconsistent" in svc.last_error
