"""Regression tests for v1.0.1 Wave 3 Low storage fixes (L09-L12, L17-L21)."""

from __future__ import annotations

import json
import os
import socket
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from recallkeeper_mcp import restore
from recallkeeper_mcp.ask import CONFIDENCE_LEVELS
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.embeddings import EmbeddingService, _read_api_key, cosine_similarity
from recallkeeper_mcp.migrations import _create_backup_file
from recallkeeper_mcp.postgres_backend import PostgresMemoryStore
from recallkeeper_mcp.postgres_pool import scrub_dsn
from recallkeeper_mcp.storage_backend import _sqlite_path_from_url, open_storage_backend
from recallkeeper_mcp.store import MemoryStore


class _LowPgState:
    def __init__(self) -> None:
        self.memories: dict[str, dict[str, Any]] = {}
        self.entities: dict[str, dict[str, Any]] = {}
        self.memory_entities: list[tuple[str, str, str]] = []
        self.pending_review: dict[int, dict[str, Any]] = {}
        self.rejected_values: list[dict[str, Any]] = []


class _LowPgCursor:
    def __init__(self, state: _LowPgState) -> None:
        self._s = state
        self._rows: list[dict[str, Any]] = []
        self.rowcount = -1

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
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
        if norm.startswith("UPDATE entities SET name = %s"):
            name, desc, aliases, eid = params
            self._s.entities[str(eid)].update(
                name=str(name), description=str(desc), aliases=str(aliases)
            )
            self._rows = []
            return
        if norm.startswith("SELECT 1 FROM memory_entities me JOIN memories m"):
            eid = str(params[0])
            self._rows = (
                [{"ok": 1}]
                if any(
                    leid == eid
                    and mid in self._s.memories
                    and self._s.memories[mid].get("sensitivity", "normal") == "normal"
                    for mid, leid, _s in self._s.memory_entities
                )
                else []
            )
            return
        if norm.startswith("SELECT entity_id, source FROM memory_entities WHERE memory_id = %s"):
            mid = str(params[0])
            self._rows = [
                {"entity_id": leid, "source": src}
                for m, leid, src in self._s.memory_entities
                if m == mid
            ]
            return
        if norm.startswith("SELECT entity_id FROM memory_entities WHERE memory_id = %s"):
            mid = str(params[0])
            self._rows = [{"entity_id": leid} for m, leid, _s in self._s.memory_entities if m == mid]
            return
        if norm.startswith("INSERT INTO memory_entities"):
            src = "auto" if "'auto'" in norm else str(params[2])
            pair = (str(params[0]), str(params[1]))
            if not any((m, e) == pair for m, e, _s in self._s.memory_entities):
                self._s.memory_entities.append((pair[0], pair[1], src))
            self._rows = []
            return
        if norm.startswith("DELETE FROM memory_entities WHERE memory_id = %s AND entity_id = %s"):
            mid, leid = str(params[0]), str(params[1])
            self._s.memory_entities = [
                x for x in self._s.memory_entities if not (x[0] == mid and x[1] == leid and x[2] == "auto")
            ]
            self._rows = []
            return
        if norm.startswith("SELECT * FROM memories WHERE id = %s"):
            r = self._s.memories.get(str(params[0]))
            self._rows = [dict(r)] if r else []
            return
        if norm.startswith("SELECT * FROM memories WHERE forgotten_at IS NULL"):
            self._rows = [
                dict(r)
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
            ]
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
            new_id, old_id = str(params[0]), str(params[1])
            r = self._s.memories.get(old_id)
            if r is not None:
                r["superseded_by"] = new_id
                self.rowcount = 1
            else:
                self.rowcount = 0
            self._rows = []
            return
        if "plainto_tsquery" in norm:
            q = str(params[0]).lower()
            self._rows = [
                {**r, "rank": 0.5}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and q in str(r["content"]).lower()
            ]
            return
        if "m.embedding <=> %s::vector" in norm:
            self._rows = [
                {**r, "cosine": 0.9}
                for r in self._s.memories.values()
                if r.get("forgotten_at") is None and r.get("embedding") is not None
            ]
            return
        if norm.startswith("SELECT * FROM pending_review WHERE id = %s"):
            r = self._s.pending_review.get(int(params[0]))
            self._rows = [dict(r)] if r and r.get("status") == "pending" else []
            return
        if norm.startswith("SELECT id, memory_ids, summary FROM pending_review"):
            self._rows = [
                {"id": r["id"], "memory_ids": r["memory_ids"], "summary": r["summary"]}
                for r in self._s.pending_review.values()
                if r.get("status") == "pending" and r.get("flag_type") == "conflict"
            ]
            return
        if norm.startswith("UPDATE pending_review SET status = 'resolved'"):
            self._s.pending_review[int(params[3])]["status"] = "resolved"
            self._rows = []
            return
        raise AssertionError(f"Unexpected SQL: {norm}")

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _LowPgConn:
    def __init__(self, state: _LowPgState) -> None:
        self._s = state

    def cursor(self) -> _LowPgCursor:
        return _LowPgCursor(self._s)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        return None


def test_l09_sqlite_double_forget_preserves_original_metadata(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "rk.db", EmbeddingService(model_name="off", enabled=False))
    try:
        mid = store.remember("Keep original reason", "fact", "claude-code")
        store.forget(mid, "first reason", "claude-code")
        row1 = store._conn.execute(
            "SELECT forgotten_at, forget_reason, forget_source_bot FROM memories WHERE id = ?",
            (mid,),
        ).fetchone()
        res2 = store.forget(mid, "second reason", "robin", rejected=True)
        row2 = store._conn.execute(
            "SELECT forgotten_at, forget_reason, forget_source_bot FROM memories WHERE id = ?",
            (mid,),
        ).fetchone()
        assert tuple(row2) == tuple(row1)
        assert res2["rejected"] is True
        assert (
            store._conn.execute(
                "SELECT COUNT(*) FROM rejected_values WHERE memory_id = ?", (mid,)
            ).fetchone()[0]
            == 1
        )
    finally:
        store.close()


def test_l10_restore_port_problem_unbrackets_ipv6(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_hosts: list[str] = []

    def fake_connect(addr: tuple[str, int], timeout: float = 5.0) -> Any:
        del timeout
        seen_hosts.append(addr[0])
        raise ConnectionRefusedError()

    monkeypatch.setattr(socket, "create_connection", fake_connect)
    assert restore._port_problem("[::1]", 8420) is None
    assert seen_hosts == ["::1"]


def test_l11_embeddings_key_mode_float64_cosine_and_dimension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = tmp_path / "emb.key"
    key_file.write_text("my-key-material", encoding="utf-8")
    monkeypatch.delenv("RECALLKEEPER_EMBEDDING_API_KEY", raising=False)
    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_API_KEY_FILE", str(key_file))
    if os.name != "nt":
        os.chmod(key_file, 0o644)
        key, err = _read_api_key()
        assert key is None and err is not None and "mode 600" in err
        os.chmod(key_file, 0o600)
    key, err = _read_api_key()
    assert key == "my-key-material" and err is None

    # Float64 norm avoids overflow to NaN for large float32 inputs.
    big = np.array([1e25, 1e25], dtype=np.float32)
    sim = cosine_similarity(big, big)
    assert np.isfinite(sim) and abs(sim - 1.0) < 1e-6

    # dimension property reads backend dimension, env override, or defaults to 384.
    monkeypatch.delenv("RECALLKEEPER_EMBEDDING_DIM", raising=False)
    assert EmbeddingService(model_name="off", enabled=False).dimension == 384
    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_DIM", "768")
    assert EmbeddingService(model_name="off", enabled=False).dimension == 768
    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_DIM", "9999")
    with pytest.raises(ValueError, match="RECALLKEEPER_EMBEDDING_DIM"):
        _ = EmbeddingService(model_name="off", enabled=False).dimension
    monkeypatch.delenv("RECALLKEEPER_EMBEDDING_DIM", raising=False)
    dim_emb = EmbeddingService(
        model_name="custom", enabled=True, _model=SimpleNamespace(dimension=512)
    )
    assert dim_emb.dimension == 512

    state = _LowPgState()
    settings = SimpleNamespace(
        database_url="postgresql://u@localhost/rk",
        db_path=tmp_path / "unused.db",
        recall_floor=None,
    )
    backend = open_storage_backend(
        settings,
        dim_emb,
        migrate=False,
        connect_fn=lambda _u: _LowPgConn(state),
    )
    try:
        assert isinstance(backend, PostgresMemoryStore)
        assert backend.vector_dim == 512
    finally:
        backend.close()


def test_l12_migrations_backup_dir_mode_0700(tmp_path: Path) -> None:
    bdir = tmp_path / "backups"
    created = _create_backup_file(bdir, version=11)
    assert created.exists()
    if os.name != "nt":
        assert stat.S_IMODE(bdir.stat().st_mode) == 0o700
        assert stat.S_IMODE(created.stat().st_mode) == 0o600


def test_l17_scrub_dsn_handles_at_password_and_spaced_params() -> None:
    pw_at = "p" + "ass@word123"
    dsn_at = f"postgresql://svc:{pw_at}@db.example.com/rk"
    scrubbed_at = scrub_dsn(f"connect failed: {dsn_at} (tail: word123)", dsn_at)
    assert pw_at not in scrubbed_at and "word123" not in scrubbed_at

    sp_pw = "sec" + "ret with spaces"
    dsn_kv = f"host=db.example.com password='{sp_pw}' dbname=rk"
    scrubbed_kv = scrub_dsn(f"error {dsn_kv}", dsn_kv)
    assert sp_pw not in scrubbed_kv


def test_l18_l19_l20_l21_storage_and_postgres_low_fixes(tmp_path: Path) -> None:
    # L19: sqlite URL with query string is rejected.
    with pytest.raises(ValueError, match="query parameters"):
        _sqlite_path_from_url("sqlite://:memory:?cache=shared", tmp_path / "x.db")

    state = _LowPgState()
    emb_off = EmbeddingService(model_name="off", enabled=False, provider="disabled")
    pg = PostgresMemoryStore(
        "postgresql://u@localhost/rk",
        emb_off,
        connect_fn=lambda _u: _LowPgConn(state),
        vector_dim=3,
    )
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
            ),
        }
    )
    try:
        # L18: no retained self._conn; direct _active_conn() fails outside lock/read context.
        assert not hasattr(pg, "_conn")
        with pytest.raises(RuntimeError, match="No active Postgres connection"):
            pg._active_conn()

        # L19: alias resolution + collision masking + auto-link sync in update_entity().
        pub = pg.add_entity("Alpha Service", "thing", aliases=["alpha-api"])["id"]
        sec = pg.add_entity("Secret Clinic", "org", aliases=["med-hub"])["id"]
        pg.remember_detailed("Alpha Service status", "fact", "claude-code", entities=[pub])
        pg.remember_detailed("Clinic visit", "fact", "robin", entities=[sec], sensitivity="medical")
        m_auto = pg.remember_detailed("Talked about alpha-alt today", "fact", "claude-code")["id"]
        with pg._acquire_read_conn():
            assert pg._resolve_entity_id("alpha api") == pub
            assert pg._resolve_entity_id("med hub") == sec
        with pytest.raises(ValueError, match="unavailable"):
            pg.update_entity(pub, name="Secret Clinic", viewer="claude-code", client_id="lim")
        with pytest.raises(ValueError, match="unavailable"):
            pg.update_entity(pub, add_aliases=["med-hub"], viewer="claude-code", client_id="lim")
        upd = pg.update_entity(pub, add_aliases=["alpha-alt"], viewer="robin", client_id="fleet")
        assert upd["links_added_count"] == 1
        assert any(m == m_auto and e == pub and s == "auto" for m, e, s in state.memory_entities)
        upd_rem = pg.update_entity(pub, remove_aliases=["alpha-alt"], viewer="robin", client_id="fleet")
        assert upd_rem["links_removed_count"] == 1
        assert not any(m == m_auto and e == pub for m, e, _s in state.memory_entities)

        # L20: ask() emits only canonical CONFIDENCE_LEVELS, capped at "not sure" with embeddings off.
        asked = pg.ask("alpha-alt", viewer="robin")
        assert asked["confidence"] in CONFIDENCE_LEVELS
        assert asked["confidence"] == "not sure"

        # L21: answer_card(choice="replace") includes stored_kind, stored_provenance, warnings.
        r1 = pg.remember_detailed("Rule one", "rule", "robin", provenance="owner_words")["id"]
        r2 = pg.remember_detailed("Rule two", "rule", "robin", provenance="owner_words")["id"]
        state.pending_review[7] = {
            "id": 7,
            "flag_type": "conflict",
            "memory_ids": json.dumps([r1, r2]),
            "status": "pending",
        }
        ans = pg.answer_card("pg-7", "replace", "robin", new_text="Merged rule", provenance="owner_words")
        assert ans["stored_kind"] == "rule"
        assert ans["stored_provenance"] == "owner_words"
        assert isinstance(ans["warnings"], list)
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        pg.close()
