"""Tests for v0.5.0 StorageBackend protocol and optional Postgres + pgvector backend."""

from __future__ import annotations

import builtins
import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.postgres_backend import (
    POSTGRES_SCHEMA_SQL,
    PostgresMemoryStore,
    _scrub_dsn,
    postgres_schema_sql,
)
from recallkeeper_mcp.scopes import WriteScope, call_scope
from recallkeeper_mcp.storage_backend import StorageBackend, open_storage_backend
from recallkeeper_mcp.store import MemoryStore


class _FakeCursor:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn
        self._rows: list[dict[str, Any]] = []
        self.description: list[tuple[str]] | None = None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        self._conn.queries.append((sql, params))
        if (
            "SELECT %s" in sql
            or sql.lstrip().startswith("CREATE EXTENSION")
            or sql.startswith("ALTER TABLE memories ADD COLUMN")
            or sql.startswith("SELECT pg_advisory_xact_lock(")
        ):
            self._rows = []
            return
        if "FROM memories m WHERE m.content_hash" in sql:
            self._rows = []
            return
        if sql.startswith("INSERT INTO memories"):
            cols = [c.strip() for c in sql.split("(", 1)[1].split(")", 1)[0].split(",")]
            row = dict(zip(cols, params))
            row.setdefault("superseded_by", None)
            row.setdefault("forgotten_at", None)
            row.setdefault("hidden_by", None)
            row.setdefault("legal_hold", 0)
            row.setdefault("legal_hold_reason", None)
            self._conn.memories[row["id"]] = row
            self._rows = []
            return
        if sql.startswith("UPDATE memories SET superseded_by"):
            new_id, old_id = params
            self._conn.memories[old_id]["superseded_by"] = new_id
            self._rows = []
            return
        if sql.startswith("UPDATE memories SET forgotten_at"):
            now, reason, bot, raw_bot, written_by, mid = params
            row = self._conn.memories[mid]
            row.update(
                forgotten_at=now,
                forget_reason=reason,
                forget_source_bot=bot,
                forget_source_bot_raw=raw_bot,
                forget_written_by=written_by,
            )
            self._rows = []
            return
        if sql.startswith("SELECT * FROM memories WHERE id = %s"):
            row = self._conn.memories.get(params[0])
            self._rows = [dict(row)] if row is not None else []
            return
        if sql.startswith("SELECT * FROM memories WHERE superseded_by = %s"):
            self._rows = [dict(r) for r in self._conn.memories.values() if r.get("superseded_by") == params[0]]
            return
        if sql.startswith("SELECT entity_id FROM memory_entities"):
            self._rows = []
            return
        if sql.startswith("INSERT INTO memory_entities"):
            self._rows = []
            return
        if "FROM memories m WHERE m.forgotten_at IS NULL" in sql and "m.embedding <=>" in sql:
            self._rows = [
                {**r, "cosine": 0.91}
                for r in self._conn.memories.values()
                if r.get("forgotten_at") is None and r.get("embedding") is not None
            ]
            return
        if "FROM memories m WHERE m.forgotten_at IS NULL" in sql and "plainto_tsquery" in sql:
            self._rows = [
                {**r, "rank": 0.5}
                for r in self._conn.memories.values()
                if r.get("forgotten_at") is None and str(params[0]).lower() in str(r["content"]).lower()
            ]
            return
        if "SELECT * FROM pending_review" in sql or "SELECT memory_ids FROM pending_review" in sql or "SELECT id, memory_ids, summary FROM pending_review" in sql:
            self._rows = []
            return
        if "SELECT * FROM audit_runs" in sql:
            self._rows = []
            return
        if "m.scope = 'project' AND m.scope_key = %s" in sql:
            self._rows = []
            return
        if "m.kind IN ('decision', 'rule')" in sql:
            self._rows = [
                dict(r)
                for r in self._conn.memories.values()
                if r.get("forgotten_at") is None and not r.get("note") and r["kind"] in ("decision", "rule")
            ]
            return
        if "COUNT(*) AS total" in sql:
            vals = list(self._conn.memories.values())
            active = [r for r in vals if not r.get("forgotten_at") and not r.get("superseded_by")]
            self._rows = [{"total": len(vals), "active": len(active)}]
            return
        if "GROUP BY 1" in sql:
            counts: dict[str, int] = {}
            for r in self._conn.memories.values():
                if not r.get("forgotten_at"):
                    key = "note" if r.get("note") else str(r["kind"])
                    counts[key] = counts.get(key, 0) + 1
            self._rows = [{"kind": k, "cnt": v} for k, v in counts.items()]
            return
        if "COUNT(DISTINCT me.entity_id)" in sql or "SELECT COUNT(*) AS cnt FROM entities" in sql:
            self._rows = [{"cnt": 0}]
            return
        if "SELECT COUNT(*) AS cnt FROM memory_entities" in sql:
            self._rows = [{"cnt": 0}]
            return
        if sql.startswith("SELECT entry_hash FROM access_audit_log"):
            if not self._conn.audit:
                self._rows = []
            else:
                self._rows = [{"entry_hash": self._conn.audit[-1]["entry_hash"]}]
            return
        if sql.startswith("INSERT INTO access_audit_log"):
            seq = len(self._conn.audit) + 1
            cols = [c.strip() for c in sql.split("(", 1)[1].split(")", 1)[0].split(",")]
            rec = dict(zip(cols, params))
            rec["seq"] = seq
            rec["target_ids"] = json.loads(rec["target_ids"])
            self._conn.audit.append(rec)
            self._rows = [{"seq": seq}]
            return
        if sql.startswith("SELECT m.source_bot, m.provenance, m.sensitivity"):
            self._rows = [
                {
                    "source_bot": r.get("source_bot"),
                    "provenance": r.get("provenance"),
                    "sensitivity": r.get("sensitivity"),
                    "no_vec": r.get("embedding") is None,
                }
                for r in self._conn.memories.values()
                if not r.get("forgotten_at")
            ]
            return
        if sql.startswith("SELECT pg_database_size("):
            self._rows = [{"sz": 4096}]
            return
        if sql.startswith("SELECT * FROM rejected_values WHERE content_hash = %s") or sql.startswith(
            "SELECT * FROM rejected_values WHERE value_key = %s"
        ):
            self._rows = []
            return
        if sql.startswith("SELECT * FROM access_audit_log ORDER BY seq ASC"):
            self._rows = [dict(r) for r in self._conn.audit]
            return
        raise AssertionError(f"Unexpected SQL in fake connection: {sql}")

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeConn:
    def __init__(self, _dsn: str) -> None:
        self.queries: list[tuple[str, tuple[Any, ...]]] = []
        self.memories: dict[str, dict[str, Any]] = {}
        self.audit: list[dict[str, Any]] = []
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.closed = True


class _FixedEmbeddings(EmbeddingService):
    def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [np.array([0.25, 0.5, 0.75], dtype=np.float32) for _ in texts]


def _settings(tmp_data: Path, database_url: str | None = None) -> Settings:
    return Settings(
        data_dir=tmp_data,
        token_file=tmp_data / "token",
        host="127.0.0.1",
        port=47840,
        max_content_bytes=65536,
        rate_limit_per_minute=120,
        database_url=database_url,
    )


def test_schema_sql_contains_pgvector_v11_and_audit_indexes() -> None:
    assert "CREATE EXTENSION IF NOT EXISTS vector" in POSTGRES_SCHEMA_SQL
    assert POSTGRES_SCHEMA_SQL == postgres_schema_sql(384)
    assert "embedding vector(768)" in postgres_schema_sql(768)
    for bad_dim in (0, -1, True, "384"):
        with pytest.raises(ValueError, match="vector_dim"):
            postgres_schema_sql(bad_dim)
    for token in (
        "principal TEXT",
        "legal_hold INTEGER NOT NULL DEFAULT 0",
        "legal_hold_reason TEXT",
        "scope TEXT NOT NULL DEFAULT 'shared'",
        "tsv tsvector",
        "embedding vector(384)",
        "CREATE TABLE IF NOT EXISTS access_audit_log",
        "USING GIN (tsv)",
        "USING hnsw (embedding vector_cosine_ops)",
    ):
        assert token in POSTGRES_SCHEMA_SQL


def test_open_storage_backend_routing_and_dsn_redaction(tmp_data: Path) -> None:
    emb = EmbeddingService(model_name="disabled", enabled=False)
    sqlite_store = open_storage_backend(_settings(tmp_data), emb)
    try:
        assert isinstance(sqlite_store, MemoryStore)
        assert isinstance(sqlite_store, StorageBackend)
    finally:
        sqlite_store.close()

    sqlite_url_store = open_storage_backend(_settings(tmp_data, "sqlite:///:memory:"), emb)
    try:
        assert isinstance(sqlite_url_store, MemoryStore)
    finally:
        sqlite_url_store.close()

    secret = "pgpass-" + "super-secret-42"
    dsn = f"postgresql://appuser:{secret}@db.example.com:5432/recallkeeper"
    conn = _FakeConn(dsn)
    pg_store = open_storage_backend(
        _settings(tmp_data, dsn),
        emb,
        connect_fn=lambda _u: conn,
    )
    try:
        assert isinstance(pg_store, PostgresMemoryStore)
        assert isinstance(pg_store, StorageBackend)
        assert secret not in repr(pg_store)
    finally:
        pg_store.close()
    assert conn.closed is True

    with pytest.raises(ValueError, match="Unsupported"):
        open_storage_backend(_settings(tmp_data, f"mysql://user:{secret}@host/db"), emb)

    def _boom(_u: str) -> Any:
        raise ConnectionError(f"auth failed for {secret}")

    with pytest.raises(RuntimeError) as exc_info:
        PostgresMemoryStore(dsn, emb, connect_fn=_boom)
    assert secret not in str(exc_info.value)

    # Query-parameter secrets (password, sslpassword, passfile) are also redacted.
    q_pw = "qp-" + "alpha-111"
    q_ssl = "ssl-" + "beta-222"
    q_file = "/etc/secrets/pg-gamma-333.pass"
    q_dsn = (
        f"postgresql://appuser@db.example.com:5432/recallkeeper"
        f"?password={q_pw}&sslpassword={q_ssl}&passfile={q_file}"
    )
    scrubbed = _scrub_dsn(f"failed: {q_pw} / {q_ssl} / {q_file}", q_dsn)
    for s in (q_pw, q_ssl, q_file):
        assert s not in scrubbed
    dim_conn = _FakeConn(q_dsn)
    dim_store = PostgresMemoryStore(q_dsn, emb, connect_fn=lambda _u: dim_conn, init_schema=True, vector_dim=1024)
    try:
        assert dim_store.vector_dim == 1024
        assert any("embedding vector(1024)" in sql for sql, _ in dim_conn.queries)
    finally:
        dim_store.close()


def test_missing_psycopg_raises_clear_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "psycopg":
            raise ModuleNotFoundError("No module named 'psycopg'")
        return real_import(name, *args, **kwargs)

    import importlib

    real_im = importlib.import_module

    def _fake_im(name: str, package: str | None = None) -> Any:
        if name == "psycopg":
            raise ModuleNotFoundError("No module named 'psycopg'")
        return real_im(name, package)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    monkeypatch.setattr(importlib, "import_module", _fake_im)
    emb = EmbeddingService(model_name="disabled", enabled=False)
    with pytest.raises(RuntimeError, match="psycopg"):
        PostgresMemoryStore("postgresql://user@db.example.com/rk", emb)


def test_postgres_crud_rrf_parameterization_legal_hold_secrets_and_audit() -> None:
    secret_dsn = "postgresql://svc:hidden-pw@db.example.com/rk"
    conn = _FakeConn(secret_dsn)
    emb = _FixedEmbeddings(model_name="fixed", enabled=True, _model=types.SimpleNamespace())
    store = PostgresMemoryStore(secret_dsn, emb, connect_fn=lambda _u: conn, vector_dim=3)
    eng_policy = ClientPolicy(
        client_id="eng-worker",
        allowed_bots=frozenset({"pike"}),
        owner_words=False,
        sensitivity_read=frozenset({"internal"}),
        write=True,
        tools_denied=frozenset(),
        teams=frozenset({"eng"}),
        projects=frozenset({"api"}),
    )
    install_policies({"fleet": FLEET_DEFAULT, "eng-worker": eng_policy})
    try:
        # Secret guard blocks writes before hitting SQL.
        fake_token = "sk_" + "live_" + "A1B2C3D4E5F6G7H8I9J0"
        with pytest.raises(ValueError, match="secret"):
            store.remember_detailed(f"token is {fake_token}", "fact", "pike")
        assert conn.memories == {}

        # Team write allowed for eng, blocked for finance.
        with pytest.raises(Exception, match="team"):
            store.remember_detailed(
                "Finance note", "fact", "pike", write_scope=WriteScope("team", "finance"), client_id="eng-worker"
            )

        out = store.remember_detailed(
            "API rotation runbook '; DROP TABLE memories; --",
            "fact",
            "pike",
            subject="rotation",
            tags=["ops"],
            write_scope=WriteScope("team", "eng"),
            client_id="eng-worker",
            principal="alice",
        )
        mid = out["id"]
        assert not out["duplicate"]
        assert conn.memories[mid]["principal"] == "alice"
        # SQL must be strictly parameterized: injected text must appear only in params, never SQL text.
        insert_sql, insert_params = next(q for q in conn.queries if q[0].startswith("INSERT INTO memories"))
        assert "DROP TABLE" not in insert_sql
        assert any("DROP TABLE" in str(p) for p in insert_params)

        # Hybrid recall issues parameterized vector (<=>) and tsvector queries and merges with RRF.
        with call_scope(team="eng"):
            hits = store.recall("rotation", viewer="pike", client_id="eng-worker")
        assert hits and hits[0]["id"] == mid and hits[0]["matched_by"] == "both"
        vec_sql, vec_params = next(q for q in conn.queries if "<=>" in q[0])
        assert "%s::vector" in vec_sql and "m.scope = 'team' AND m.scope_key IN (%s)" in vec_sql
        assert "eng" in vec_params and "?" not in vec_sql
        assert "DROP TABLE" not in vec_sql

        # ask / brief / bubble / decisions / history smoke checks.
        with call_scope(team="eng"):
            asked = store.ask("rotation", viewer="pike", client_id="eng-worker")
            assert asked["confidence"] == "sure" and asked["current"]["id"] == mid
            briefed = store.brief(viewer="pike", client_id="eng-worker", topic="rotation")
            assert briefed["recent"] and briefed["recent"][0]["id"] == mid
            # Seed a project-scoped rotation fact for bubble() (team:eng facts must stay excluded from project details).
            api_mid = store.remember_detailed(
                "API project rotation window",
                "fact",
                "pike",
                subject="rotation",
                tags=["goal"],
                write_scope=WriteScope("project", "api"),
                client_id="eng-worker",
            )["id"]
            assert api_mid in conn.memories
            bubbled = store.bubble(project="api", topic="rotation", viewer="pike", client_id="eng-worker")
            assert bubbled["version"] == 1 and bubbled["details"]
            assert any("API project rotation window" in item["text"] for item in bubbled["details"])
            assert not any("DROP TABLE" in item["text"] for item in bubbled["details"])
            # 16-hex bubble cursor returns unchanged mode, and denied tools must not query.
            bubbled_cursor = store.bubble(
                project="api",
                topic="rotation",
                viewer="pike",
                client_id="eng-worker",
                since=bubbled["cursor"],
            )
            assert bubbled_cursor["mode"] == "unchanged" and bubbled_cursor["details"] == []
            q_before = len(conn.queries)
            denied_brief = store.bubble(
                project="api",
                topic="rotation",
                viewer="pike",
                client_id="eng-worker",
                denied=frozenset({"brief"}),
            )
            assert denied_brief["status"] == "unavailable" and denied_brief["core"] == []
            assert len(conn.queries) == q_before
            denied_both = store.bubble(
                project="api",
                topic="rotation",
                viewer="pike",
                client_id="eng-worker",
                denied=frozenset({"decisions", "recall"}),
            )
            assert denied_both["status"] == "unavailable" and denied_both["core"] == []
            assert len(conn.queries) == q_before
            denied_rec = store.bubble(
                project="api",
                topic="rotation",
                viewer="pike",
                client_id="eng-worker",
                denied=frozenset({"recall"}),
            )
            assert denied_rec["details"] == [] and denied_rec["status"] == "partial"
            denied_dec = store.bubble(
                project="api",
                topic="rotation",
                viewer="pike",
                client_id="eng-worker",
                denied=frozenset({"decisions"}),
            )
            assert denied_dec["core"] == [] and denied_dec["details"]
        with pytest.raises(ValueError, match="Memory not found"):
            store.history("nonexistent-id", viewer="pike", client_id="eng-worker")
        assert store.decisions(viewer="pike", client_id="eng-worker") == []

        # Legal hold blocks forget().
        conn.memories[mid]["legal_hold"] = 1
        with pytest.raises(ValueError, match="legal hold"):
            store.forget(mid, "cleanup", "pike", client_id="eng-worker")

        conn.memories[mid]["legal_hold"] = 0
        sup = store.supersede_detailed(mid, "Updated API rotation runbook", "pike", client_id="eng-worker")
        assert conn.memories[mid]["superseded_by"] == sup["id"]
        assert conn.memories[sup["id"]]["principal"] == "alice"
        assert store.forget(sup["id"], "done", "pike", client_id="eng-worker") == {"rejected": False}

        # Hash-chained audit log verification and tamper detection.
        store.record_audit_event(
            action="mutate", tool="remember", client_id="eng-worker", principal="alice", target_ids=[mid]
        )
        store.record_audit_event(
            action="mutate", tool="forget", client_id="eng-worker", principal="alice", target_ids=[sup["id"]]
        )
        assert store.verify_audit_chain()["ok"] is True
        conn.audit[0]["detail"] = "tampered"
        broken = store.verify_audit_chain()
        assert broken["ok"] is False and broken["broken_at_seq"] == 1
        assert store.stats(viewer="pike", client_id="eng-worker")["scoped"] is True
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        store.close()
