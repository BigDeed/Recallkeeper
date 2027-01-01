"""Wave 2 integration tests: server.py + all 26 MCP tools + health/metrics on PostgresMemoryStore."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from recallkeeper_mcp import server
from recallkeeper_mcp.auth import generate_token
from recallkeeper_mcp.client_policy import FLEET_DEFAULT
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.oauth_config import OAuthConfigError
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.postgres_backend import PostgresMemoryStore
from recallkeeper_mcp.toolsets import ALL_TOOLS
from tests.test_v100_postgres_parity import _Emb3, _FullPgConn, _FullPgCursor, _FullPgState


class _ServerPgCursor(_FullPgCursor):
    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        if norm.startswith("SELECT * FROM memories WHERE superseded_by = %s"):
            tid = str(params[0])
            self._rows = [
                dict(r) for r in self._s.memories.values() if r.get("superseded_by") == tid
            ]
            return
        if norm.startswith("SELECT COUNT(*) AS total, COUNT(*) FILTER"):
            vals = list(self._s.memories.values())
            active = sum(
                1
                for r in vals
                if r.get("forgotten_at") is None
                and r.get("superseded_by") is None
                and r.get("hidden_by") is None
            )
            self._rows = [{"total": len(vals), "active": active}]
            return
        if norm.startswith("SELECT CASE WHEN m.note = 1 THEN 'note' ELSE m.kind END AS kind"):
            counts: dict[str, int] = {}
            for r in self._s.memories.values():
                if r.get("forgotten_at") is not None:
                    continue
                k = "note" if r.get("note") == 1 else str(r["kind"])
                counts[k] = counts.get(k, 0) + 1
            self._rows = [{"kind": k, "cnt": c} for k, c in counts.items()]
            return
        if norm == "SELECT COUNT(*) AS cnt FROM entities":
            self._rows = [{"cnt": len(self._s.entities)}]
            return
        if norm == "SELECT COUNT(*) AS cnt FROM memory_entities":
            self._rows = [{"cnt": len(self._s.memory_entities)}]
            return
        super().execute(sql, params)


class _ServerPgConn(_FullPgConn):
    def cursor(self) -> _FullPgCursor:
        return _ServerPgCursor(self._s, self._locked)


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(path, 0o600)


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "data_dir": tmp_path,
        "token_file": tmp_path / "token",
        "tokens_dir": tmp_path / "tokens",
        "host": "127.0.0.1",
        "port": 47995,
        "max_content_bytes": 65536,
        "rate_limit_per_minute": 200,
        "toolsets": "all",
    }
    data.update(overrides)
    return Settings(**data)


def _unwrap(res: Any) -> dict[str, Any]:
    data = res[1] if isinstance(res, tuple) else res
    assert isinstance(data, dict)
    return data


def test_open_store_skips_dbguard_for_postgres_and_closes_on_startup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    guard_calls: list[Path] = []
    open_calls: list[str] = []
    closed: list[bool] = []

    class _FakeStore:
        embeddings = _Emb3(model_name="emb3", enabled=True, _model=object(), provider="fastembed")

        @property
        def db_path(self) -> Path | None:
            return None

        def unregistered_author_count(self) -> int:
            return 0

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(server.dbguard, "check_database", lambda p: guard_calls.append(p))
    monkeypatch.setattr(server.EmbeddingService, "create", lambda **_kw: _FakeStore.embeddings)

    def fake_open(cfg: Settings, _emb: Any) -> Any:
        open_calls.append(cfg.database_url or "")
        return _FakeStore()

    monkeypatch.setattr(server, "open_storage_backend", fake_open)

    # Postgres URL skips dbguard completely.
    pg_cfg = _settings(tmp_path, database_url="postgresql://svc:pw@db.example.test/rk")
    server._open_store(pg_cfg)
    assert guard_calls == []
    assert open_calls == ["postgresql://svc:pw@db.example.test/rk"]

    # sqlite:///:memory: also skips dbguard.
    mem_cfg = _settings(tmp_path, database_url="sqlite:///:memory:")
    server._open_store(mem_cfg)
    assert guard_calls == []

    # Invalid OIDC configuration fails before opening the store.
    open_calls.clear()
    bad_oidc_cfg = _settings(
        tmp_path,
        database_url="postgresql://svc:pw@db.example.test/rk",
        oidc_issuer="https://idp.example.test",
    )
    with pytest.raises(OAuthConfigError):
        server.build_app(bad_oidc_cfg)
    assert open_calls == []

    # If create_mcp_server fails after _open_store, the store is closed cleanly.
    def boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(server, "create_mcp_server", boom)
    with pytest.raises(RuntimeError, match="boom"):
        server.build_app(pg_cfg)
    assert closed == [True]


def test_server_http_endpoints_and_all_26_tools_on_postgres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECALLKEEPER_BACKGROUND_JOBS", "0")
    tok_file = tmp_path / "token"
    fleet_tok = generate_token()
    _write_token(tok_file, fleet_tok)
    state = _FullPgState()
    emb = _Emb3(model_name="emb3", enabled=True, _model=object(), provider="fastembed")
    pg = PostgresMemoryStore(
        "postgresql://svc@localhost/rk",
        emb,
        connect_fn=lambda _u: _ServerPgConn(state),
        init_schema=True,
        vector_dim=3,
    )
    cfg = _settings(tmp_path, database_url="postgresql://svc@localhost/rk")
    mcp = server.create_mcp_server(cfg, pg)
    app = server.build_http_app(mcp, cfg, pg)

    with TestClient(app, base_url="http://127.0.0.1:47995") as client:
        # Liveness, readiness, health, and metrics before/after writing rows.
        r_live = client.get("/livez")
        assert r_live.status_code == 200 and r_live.json()["ok"] is True

        r_ready = client.get("/readyz")
        assert r_ready.status_code == 200
        assert r_ready.json()["ready"] is True

        r_health_anon = client.get("/health")
        assert r_health_anon.status_code == 200
        assert r_health_anon.json()["database_present"] is True
        assert "by_kind" not in r_health_anon.json()

        assert client.get("/metrics").status_code == 401

        called: set[str] = set()

        async def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
            called.add(name)
            return _unwrap(await mcp.call_tool(name, args))

        with policy_test_override(FLEET_DEFAULT):
            async def run_all() -> None:
                ent = await call(
                    "add_entity",
                    {"name": "Alpha Widget", "type": "thing", "aliases": ["aw"]},
                )
                assert ent["id"]
                await call(
                    "update_entity",
                    {"entity": ent["id"], "description": "Primary widget"},
                )
                ents = await call("entities", {})
                assert ents["entities"]

                r1 = await call(
                    "remember",
                    {
                        "content": "Deploy alpha on Tuesday",
                        "kind": "rule",
                        "source_bot": "robin",
                        "subject": "alpha",
                        "provenance": "owner_words",
                        "entities": [ent["id"]],
                        "project": "alpha",
                        "scope": "project",
                    },
                )
                m1 = r1["id"]
                r2 = await call(
                    "remember",
                    {
                        "content": "Deploy alpha on Friday",
                        "kind": "rule",
                        "source_bot": "robin",
                        "subject": "alpha",
                        "provenance": "owner_words",
                        "project": "alpha",
                        "scope": "project",
                    },
                )
                m2 = r2["id"]
                r3 = await call(
                    "remember",
                    {
                        "content": "Temporary alpha note",
                        "kind": "note",
                        "source_bot": "juno",
                        "subject": "notes",
                    },
                )
                m3 = r3["id"]

                rec = await call("recall", {"query": "deploy alpha", "as_bot": "robin"})
                assert rec["results"]

                asked = await call("ask", {"question": "deploy alpha", "as_bot": "robin"})
                assert asked["status"]

                br = await call("brief", {"as_bot": "robin", "topic": "alpha"})
                assert br["status"]

                bub = await call(
                    "bubble",
                    {"project": "alpha", "topic": "alpha", "as_bot": "robin"},
                )
                assert bub["version"] == 1

                decs = await call("decisions", {"as_bot": "robin"})
                assert decs["decisions"]

                ab = await call("about", {"entity": ent["id"], "as_bot": "robin"})
                assert ab["entity"]["id"] == ent["id"]

                tl = await call("timeline", {"as_bot": "robin"})
                assert "events" in tl

                sup = await call(
                    "supersede",
                    {
                        "old_id": m3,
                        "new_content": "Updated alpha note",
                        "source_bot": "juno",
                    },
                )
                m3_new = sup["id"]
                hist = await call("history", {"id": m3_new, "as_bot": "robin"})
                assert len(hist["chain"]) == 2

                fgt = await call(
                    "forget",
                    {"id": m3_new, "reason": "done", "source_bot": "juno"},
                )
                assert fgt["ok"] is True

                ing = await call(
                    "ingest",
                    {
                        "items": [
                            {
                                "content": "Ingested Postgres item",
                                "source_ref": "pg-doc:1",
                            }
                        ],
                        "source_bot": "juno",
                    },
                )
                assert ing["imported"] == 1

                aud = await call("run_audit", {})
                assert aud["found"] >= 1

                rq = await call("review_queue", {"status": "pending", "as_bot": "robin"})
                assert rq["items"]
                flag_id = int(rq["items"][0]["id"])

                cards = await call("review_cards", {"limit": 5, "as_bot": "robin"})
                assert cards["cards"]
                card_id = cards["cards"][0]["card_id"]

                ans = await call(
                    "answer_card",
                    {"card_id": card_id, "choice": "pick_1", "answered_by": "robin"},
                )
                assert ans["flags_closed"] == 1

                # Add a second pending flag to exercise resolve_review cleanly.
                state.pending_review[999] = {
                    "id": 999,
                    "fingerprint": "fp-999",
                    "flag_type": "stale_dated",
                    "severity": "info",
                    "entity_id": None,
                    "memory_ids": json.dumps([m1]),
                    "summary": "Review item",
                    "detail": "{}",
                    "status": "pending",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "last_seen_at": "2026-01-01T00:00:00+00:00",
                    "first_run_id": 1,
                    "last_run_id": 1,
                }
                rr = await call(
                    "resolve_review",
                    {"id": 999 if flag_id != 999 else flag_id, "resolution": "dismissed", "resolved_by": "robin"},
                )
                assert rr["status"] == "dismissed"

                sens = await call(
                    "set_sensitivity",
                    {"id": m1, "sensitivity": "internal", "as_bot": "robin"},
                )
                assert sens["sensitivity"] == "internal"

                fb = await call(
                    "feedback",
                    {"rating": "right", "about": "ask", "confidence": "sure", "memory_id": m1},
                )
                assert fb["ok"] is True

                loser = next(
                    mid for mid in (m1, m2) if state.memories[mid]["superseded_by"] is not None
                )
                winner = str(state.memories[loser]["superseded_by"])
                state.auto_changes["rcpt-1"] = {
                    "id": 1,
                    "key": "rcpt-1",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "kind": "goal_superseded",
                    "description": "Replaced goal",
                    "memory_ids": json.dumps([loser, winner]),
                    "ref": json.dumps({"old_id": loser, "new_id": winner}),
                    "actor": "system",
                    "undone_at": None,
                    "undone_by": None,
                }
                rcpts = await call("receipts", {"as_bot": "robin"})
                assert rcpts["total"] == 1
                und = await call("undo", {"receipt_id": "rcpt-1"})
                assert und["undone"] is True

                bots_out = await call("bots", {})
                assert bots_out["bots"]

                st_out = await call("stats", {})
                assert st_out["backend"] == "postgres"

            asyncio.run(run_all())

        assert called == ALL_TOOLS

        auth = {"Authorization": f"Bearer {fleet_tok}"}
        r_health = client.get("/health", headers=auth)
        assert r_health.status_code == 200
        assert r_health.json()["backend"] == "postgres"
        assert r_health.json()["database_present"] is True

        r_metrics = client.get("/metrics", headers=auth)
        assert r_metrics.status_code == 200
        assert "recallkeeper_embeddings_enabled 1" in r_metrics.text
        assert "recallkeeper_memories_total " in r_metrics.text
        assert "recallkeeper_embeddings_missing 0" in r_metrics.text
        assert "recallkeeper_auth_failures_total 1" in r_metrics.text

        # Readiness flips to 503 when probe_ready returns False or raises.
        monkeypatch.setattr(pg, "probe_ready", lambda: False)
        assert client.get("/readyz").status_code == 503

        def probe_fail() -> bool:
            raise RuntimeError("db down")

        monkeypatch.setattr(pg, "probe_ready", probe_fail)
        assert client.get("/readyz").status_code == 503
