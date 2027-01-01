"""Regression tests for v1.0.1 Wave 1 security fixes (H08, H12)."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from recallkeeper_mcp import server
from recallkeeper_mcp.auth import FileTokenVerifier, generate_token
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, get_policy, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.oauth_flow import OAuthService
from recallkeeper_mcp.oauth_store import OAuthLimit, OAuthStore, PostgresOAuthStore
from recallkeeper_mcp.oidc_auth import OidcVerifier, exchange_oidc_code
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.store import MemoryStore


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(path, 0o600)


def _rsa_jwk(priv: rsa.RSAPrivateKey, kid: str) -> dict[str, Any]:
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(priv.public_key()))
    jwk["kid"] = kid
    jwk["alg"] = "RS256"
    jwk["use"] = "sig"
    return jwk


class _SharedState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.row_lock = threading.Lock()
        self.state_json: str | None = None
        self.writes = 0
        self.reads = 0


class _SharedCursor:
    def __init__(self, state: _SharedState, held: list[threading.Lock]) -> None:
        self._s = state
        self._held = held
        self._rows: list[tuple[Any, ...]] = []

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        self._rows = []
        if norm.startswith("CREATE TABLE IF NOT EXISTS"):
            return
        if norm.startswith("INSERT INTO oauth_state"):
            with self._s.lock:
                if self._s.state_json is None:
                    self._s.state_json = str(params[0])
            return
        if norm == "SELECT state_json FROM oauth_state WHERE id = 1 FOR UPDATE":
            if self._s.row_lock not in self._held:
                self._s.row_lock.acquire()
                self._held.append(self._s.row_lock)
            self._rows = [(self._s.state_json,)] if self._s.state_json is not None else []
            return
        if norm == "SELECT state_json FROM oauth_state WHERE id = 1":
            with self._s.lock:
                self._s.reads += 1
                raw = self._s.state_json
            self._rows = [(raw,)] if raw is not None else []
            return
        if norm.startswith("UPDATE oauth_state SET state_json ="):
            with self._s.lock:
                self._s.writes += 1
                self._s.state_json = str(params[0])
            return
        raise AssertionError(f"Unexpected SQL: {norm}")

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class _SharedConn:
    def __init__(self, state: _SharedState) -> None:
        self._s = state
        self._held: list[threading.Lock] = []

    def cursor(self) -> _SharedCursor:
        return _SharedCursor(self._s, self._held)

    def _release(self) -> None:
        while self._held:
            self._held.pop().release()

    def commit(self) -> None:
        self._release()

    def rollback(self) -> None:
        self._release()

    def close(self) -> None:
        self._release()


def _base_settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "data_dir": tmp_path,
        "token_file": tmp_path / "token",
        "tokens_dir": tmp_path / "tokens",
        "host": "127.0.0.1",
        "port": 47998,
        "max_content_bytes": 65536,
        "rate_limit_per_minute": 200,
        "toolsets": "all",
    }
    data.update(overrides)
    return Settings(**data)


def test_h08_recall_and_ask_offload_note_use_on_non_sqlite_backend(tmp_path: Path) -> None:
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    cfg = _base_settings(tmp_path)
    verifier = FileTokenVerifier(tok_file, cfg.tokens_dir)
    install_policies(verifier.policies)

    loop_tid = threading.get_ident()
    note_use_calls: list[tuple[list[str], int]] = []

    class _PgLikeStore:
        embeddings = EmbeddingService(model_name="disabled", enabled=False, _model=None)

        @property
        def db_path(self) -> Path | None:
            return None

        def recall(self, **_kw: Any) -> list[dict[str, Any]]:
            return [{"id": "mem-1", "content": "alpha", "kind": "fact"}]

        def ask(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {
                "status": "ok",
                "confidence": "sure",
                "answered": True,
                "why": "match",
                "current": {"id": "mem-2", "content": "beta"},
                "earlier": [],
                "related": [],
                "also": [],
                "sources": [],
                "warnings": [],
            }

        def note_use(self, ids: list[str]) -> None:
            note_use_calls.append((list(ids), threading.get_ident()))

        def close(self) -> None:
            return None

    store = _PgLikeStore()
    mcp = server.create_mcp_server(cfg, store, verifier=verifier)
    rec_fn = mcp._tool_manager._tools["recall"].fn
    ask_fn = mcp._tool_manager._tools["ask"].fn

    async def run() -> None:
        nonlocal loop_tid
        loop_tid = threading.get_ident()
        with policy_test_override(FLEET_DEFAULT):
            await rec_fn(query="alpha", as_bot="juno")
            await ask_fn(question="beta", as_bot="juno")

    asyncio.run(run())
    assert len(note_use_calls) == 2
    assert note_use_calls[0][0] == ["mem-1"]
    assert note_use_calls[1][0] == ["mem-2"]
    assert all(tid != loop_tid for _, tid in note_use_calls)

    # Empty result skips note_use completely.
    note_use_calls.clear()
    store.recall = lambda **_kw: []
    with policy_test_override(FLEET_DEFAULT):
        asyncio.run(rec_fn(query="none", as_bot="juno"))
    assert note_use_calls == []

    # SQLite backend keeps direct synchronous note_use on the event loop thread.
    sql_store = MemoryStore(
        tmp_path / "sqlite.db",
        EmbeddingService(model_name="disabled", enabled=False, _model=None),
        allow_create=True,
    )
    try:
        sql_store.remember("Local note", "fact", "juno", client_id="fleet")
        sql_tids: list[int] = []
        orig_note_use = sql_store.note_use

        def spy_note_use(ids: Any) -> None:
            sql_tids.append(threading.get_ident())
            orig_note_use(ids)

        sql_store.note_use = spy_note_use
        sql_mcp = server.create_mcp_server(cfg, sql_store, verifier=verifier)
        sql_rec = sql_mcp._tool_manager._tools["recall"].fn

        async def run_sql() -> int:
            tid = threading.get_ident()
            with policy_test_override(FLEET_DEFAULT):
                await sql_rec(query="Local note", as_bot="juno")
            return tid

        sql_loop_tid = asyncio.run(run_sql())
        assert sql_tids == [sql_loop_tid]
    finally:
        sql_store.close()


def test_h12_cross_replica_oidc_txn_iat_and_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwks_path = tmp_path / "jwks.json"
    jwks_path.write_text(json.dumps({"keys": [_rsa_jwk(priv, "k1")]}), encoding="utf-8")
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    tdir = tmp_path / "tokens"
    tdir.mkdir(exist_ok=True)
    issuer = "https://idp.example.test"
    cmap = {
        "rules": [
            {"match": {"group": "admins"}, "policy": {"allowed_bots": ["juno"], "role": "admin", "write": True}},
            {"match": {"group": "eng"}, "policy": {"allowed_bots": ["juno"], "role": "member", "write": False}},
        ]
    }
    oidc = OidcVerifier(issuer=issuer, audience="rk", jwks_file=jwks_path, claim_map=cmap)
    dsn = "postgresql://svc:pw@db.example.test/rk"

    shared = _SharedState()
    pg_a = PostgresOAuthStore(dsn, connect_fn=lambda _u: _SharedConn(shared))
    pg_b = PostgresOAuthStore(dsn, connect_fn=lambda _u: _SharedConn(shared))

    # Backward-compatible state JSON lacking oidc_txns/oidc_iat loads cleanly.
    shared.state_json = json.dumps({"clients": {}, "transactions": {}, "grants": {}, "codes": {}, "tokens": {}})
    assert pg_a.check_and_update_oidc_iat("oidc:legacy", iat=100, exp=int(time.time()) + 300) is True
    assert json.loads(shared.state_json)["oidc_iat"]["oidc:legacy"]["iat"] == 100

    # Fast-path read check: same iat with covered exp performs zero writes.
    writes_before = shared.writes
    assert pg_b.check_and_update_oidc_iat("oidc:legacy", iat=100, exp=int(time.time()) + 300) is True
    assert shared.writes == writes_before
    # Stale iat performs zero writes and returns False.
    assert pg_b.check_and_update_oidc_iat("oidc:legacy", iat=99, exp=int(time.time()) + 300) is False
    assert shared.writes == writes_before
    # Missing iat when a positive iat is already recorded fails closed with zero writes.
    assert pg_b.check_and_update_oidc_iat("oidc:legacy", iat=None, exp=int(time.time()) + 300) is False
    assert shared.writes == writes_before

    # save_oidc_txn cap enforced.
    with pytest.raises(OAuthLimit):
        for i in range(3):
            pg_a.save_oidc_txn(f"st-{i}", {"nonce": "n", "code_verifier": "v"}, ttl_s=60.0, max_pending=2)

    # Cross-instance OIDC login on replica A -> callback on replica B.
    ftv_a = FileTokenVerifier(tok_file, tdir, oidc_verifier=oidc)
    ftv_b = FileTokenVerifier(tok_file, tdir, oidc_verifier=oidc)
    ftv_a.attach_oauth_store(pg_a)
    ftv_b.attach_oauth_store(pg_b)
    svc_a = OAuthService(
        static=ftv_a,
        store=pg_a,
        issuer="http://127.0.0.1:47998",
        resource="http://127.0.0.1:47998",
        patterns=("http://127.0.0.1:*",),
        prefixes=[""],
        passphrase=None,
        failure_limit=8,
        oidc_verifier=oidc,
        oidc_client_id="rk",
    )
    svc_b = OAuthService(
        static=ftv_b,
        store=pg_b,
        issuer="http://127.0.0.1:47998",
        resource="http://127.0.0.1:47998",
        patterns=("http://127.0.0.1:*",),
        prefixes=[""],
        passphrase=None,
        failure_limit=8,
        oidc_verifier=oidc,
        oidc_client_id="rk",
    )
    app_a = Starlette(routes=[Route("/oauth/oidc/login", svc_a.oidc_login, methods=["GET"])])
    app_b = Starlette(routes=[Route("/oauth/oidc/callback", svc_b.oidc_callback, methods=["GET"])])
    now = int(time.time())
    with TestClient(app_a, base_url="http://127.0.0.1:47998") as ca, TestClient(
        app_b, base_url="http://127.0.0.1:47998"
    ) as cb:
        r_login = ca.get("/oauth/oidc/login", follow_redirects=False)
        assert r_login.status_code == 302
        qs = parse_qs(urlsplit(r_login.headers["location"]).query)
        st, nn = qs["state"][0], qs["nonce"][0]

        tok_demoted = jwt.encode(
            {"iss": issuer, "aud": "rk", "sub": "bob", "iat": now, "exp": now + 600, "nonce": nn, "group": "eng"},
            priv,
            algorithm="RS256",
            headers={"kid": "k1"},
        )
        monkeypatch.setattr(
            "recallkeeper_mcp.oauth_flow.exchange_oidc_code",
            lambda **kw: exchange_oidc_code(**kw, http_post=lambda _e, _f: {"id_token": tok_demoted}),
        )
        cb.cookies.update(r_login.cookies)
        r_cb = cb.get(f"/oauth/oidc/callback?state={st}&code=good")
        assert r_cb.status_code == 200
        assert r_cb.json()["role"] == "member"
        # Replayed callback fails on replica B (single-use shared pop).
        assert cb.get(f"/oauth/oidc/callback?state={st}&code=good").status_code == 400

    # Cross-instance JWT iat demotion: replica B accepted iat=now (member);
    # replica A must reject older iat=now-60 (admin).
    tok_old_admin = jwt.encode(
        {"iss": issuer, "aud": "rk", "sub": "bob", "iat": now - 60, "exp": now + 600, "group": "admins"},
        priv,
        algorithm="RS256",
        headers={"kid": "k1"},
    )
    assert asyncio.run(ftv_a.verify_token(tok_old_admin)) is None
    acc_ok = asyncio.run(ftv_a.verify_token(tok_demoted))
    assert acc_ok is not None
    assert get_policy(acc_ok.client_id).role == "member"

    # Fail-closed when shared OAuth store raises ValueError during verify_token().
    def fail_check(*_a: Any, **_kw: Any) -> bool:
        raise ValueError("store down")

    monkeypatch.setattr(pg_a, "check_and_update_oidc_iat", fail_check)
    assert asyncio.run(ftv_a.verify_token(tok_demoted)) is None

    # Local OAuthStore also supports save/pop/check_and_update_oidc_iat.
    disk_store = OAuthStore(tmp_path / "disk")
    disk_store.save_oidc_txn("k", {"nonce": "n1", "code_verifier": "v1"}, ttl_s=60.0)
    assert disk_store.pop_oidc_txn("k", ttl_s=60.0) is not None
    assert disk_store.pop_oidc_txn("k", ttl_s=60.0) is None
    assert disk_store.check_and_update_oidc_iat("oidc:1", iat=10, exp=now + 60) is True
    assert disk_store.check_and_update_oidc_iat("oidc:1", iat=9, exp=now + 60) is False

    # server.create_mcp_server attaches PostgresOAuthStore when oauth_enabled=False and OIDC+PG set.
    created_stores: list[Any] = []

    class _DummyPgOAuth:
        def __init__(self, dsn_arg: str) -> None:
            self.dsn = dsn_arg
            created_stores.append(self)

        def close(self) -> None:
            return None

    monkeypatch.setattr(server, "PostgresOAuthStore", _DummyPgOAuth)
    sql_store = MemoryStore(
        tmp_path / "s2.db",
        EmbeddingService(model_name="disabled", enabled=False, _model=None),
        allow_create=True,
    )
    try:
        cfg_pg_oidc = _base_settings(tmp_path, oauth_enabled=False, database_url=dsn)
        ftv_c = FileTokenVerifier(tok_file, tdir, oidc_verifier=oidc)
        mcp_c = server.create_mcp_server(cfg_pg_oidc, sql_store, verifier=ftv_c)
        assert len(created_stores) == 1
        assert ftv_c._oauth_store is created_stores[0]
        assert getattr(mcp_c, "_recallkeeper_oauth_store") is created_stores[0]
    finally:
        sql_store.close()
