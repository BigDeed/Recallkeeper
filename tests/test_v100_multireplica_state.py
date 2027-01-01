"""Wave 3 tests: PostgresOAuthStore, PostgresRateLimitBackend, and multi-replica sharing."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from recallkeeper_mcp import server
from recallkeeper_mcp.auth import FileTokenVerifier, generate_token
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.oauth_flow import (
    DualTokenVerifier,
    OAuthService,
    build_oauth_service,
    install_resource_metadata,
    register_oauth_routes,
)
from recallkeeper_mcp.oauth_store import (
    MAX_CLIENTS,
    MAX_GRANTS,
    MAX_TRANSACTIONS,
    OAuthLimit,
    PostgresOAuthStore,
    is_postgres_url,
    token_hash,
)
from recallkeeper_mcp.rate_limit import PostgresRateLimitBackend, RateLimitMiddleware
from recallkeeper_mcp.store import MemoryStore


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(path, 0o600)


def _pkce_pair() -> tuple[str, str]:
    verifier = "v" * 48
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .decode("ascii")
        .rstrip("=")
    )
    return verifier, challenge


class _SharedPgState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.oauth_row_lock = threading.Lock()
        self.rl_locks: dict[str, threading.Lock] = {}
        self.oauth_state: dict[int, str] = {}
        self.rate_limit_hits: list[tuple[str, float]] = []
        self.queries: list[str] = []


class _SharedPgCursor:
    def __init__(self, state: _SharedPgState, held_locks: list[threading.Lock]) -> None:
        self._s = state
        self._held = held_locks
        self._rows: list[tuple[Any, ...]] = []

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        self._s.queries.append(norm)
        self._rows = []

        if norm.startswith("CREATE TABLE IF NOT EXISTS") or norm.startswith("CREATE INDEX IF NOT EXISTS"):
            return
        if norm.startswith("INSERT INTO oauth_state"):
            with self._s.lock:
                self._s.oauth_state.setdefault(1, str(params[0]))
            return
        if norm == "SELECT state_json FROM oauth_state WHERE id = 1 FOR UPDATE":
            if self._s.oauth_row_lock not in self._held:
                self._s.oauth_row_lock.acquire()
                self._held.append(self._s.oauth_row_lock)
            raw = self._s.oauth_state.get(1)
            self._rows = [(raw,)] if raw is not None else []
            return
        if norm == "SELECT state_json FROM oauth_state WHERE id = 1":
            with self._s.lock:
                raw = self._s.oauth_state.get(1)
            self._rows = [(raw,)] if raw is not None else []
            return
        if norm.startswith("UPDATE oauth_state SET state_json ="):
            with self._s.lock:
                self._s.oauth_state[1] = str(params[0])
            return
        if norm.startswith("SELECT pg_advisory_xact_lock(hashtextextended("):
            key = str(params[0])
            with self._s.lock:
                lk = self._s.rl_locks.setdefault(key, threading.Lock())
            if lk not in self._held:
                lk.acquire()
                self._held.append(lk)
            self._rows = [(0,)]
            return
        if norm.startswith("SELECT COUNT(*) FROM rate_limit_hits WHERE bucket_key = %s AND hit_ts > %s"):
            key, cutoff = str(params[0]), float(params[1])
            with self._s.lock:
                cnt = sum(1 for k, ts in self._s.rate_limit_hits if k == key and ts > cutoff)
            self._rows = [(cnt,)]
            return
        if norm.startswith("INSERT INTO rate_limit_hits"):
            with self._s.lock:
                self._s.rate_limit_hits.append((str(params[0]), float(params[1])))
            return
        if norm.startswith("DELETE FROM rate_limit_hits WHERE hit_ts <= %s"):
            cutoff = float(params[0])
            with self._s.lock:
                self._s.rate_limit_hits = [
                    (k, ts) for k, ts in self._s.rate_limit_hits if ts > cutoff
                ]
            return
        raise AssertionError(f"Unexpected SQL: {norm}")

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class _SharedPgConn:
    def __init__(self, state: _SharedPgState, close_log: list[bool] | None = None) -> None:
        self._s = state
        self._held: list[threading.Lock] = []
        self._close_log = close_log

    def cursor(self) -> _SharedPgCursor:
        return _SharedPgCursor(self._s, self._held)

    def _release(self) -> None:
        while self._held:
            lk = self._held.pop()
            lk.release()

    def commit(self) -> None:
        self._release()

    def rollback(self) -> None:
        self._release()

    def close(self) -> None:
        self._release()
        if self._close_log is not None:
            self._close_log.append(True)


def _settings(tmp_path: Path, db_url: str, *, rate_limit: int = 100) -> Settings:
    return Settings(
        data_dir=tmp_path,
        token_file=tmp_path / "token",
        tokens_dir=tmp_path / "tokens",
        host="127.0.0.1",
        port=47996,
        max_content_bytes=65536,
        rate_limit_per_minute=rate_limit,
        toolsets="all",
        oauth_enabled=True,
        oauth_issuer="https://rk.example.test",
        oauth_resource="https://rk.example.test/mcp",
        oauth_redirect_allow=("https://client.example.test/cb",),
        database_url=db_url,
    )


def test_postgres_oauth_store_hashes_limits_no_dsn_leak_and_close() -> None:
    pw = "pg" + "_secret_pw_999"
    dsn = f"postgresql://svc:{pw}@db.example.test/rk"
    assert is_postgres_url(dsn) is True
    assert is_postgres_url("sqlite:///a.db") is False

    with pytest.raises(ValueError):
        PostgresOAuthStore("sqlite:///not-pg.db")

    def bad_connect(_u: str) -> Any:
        raise RuntimeError(f"connection failed for {dsn}")

    bad_store = PostgresOAuthStore(dsn, connect_fn=bad_connect)
    assert pw not in repr(bad_store)
    with pytest.raises(ValueError) as exc_info:
        bad_store.get_client("c1")
    assert pw not in str(exc_info.value)

    state = _SharedPgState()
    closes: list[bool] = []
    store = PostgresOAuthStore(dsn, connect_fn=lambda _u: _SharedPgConn(state, closes))
    assert pw not in repr(store)

    client = store.register_client(
        {
            "redirect_uris": ["https://client.example.test/cb"],
            "grant_types": ["authorization_code", "refresh_token"],
            "client_name": "Demo",
        }
    )
    verifier, challenge = _pkce_pair()
    txn = store.create_transaction(
        {
            "client_id": client["client_id"],
            "client_name": "Demo",
            "redirect_uri": "https://client.example.test/cb",
            "code_challenge": challenge,
            "state": "st-1",
            "resource": "https://rk.example.test/mcp",
        }
    )
    raw_code = store.issue_code(txn["id"], "fleet")
    assert raw_code is not None
    stored_raw = state.oauth_state[1]
    assert raw_code not in stored_raw
    assert token_hash(raw_code) in stored_raw
    assert any("FOR UPDATE" in q for q in state.queries)

    tok_res = store.exchange_code(
        client_id=client["client_id"],
        code=raw_code,
        redirect_uri="https://client.example.test/cb",
        code_verifier=verifier,
        resource="https://rk.example.test/mcp",
        expected_resource="https://rk.example.test/mcp",
    )
    assert tok_res["ok"] is True
    stored_after = state.oauth_state[1]
    assert tok_res["access_token"] not in stored_after
    assert tok_res["refresh_token"] not in stored_after
    assert token_hash(tok_res["access_token"]) in stored_after
    assert token_hash(tok_res["refresh_token"]) in stored_after

    # Caps enforced.
    cap_state = _SharedPgState()
    cap_store = PostgresOAuthStore(dsn, connect_fn=lambda _u: _SharedPgConn(cap_state))
    for i in range(MAX_CLIENTS):
        c = cap_store.register_client(
            {
                "redirect_uris": ["https://client.example.test/cb"],
                "grant_types": ["authorization_code", "refresh_token"],
                "client_name": f"c{i}",
            }
        )
    with pytest.raises(OAuthLimit, match="clients"):
        cap_store.register_client(
            {
                "redirect_uris": ["https://client.example.test/cb"],
                "grant_types": ["authorization_code", "refresh_token"],
                "client_name": "overflow",
            }
        )
    for _ in range(MAX_TRANSACTIONS):
        cap_store.create_transaction(
            {
                "client_id": c["client_id"],
                "client_name": "c",
                "redirect_uri": "https://client.example.test/cb",
                "code_challenge": challenge,
                "state": "s",
                "resource": "https://rk.example.test/mcp",
            }
        )
    with pytest.raises(OAuthLimit, match="transactions"):
        cap_store.create_transaction(
            {
                "client_id": c["client_id"],
                "client_name": "c",
                "redirect_uri": "https://client.example.test/cb",
                "code_challenge": challenge,
                "state": "s",
                "resource": "https://rk.example.test/mcp",
            }
        )

    grant_state = _SharedPgState()
    grant_store = PostgresOAuthStore(dsn, connect_fn=lambda _u: _SharedPgConn(grant_state))
    gc = grant_store.register_client(
        {
            "redirect_uris": ["https://client.example.test/cb"],
            "grant_types": ["authorization_code", "refresh_token"],
            "client_name": "gc",
        }
    )
    raw_state = json.loads(grant_state.oauth_state[1])
    now_i = int(time.time())
    for i in range(MAX_GRANTS):
        raw_state["grants"][f"g{i}"] = {
            "id": f"g{i}",
            "oauth_client_id": gc["client_id"],
            "bot_client_id": "fleet",
            "redirect_uri": "https://client.example.test/cb",
            "resource": "https://rk.example.test/mcp",
            "created_at": now_i,
            "tokens_valid_until": now_i + 3600,
            "revoked": False,
        }
    grant_state.oauth_state[1] = json.dumps(raw_state)
    t_over = grant_store.create_transaction(
        {
            "client_id": gc["client_id"],
            "client_name": "gc",
            "redirect_uri": "https://client.example.test/cb",
            "code_challenge": challenge,
            "state": "s",
            "resource": "https://rk.example.test/mcp",
        }
    )
    with pytest.raises(OAuthLimit, match="grants"):
        grant_store.issue_code(t_over["id"], "fleet")

    store.close()
    store.close()
    assert closes == [True]


def test_postgres_rate_limit_window_cleanup_no_dsn_leak_and_fail_open() -> None:
    pw = "rl" + "_secret_pw_888"
    dsn = f"postgresql://svc:{pw}@db.example.test/rk"
    with pytest.raises(ValueError):
        PostgresRateLimitBackend("http://not-pg.example")

    state = _SharedPgState()
    closes: list[bool] = []
    backend = PostgresRateLimitBackend(dsn, connect_fn=lambda _u: _SharedPgConn(state, closes))
    assert pw not in repr(backend)

    t0 = 1_700_000_000.0
    assert backend.check_and_record("ip:1.2.3.4", limit=2, now=t0) is True
    assert backend.check_and_record("ip:1.2.3.4", limit=2, now=t0 + 10) is True
    assert backend.check_and_record("ip:1.2.3.4", limit=2, now=t0 + 20) is False
    # After 60s window expires, allowed again; after >120s stale rows are pruned.
    assert backend.check_and_record("ip:1.2.3.4", limit=2, now=t0 + 130) is True
    assert len(state.rate_limit_hits) == 1
    backend.close()
    assert closes == [True]

    # Transient Postgres outage fails open to local memory (never 500s /livez).
    def failing_connect(_u: str) -> Any:
        raise RuntimeError(f"down {dsn}")

    broken = PostgresRateLimitBackend(dsn, connect_fn=failing_connect)
    mini = Starlette(
        routes=[
            Route("/livez", lambda _r: JSONResponse({"ok": True}), methods=["GET"]),
            Route("/readyz", lambda _r: JSONResponse({"ok": True}), methods=["GET"]),
            Route("/mcp", lambda _r: JSONResponse({"ok": True}), methods=["GET"]),
        ]
    )
    mini.add_middleware(RateLimitMiddleware, max_per_minute=2, backend=broken)
    with TestClient(mini) as client:
        assert client.get("/livez").status_code == 200
        assert client.get("/readyz").status_code == 200
        assert client.get("/mcp").status_code == 200
        assert client.get("/mcp").status_code == 200
        assert client.get("/mcp").status_code == 429
        assert client.get("/livez").status_code == 200
        assert client.get("/readyz").status_code == 200


def test_two_replicas_share_oauth_pkce_revocation_and_rate_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECALLKEEPER_BACKGROUND_JOBS", "0")
    dsn = "postgresql://svc:pw@db.example.test/rk"
    tok_file = tmp_path / "token"
    fleet_tok = generate_token()
    _write_token(tok_file, fleet_tok)
    cfg = _settings(tmp_path, dsn, rate_limit=4)

    shared = _SharedPgState()
    oauth_a = PostgresOAuthStore(dsn, connect_fn=lambda _u: _SharedPgConn(shared))
    oauth_b = PostgresOAuthStore(dsn, connect_fn=lambda _u: _SharedPgConn(shared))
    rl_a = PostgresRateLimitBackend(dsn, connect_fn=lambda _u: _SharedPgConn(shared))
    rl_b = PostgresRateLimitBackend(dsn, connect_fn=lambda _u: _SharedPgConn(shared))

    # Build two independent ASGI replicas sharing only PostgresOAuthStore + PostgresRateLimitBackend.
    def _build_replica(
        sub: str,
        oauth_store: PostgresOAuthStore,
        rl_backend: PostgresRateLimitBackend,
        limit: int,
    ) -> tuple[Any, OAuthService, MemoryStore]:
        rdir = tmp_path / sub
        rdir.mkdir(exist_ok=True)
        rtok = rdir / "token"
        _write_token(rtok, fleet_tok)
        rcfg = _settings(rdir, dsn, rate_limit=limit)
        rcfg_no_auto = Settings(
            data_dir=rdir,
            token_file=rtok,
            tokens_dir=rdir / "tokens",
            host="127.0.0.1",
            port=47996,
            max_content_bytes=65536,
            rate_limit_per_minute=limit,
            toolsets="all",
            oauth_enabled=False,
            oauth_issuer="https://rk.example.test",
            oauth_resource="https://rk.example.test/mcp",
            oauth_redirect_allow=("https://client.example.test/cb",),
            database_url=dsn,
        )
        rstore = MemoryStore(
            rdir / "mem.db",
            EmbeddingService(model_name="disabled", enabled=False, _model=None),
            allow_create=True,
        )
        verifier = FileTokenVerifier(rtok, rdir / "tokens")
        svc = build_oauth_service(rcfg, verifier, oauth_store=oauth_store)
        dual = DualTokenVerifier(verifier, svc)
        mcp = server.create_mcp_server(rcfg_no_auto, rstore, verifier=verifier)
        mcp._token_verifier = dual
        setattr(mcp, "_recallkeeper_oauth_store", oauth_store)
        register_oauth_routes(mcp, svc)
        install_resource_metadata(mcp, svc)
        app = server.build_http_app(mcp, rcfg_no_auto, rstore, rate_limit_backend=rl_backend)
        return app, svc, rstore

    app_a, svc_a, store_a = _build_replica("rep_a", oauth_a, rl_a, limit=50)
    app_b, svc_b, store_b = _build_replica("rep_b", oauth_b, rl_b, limit=50)
    try:
        verifier_str, challenge = _pkce_pair()
        with TestClient(app_a, base_url="https://rk.example.test") as ca, TestClient(
            app_b, base_url="https://rk.example.test"
        ) as cb:
            # Register client + authorize + issue code on replica A.
            reg = ca.post(
                "/register",
                json={"redirect_uris": ["https://client.example.test/cb"], "client_name": "Shared"},
            )
            assert reg.status_code == 201
            cid = reg.json()["client_id"]
            auth_get = ca.get(
                "/authorize",
                params={
                    "response_type": "code",
                    "client_id": cid,
                    "redirect_uri": "https://client.example.test/cb",
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                    "resource": "https://rk.example.test/mcp",
                    "state": "xyz",
                },
            )
            assert auth_get.status_code == 200
            csrf_cookie = auth_get.cookies["rk_oauth_csrf"]
            txn_id = auth_get.text.split('name="txn" value="', 1)[1].split('"', 1)[0]
            auth_post = ca.post(
                "/authorize",
                data={"txn": txn_id, "csrf": csrf_cookie, "bot": "fleet", "proof": fleet_tok},
                cookies={"rk_oauth_csrf": csrf_cookie},
                follow_redirects=False,
            )
            assert auth_post.status_code == 302
            code = parse_qs(urlsplit(auth_post.headers["location"]).query)["code"][0]

            # Exchange code on replica B across replicas.
            tok = cb.post(
                "/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": cid,
                    "code": code,
                    "redirect_uri": "https://client.example.test/cb",
                    "code_verifier": verifier_str,
                    "resource": "https://rk.example.test/mcp",
                },
            )
            assert tok.status_code == 200
            access_token = tok.json()["access_token"]

            # First verify access token works on both replicas via shared PostgresOAuthStore.
            assert svc_a.verify_access_token(access_token) is not None
            assert svc_b.verify_access_token(access_token) is not None

            # Revoke on replica B -> immediately invalid on replica A.
            assert oauth_b.revoke_bot("fleet") == 1
            assert svc_a.verify_access_token(access_token) is None

            # Replay rejected on replica B.
            replay = cb.post(
                "/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": cid,
                    "code": code,
                    "redirect_uri": "https://client.example.test/cb",
                    "code_verifier": verifier_str,
                    "resource": "https://rk.example.test/mcp",
                },
            )
            assert replay.status_code == 400
    finally:
        rl_a.close()
        rl_b.close()

    # Shared max_per_minute=4 across two independent RateLimitMiddleware replicas.
    rl_shared = _SharedPgState()
    rl1 = PostgresRateLimitBackend(dsn, connect_fn=lambda _u: _SharedPgConn(rl_shared))
    rl2 = PostgresRateLimitBackend(dsn, connect_fn=lambda _u: _SharedPgConn(rl_shared))

    def _ok(_req: Request) -> JSONResponse:
        return JSONResponse({"ok": True})

    m1 = Starlette(
        routes=[
            Route("/livez", _ok, methods=["GET"]),
            Route("/readyz", _ok, methods=["GET"]),
            Route("/mcp", _ok, methods=["GET"]),
        ]
    )
    m1.add_middleware(RateLimitMiddleware, max_per_minute=cfg.rate_limit_per_minute, backend=rl1)
    m2 = Starlette(
        routes=[
            Route("/livez", _ok, methods=["GET"]),
            Route("/readyz", _ok, methods=["GET"]),
            Route("/mcp", _ok, methods=["GET"]),
        ]
    )
    m2.add_middleware(RateLimitMiddleware, max_per_minute=cfg.rate_limit_per_minute, backend=rl2)
    try:
        with TestClient(m1) as c1, TestClient(m2) as c2:
            assert c1.get("/mcp").status_code == 200
            assert c2.get("/mcp").status_code == 200
            assert c1.get("/mcp").status_code == 200
            assert c2.get("/mcp").status_code == 200
            assert c1.get("/mcp").status_code == 429
            assert c2.get("/mcp").status_code == 429
            assert c1.get("/livez").status_code == 200
            assert c2.get("/readyz").status_code == 200
    finally:
        rl1.close()
        rl2.close()
        del store_a, store_b
