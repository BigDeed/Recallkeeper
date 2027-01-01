"""Regression tests for v1.0.1 Wave 2 security fixes (M01-M06)."""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from recallkeeper_mcp import oauth_store, oidc_auth, rate_limit, token_admin
from recallkeeper_mcp.oauth_store import OAuthLimit, PostgresOAuthStore
from recallkeeper_mcp.oidc_auth import OidcVerifier, _fetch_jwks_http, exchange_oidc_code
from recallkeeper_mcp.rate_limit import PostgresRateLimitBackend
from recallkeeper_mcp.secrets_guard import find_secret


def _rsa_jwk(priv: rsa.RSAPrivateKey, kid: str) -> dict[str, Any]:
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(priv.public_key()))
    jwk["kid"] = kid
    jwk["alg"] = "RS256"
    jwk["use"] = "sig"
    return jwk


def test_m01_token_admin_revoke_token_revokes_postgres_oauth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tdir = tmp_path / "tokens"
    tdir.mkdir(exist_ok=True)
    tok_path = tdir / "juno"
    tok_path.write_text("tok-" + "placeholder-value-123456\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(tok_path, 0o600)

    revoked: list[tuple[str, str]] = []
    closed: list[bool] = []

    class _FakePgOAuth:
        def __init__(self, dsn: str) -> None:
            self.dsn = dsn

        def revoke_bot(self, bot: str) -> int:
            revoked.append((self.dsn, bot))
            return 1

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(token_admin, "PostgresOAuthStore", _FakePgOAuth)
    pg_url = "postgresql://svc:pw@db.example.test/rk"
    token_admin.revoke_token("juno", tokens_dir=tdir, data_dir=tmp_path, database_url=pg_url)
    assert revoked == [(pg_url, "juno")]
    assert closed == [True]


def test_m02_and_m03_postgres_oauth_and_rate_limit_reconnect_reseed_and_dead_conn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # M02: PostgresOAuthStore resets _schema_ready on _drop_conn, retries once on stale conn,
    # and re-seeds missing row 1 in _read_locked without throwing forever.
    state: dict[str, Any] = {"row": None, "fail_next": False, "rollback_boom": False}
    opened: list[Any] = []

    class _Cur:
        def __init__(self, conn: Any) -> None:
            self._conn = conn
            self._rows: list[tuple[Any, ...]] = []

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
            norm = " ".join(sql.split())
            self._rows = []
            if norm.startswith("CREATE TABLE"):
                return
            if norm.startswith("INSERT INTO oauth_state"):
                if state["row"] is None:
                    state["row"] = str(params[0])
                return
            if state["fail_next"]:
                state["fail_next"] = False
                raise RuntimeError("server closed the connection unexpectedly")
            if norm.startswith("SELECT state_json FROM oauth_state WHERE id = 1"):
                self._rows = [(state["row"],)] if state["row"] is not None else []
                return
            if norm.startswith("UPDATE oauth_state SET state_json ="):
                state["row"] = str(params[0])
                return
            raise AssertionError(f"Unexpected SQL: {norm}")

        def fetchone(self) -> tuple[Any, ...] | None:
            return self._rows[0] if self._rows else None

    class _Conn:
        def __init__(self) -> None:
            self.closed = False

        def cursor(self) -> _Cur:
            return _Cur(self)

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            if state["rollback_boom"]:
                raise RuntimeError("dead socket on rollback")

        def close(self) -> None:
            self.closed = True

    def mk_conn(_u: str) -> _Conn:
        c = _Conn()
        opened.append(c)
        return c

    dsn = "postgresql://svc:pw@db.example.test/rk"
    store = PostgresOAuthStore(dsn, connect_fn=mk_conn)
    c1 = store.register_client(
        {
            "redirect_uris": ["https://client.example.test/cb"],
            "grant_types": ["authorization_code", "refresh_token"],
            "client_name": "Demo",
        }
    )
    assert len(opened) == 1
    assert store._schema_ready is True

    # Simulate idle drop on cached conn -> retries once on fresh conn and succeeds.
    state["fail_next"] = True
    assert store.get_client(c1["client_id"]) is not None
    assert len(opened) == 2
    assert opened[0].closed is True

    # Simulate missing row 1 on _read_locked -> re-seeds cleanly and returns None.
    state["row"] = None
    assert store.get_client(c1["client_id"]) is None
    assert state["row"] is not None

    # _drop_conn resets _schema_ready.
    store._drop_conn()
    assert store._schema_ready is False

    # M03: rollback failure inside except (OAuthLimit, ValueError) drops dead conn.
    raw = json.loads(state["row"])
    for i in range(oauth_store.MAX_CLIENTS):
        raw["clients"][f"id-{i}"] = {"client_id": f"id-{i}"}
    state["row"] = json.dumps(raw)
    store.get_client("id-0")
    assert store._conn is not None
    dead_conn = store._conn
    state["rollback_boom"] = True
    with pytest.raises(OAuthLimit):
        store.register_client(
            {
                "redirect_uris": ["https://client.example.test/cb"],
                "grant_types": ["authorization_code", "refresh_token"],
                "client_name": "Overflow",
            }
        )
    assert store._conn is None
    assert dead_conn.closed is True

    # Verify psycopg.connect receives connect_timeout=5 when connect_fn is None.
    seen_timeouts: list[int | None] = []

    class _FakePsycopg:
        @staticmethod
        def connect(_dsn: str, **kw: Any) -> _Conn:
            seen_timeouts.append(kw.get("connect_timeout"))
            return _Conn()

    monkeypatch.setitem(__import__("sys").modules, "psycopg", _FakePsycopg)
    s_live = PostgresOAuthStore(dsn)
    s_live._open_conn()
    assert seen_timeouts == [5]

    # M02: PostgresRateLimitBackend retries once on stale conn, resets _schema_ready,
    # and passes connect_timeout=5.
    rl_state: dict[str, Any] = {"fail_next": False, "hits": []}
    rl_opened: list[Any] = []

    class _RlCur:
        def __init__(self) -> None:
            self._rows: list[tuple[Any, ...]] = []

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
            norm = " ".join(sql.split())
            self._rows = []
            if norm.startswith("CREATE "):
                return
            if rl_state["fail_next"]:
                rl_state["fail_next"] = False
                raise RuntimeError("stale conn")
            if "COUNT(*)" in norm:
                self._rows = [(0,)]
                return
            if norm.startswith("INSERT INTO rate_limit_hits"):
                rl_state["hits"].append(params)
                return

        def fetchone(self) -> tuple[Any, ...] | None:
            return self._rows[0] if self._rows else None

    class _RlConn:
        def __init__(self) -> None:
            self.closed = False

        def cursor(self) -> _RlCur:
            return _RlCur()

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    rl_backend = PostgresRateLimitBackend(
        dsn, connect_fn=lambda _u: (rl_opened.append(_RlConn()) or rl_opened[-1])
    )
    assert rl_backend.check_and_record("ip:1.2.3.4", limit=5, now=1000.0) is True
    rl_state["fail_next"] = True
    assert rl_backend.check_and_record("ip:1.2.3.4", limit=5, now=1001.0) is True
    assert len(rl_opened) == 2
    assert rl_opened[0].closed is True
    assert rl_backend._retry_after == 0.0
    rl_backend._drop_conn()
    assert rl_backend._schema_ready is False

    seen_timeouts.clear()
    rl_live = rate_limit.PostgresRateLimitBackend(dsn)
    rl_live._open_conn()
    assert seen_timeouts == [5]


def test_m04_and_m05_oidc_ip_pinning_sni_and_failure_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # M04: _resolve_pinned_target pins IPv4 and IPv6 while preserving Host and sni_hostname.
    monkeypatch.setattr(
        oidc_auth.socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    p_url, hdrs, ext = oidc_auth._resolve_pinned_target(
        "https://idp.example.test/jwks", what="oidc_jwks_url"
    )
    assert p_url == "https://93.184.216.34/jwks"
    assert hdrs == {"Host": "idp.example.test"}
    assert ext == {"sni_hostname": "idp.example.test"}

    # IPv6 bracketing + non-default port.
    p6_url, hdrs6, ext6 = oidc_auth._build_pinned_request_target(
        "https://idp.example.test:8443/token", "2001:db8::1"
    )
    assert p6_url == "https://[2001:db8::1]:8443/token"
    assert hdrs6 == {"Host": "idp.example.test:8443"}
    assert ext6 == {"sni_hostname": "idp.example.test"}

    # Mock transport still works cleanly for _fetch_jwks_http and exchange_oidc_code.
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = _rsa_jwk(priv, "k1")
    mock_jwks = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"keys": [jwk]})
    )
    assert _fetch_jwks_http("https://idp.example.test/jwks", transport=mock_jwks)["keys"] == [jwk]

    now = int(time.time())
    id_tok = jwt.encode(
        {
            "iss": "https://idp.example.test",
            "aud": "rk",
            "sub": "u1",
            "nonce": "nn",
            "iat": now,
            "exp": now + 300,
            "group": "eng",
        },
        priv,
        algorithm="RS256",
        headers={"kid": "k1"},
    )
    ov = OidcVerifier(
        issuer="https://idp.example.test",
        audience="rk",
        jwks_url="https://idp.example.test/jwks",
        claim_map={"rules": [{"match": {"group": "eng"}, "policy": {"allowed_bots": ["juno"]}}]},
        jwks_fetcher=lambda _u: {"keys": [jwk]},
    )
    mock_tok = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"id_token": id_tok})
    )
    acc, _ = exchange_oidc_code(
        token_endpoint="https://idp.example.test/token",
        client_id="rk",
        code="abc",
        redirect_uri="https://rk.example.test/cb",
        code_verifier="v" * 48,
        verifier=ov,
        expected_nonce="nn",
        transport=mock_tok,
    )
    assert acc.client_id.startswith("oidc:")

    # M05: Distinct unknown kids respect _JWKS_FAILURE_BACKOFF_S during an IdP outage.
    calls = 0

    def flaky(_u: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"keys": [jwk]}
        raise RuntimeError("idp down")

    ov_down = OidcVerifier(
        issuer="https://idp.example.test",
        audience="rk",
        jwks_url="https://idp.example.test/jwks",
        claim_map={"rules": [{"match": {"group": "eng"}, "policy": {"allowed_bots": ["juno"]}}]},
        jwks_fetcher=flaky,
    )
    assert ov_down.verify_jwt(id_tok) is not None
    for i in range(5):
        bad_kid = jwt.encode(
            {"iss": "https://idp.example.test", "aud": "rk", "sub": "u1", "exp": now + 300, "group": "eng"},
            priv,
            algorithm="RS256",
            headers={"kid": f"bad-{i}"},
        )
        assert ov_down.verify_jwt(bad_kid) is None
    assert calls == 2


def test_m06_secrets_guard_closes_four_bypasses_without_prose_fps() -> None:
    assert find_secret("https://:" + "tok_" + "secret123456@example.com/api") == "URL with embedded credentials"
    assert find_secret("password: 'see " + "my real secret 999'") == "password, PIN or token"
    assert find_secret("passcode: 'one two " + "three four'") == "password, PIN or token"
    assert find_secret("password: '" + "secretword'") == "password, PIN or token"
    assert find_secret("api_key: '" + "alphatoken'") == "password, PIN or token"

    # Existing prose / placeholder examples remain clean.
    for safe in (
        "the Wi-Fi password is in the password manager",
        "password: 'see vault entry'",
        'secret: "in the safe"',
        '{"password": "none", "note": "hello world"}',
        "password: 'short'",
        '{"secret": "alpha1"}',
        '{"password": "redacted"}',
    ):
        assert find_secret(safe) is None, safe
