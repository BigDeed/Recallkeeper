"""Tests for v0.5.0 Wave 3 OIDC SSO / CI workload JWT auth and Wave 3 Settings fields."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from recallkeeper_mcp.auth import FileTokenVerifier, generate_token
from recallkeeper_mcp.client_policy import get_policy
from recallkeeper_mcp.config import load_settings
from recallkeeper_mcp.oauth_flow import OAuthService
from recallkeeper_mcp.oauth_store import OAuthStore
from recallkeeper_mcp.oidc_auth import (
    OidcVerifier,
    build_oidc_login_url,
    exchange_oidc_code,
    generate_pkce_pair,
    validate_oidc_callback,
)


def _b64u(num: int, length: int) -> str:
    return base64.urlsafe_b64encode(num.to_bytes(length, "big")).decode("ascii").rstrip("=")


def _rsa_jwk(key: rsa.RSAPrivateKey, kid: str) -> dict[str, Any]:
    pub = key.public_key().public_numbers()
    n_bytes = (pub.n.bit_length() + 7) // 8
    e_bytes = (pub.e.bit_length() + 7) // 8
    return {"kty": "RSA", "use": "sig", "alg": "RS256", "kid": kid, "n": _b64u(pub.n, n_bytes), "e": _b64u(pub.e, e_bytes)}


def _ec_jwk(key: ec.EllipticCurvePrivateKey, kid: str) -> dict[str, Any]:
    pub = key.public_key().public_numbers()
    return {"kty": "EC", "use": "sig", "alg": "ES256", "crv": "P-256", "kid": kid, "x": _b64u(pub.x, 32), "y": _b64u(pub.y, 32)}


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    os.chmod(path, 0o600)


_CLAIM_MAP: dict[str, Any] = {
    "principal_claim": "email",
    "rules": [
        {
            "match": {"groups": "eng-admins"},
            "policy": {
                "allowed_bots": ["juno"],
                "role": "admin",
                "teams": ["eng"],
                "projects": ["api"],
                "toolsets": ["all"],
                "sensitivity_read": ["internal", "confidential"],
                "owner_words": False,
                "write": True,
            },
        },
        {
            "match": {"repository": "example-org/service"},
            "policy": {
                "allowed_bots": ["juno"],
                "role": "service",
                "projects": ["service"],
                "toolsets": ["core", "bubbles"],
                "write": True,
            },
        },
    ],
}


def test_wave3_settings_defaults_and_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    keys = (
        "CONSOLE",
        "DATABASE_URL",
        "WEBHOOK_URL",
        "OIDC_ISSUER",
        "OIDC_AUDIENCE",
        "OIDC_JWKS_URL",
        "OIDC_JWKS_FILE",
        "OIDC_CLIENT_ID",
        "OIDC_CLIENT_SECRET_FILE",
        "OIDC_CLAIM_MAP_FILE",
    )
    for k in keys:
        monkeypatch.delenv(f"RECALLKEEPER_{k}", raising=False)
        monkeypatch.delenv(f"NEURALINK_{k}", raising=False)
    s = load_settings()
    assert s.console_enabled is False
    assert s.database_url is None
    assert s.webhook_url is None
    assert s.oidc_issuer is None
    assert s.oidc_jwks_file is None

    monkeypatch.setenv("RECALLKEEPER_CONSOLE", "1")
    monkeypatch.setenv("RECALLKEEPER_DATABASE_URL", "postgresql://user:pass@localhost/rk")
    monkeypatch.setenv("RECALLKEEPER_WEBHOOK_URL", "https://hooks.example.test/rk")
    monkeypatch.setenv("RECALLKEEPER_OIDC_ISSUER", "https://idp.example.test")
    monkeypatch.setenv("RECALLKEEPER_OIDC_AUDIENCE", "recallkeeper")
    monkeypatch.setenv("RECALLKEEPER_OIDC_JWKS_URL", "https://idp.example.test/jwks")
    monkeypatch.setenv("RECALLKEEPER_OIDC_JWKS_FILE", str(tmp_path / "jwks.json"))
    monkeypatch.setenv("RECALLKEEPER_OIDC_CLIENT_ID", "rk-web")
    monkeypatch.setenv("RECALLKEEPER_OIDC_CLIENT_SECRET_FILE", str(tmp_path / "secret"))
    monkeypatch.setenv("RECALLKEEPER_OIDC_CLAIM_MAP_FILE", str(tmp_path / "map.json"))
    s2 = load_settings()
    assert s2.console_enabled is True
    assert s2.database_url == "postgresql://user:pass@localhost/rk"
    assert s2.webhook_url == "https://hooks.example.test/rk"
    assert s2.oidc_issuer == "https://idp.example.test"
    assert s2.oidc_audience == "recallkeeper"
    assert s2.oidc_jwks_url == "https://idp.example.test/jwks"
    assert s2.oidc_jwks_file == tmp_path / "jwks.json"
    assert s2.oidc_client_id == "rk-web"
    assert s2.oidc_client_secret_file == tmp_path / "secret"
    assert s2.oidc_claim_map_file == tmp_path / "map.json"


def test_oidc_jwt_rs256_es256_and_negative_cases(tmp_path: Path) -> None:
    rsa_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ec_priv = ec.generate_private_key(ec.SECP256R1())
    other_rsa = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwks_path = tmp_path / "jwks.json"
    jwks_path.write_text(
        json.dumps({"keys": [_rsa_jwk(rsa_priv, "rsa-1"), _ec_jwk(ec_priv, "ec-1")]}),
        encoding="utf-8",
    )
    verifier = OidcVerifier(
        issuer="https://idp.example.test",
        audience="recallkeeper",
        jwks_file=jwks_path,
        claim_map=_CLAIM_MAP,
    )
    now = int(time.time())

    # Valid RS256 human JWT with groups claim.
    tok_rsa = jwt.encode(
        {
            "iss": "https://idp.example.test",
            "aud": "recallkeeper",
            "sub": "user-123",
            "email": "alice@example.test",
            "groups": ["eng-admins"],
            "iat": now,
            "nbf": now - 5,
            "exp": now + 300,
        },
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "rsa-1"},
    )
    res_rsa = verifier.verify_jwt(tok_rsa)
    assert res_rsa is not None
    access_rsa, pol_rsa = res_rsa
    assert access_rsa.client_id.startswith("oidc:")
    assert pol_rsa.principal == "alice@example.test"
    assert pol_rsa.role == "admin"
    assert pol_rsa.teams == frozenset({"eng"})
    assert pol_rsa.projects == frozenset({"api"})

    # Valid ES256 CI workload JWT mapped by repository.
    tok_ec = jwt.encode(
        {
            "iss": "https://idp.example.test",
            "aud": "recallkeeper",
            "sub": "repo:example-org/service:ref:refs/heads/main",
            "repository": "example-org/service",
            "iat": now,
            "exp": now + 300,
        },
        ec_priv,
        algorithm="ES256",
        headers={"kid": "ec-1"},
    )
    res_ec = verifier.verify_jwt(tok_ec)
    assert res_ec is not None
    _, pol_ec = res_ec
    assert pol_ec.role == "service"
    assert pol_ec.projects == frozenset({"service"})
    assert pol_ec.toolsets == frozenset({"core", "bubbles"})

    # Reject alg=none.
    none_tok = jwt.encode(
        {"iss": "https://idp.example.test", "aud": "recallkeeper", "sub": "u", "groups": ["eng-admins"], "exp": now + 300},
        "",
        algorithm="none",
    )
    assert verifier.verify_jwt(none_tok) is None

    # Reject HS256 (algorithm confusion).
    hs_tok = jwt.encode(
        {"iss": "https://idp.example.test", "aud": "recallkeeper", "sub": "u", "groups": ["eng-admins"], "exp": now + 300},
        "shared-" + "hmac-secret-value-000000000000",
        algorithm="HS256",
    )
    assert verifier.verify_jwt(hs_tok) is None

    # Reject wrong issuer, wrong audience, expired, future nbf, unknown kid, tampered sig, unmapped claims.
    bad_cases = [
        jwt.encode({"iss": "https://evil.test", "aud": "recallkeeper", "sub": "u", "groups": ["eng-admins"], "exp": now + 300}, rsa_priv, algorithm="RS256", headers={"kid": "rsa-1"}),
        jwt.encode({"iss": "https://idp.example.test", "aud": "other-app", "sub": "u", "groups": ["eng-admins"], "exp": now + 300}, rsa_priv, algorithm="RS256", headers={"kid": "rsa-1"}),
        jwt.encode({"iss": "https://idp.example.test", "aud": "recallkeeper", "sub": "u", "groups": ["eng-admins"], "exp": now - 120}, rsa_priv, algorithm="RS256", headers={"kid": "rsa-1"}),
        jwt.encode({"iss": "https://idp.example.test", "aud": "recallkeeper", "sub": "u", "groups": ["eng-admins"], "nbf": now + 120, "exp": now + 300}, rsa_priv, algorithm="RS256", headers={"kid": "rsa-1"}),
        jwt.encode({"iss": "https://idp.example.test", "aud": "recallkeeper", "sub": "u", "groups": ["eng-admins"], "exp": now + 300}, rsa_priv, algorithm="RS256", headers={"kid": "unknown"}),
        jwt.encode({"iss": "https://idp.example.test", "aud": "recallkeeper", "sub": "u", "groups": ["eng-admins"], "exp": now + 300}, other_rsa, algorithm="RS256", headers={"kid": "rsa-1"}),
        jwt.encode({"iss": "https://idp.example.test", "aud": "recallkeeper", "sub": "u", "groups": ["unmapped"], "exp": now + 300}, rsa_priv, algorithm="RS256", headers={"kid": "rsa-1"}),
    ]
    for bad in bad_cases:
        assert verifier.verify_jwt(bad) is None


def test_file_token_verifier_oidc_ephemeral_no_disk_writes(tmp_path: Path) -> None:
    rsa_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwks_path = tmp_path / "jwks.json"
    jwks_path.write_text(json.dumps({"keys": [_rsa_jwk(rsa_priv, "k1")]}), encoding="utf-8")
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    tdir = tmp_path / "tokens"
    tdir.mkdir(mode=0o700)

    oidc = OidcVerifier(
        issuer="https://idp.example.test",
        audience="recallkeeper",
        jwks_file=jwks_path,
        claim_map=_CLAIM_MAP,
    )
    ftv = FileTokenVerifier(tok_file, tdir, oidc_verifier=oidc)
    now = int(time.time())
    token = jwt.encode(
        {"iss": "https://idp.example.test", "aud": "recallkeeper", "sub": "alice", "email": "alice@example.test", "groups": ["eng-admins"], "exp": now + 300},
        rsa_priv,
        algorithm="RS256",
        headers={"kid": "k1"},
    )
    access = asyncio.run(ftv.verify_token(token))
    assert access is not None
    assert access.client_id.startswith("oidc:")
    assert get_policy(access.client_id).principal == "alice@example.test"
    # Zero token files written to tokens_dir.
    assert list(tdir.iterdir()) == []
    # Ephemeral oidc id is not treated as a static OAuth client policy.
    assert ftv.client_has_policy(access.client_id) is False


def test_oidc_pkce_helpers_and_oauth_login_callback_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rsa_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwks_path = tmp_path / "jwks.json"
    jwks_path.write_text(json.dumps({"keys": [_rsa_jwk(rsa_priv, "k1")]}), encoding="utf-8")
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    oidc = OidcVerifier(
        issuer="https://idp.example.test",
        audience="recallkeeper",
        jwks_file=jwks_path,
        claim_map=_CLAIM_MAP,
    )
    verifier_str, challenge = generate_pkce_pair()
    url = build_oidc_login_url(
        authorization_endpoint="https://idp.example.test/authorize",
        client_id="rk-web",
        redirect_uri="http://127.0.0.1:47990/oauth/oidc/callback",
        state="st-1",
        nonce="nn-1",
        code_challenge=challenge,
    )
    qs = parse_qs(urlsplit(url).query)
    assert qs["code_challenge_method"] == ["S256"]
    assert qs["state"] == ["st-1"]
    assert qs["nonce"] == ["nn-1"]
    assert validate_oidc_callback(returned_state="st-1", expected_state="st-1", code="abc") == "abc"
    with pytest.raises(ValueError, match="state mismatch"):
        validate_oidc_callback(returned_state="st-bad", expected_state="st-1", code="abc")

    # Reject non-https remote JWKS / endpoint URLs.
    with pytest.raises(ValueError, match="https"):
        OidcVerifier(issuer="https://idp.example.test", audience="rk", jwks_url="http://idp.example.test/jwks")

    # Direct exchange_oidc_code helper checks nonce.
    now = int(time.time())

    def fake_post(endpoint: str, form: dict[str, str]) -> dict[str, Any]:
        return {
            "id_token": jwt.encode(
                {
                    "iss": "https://idp.example.test",
                    "aud": "recallkeeper",
                    "sub": "alice",
                    "email": "alice@example.test",
                    "groups": ["eng-admins"],
                    "nonce": "nn-1",
                    "exp": now + 300,
                },
                rsa_priv,
                algorithm="RS256",
                headers={"kid": "k1"},
            )
        }

    ex_acc, ex_pol = exchange_oidc_code(
        token_endpoint="https://idp.example.test/token",
        client_id="rk-web",
        code="abc",
        redirect_uri="http://127.0.0.1:47990/oauth/oidc/callback",
        code_verifier=verifier_str,
        verifier=oidc,
        expected_nonce="nn-1",
        http_post=fake_post,
    )
    assert ex_acc.client_id.startswith("oidc:")
    assert ex_pol.principal == "alice@example.test"
    with pytest.raises(ValueError, match="nonce mismatch"):
        exchange_oidc_code(
            token_endpoint="https://idp.example.test/token",
            client_id="rk-web",
            code="abc",
            redirect_uri="http://127.0.0.1:47990/oauth/oidc/callback",
            code_verifier=verifier_str,
            verifier=oidc,
            expected_nonce="wrong-nonce",
            http_post=fake_post,
        )

    # Full HTTP /oauth/oidc/login -> /oauth/oidc/callback route round-trip.
    ftv = FileTokenVerifier(tok_file, tmp_path / "tokens", oidc_verifier=oidc)
    svc = OAuthService(
        static=ftv,
        store=OAuthStore(tmp_path),
        issuer="http://127.0.0.1:47990",
        resource="http://127.0.0.1:47990",
        patterns=("http://127.0.0.1:*",),
        prefixes=[""],
        passphrase=None,
        failure_limit=8,
        oidc_verifier=oidc,
        oidc_client_id="rk-web",
    )
    app = Starlette(
        routes=[
            Route("/oauth/oidc/login", svc.oidc_login, methods=["GET"]),
            Route("/oauth/oidc/callback", svc.oidc_callback, methods=["GET"]),
        ]
    )
    with TestClient(app, base_url="http://127.0.0.1:47990") as client:
        r_login = client.get("/oauth/oidc/login", follow_redirects=False)
        assert r_login.status_code == 302
        login_qs = parse_qs(urlsplit(r_login.headers["location"]).query)
        st = login_qs["state"][0]
        nn = login_qs["nonce"][0]

        def route_post(_endpoint: str, form: dict[str, str]) -> dict[str, Any]:
            assert form["code"] == "good-code"
            assert form["code_verifier"]
            return {
                "id_token": jwt.encode(
                    {
                        "iss": "https://idp.example.test",
                        "aud": "recallkeeper",
                        "sub": "alice",
                        "email": "alice@example.test",
                        "groups": ["eng-admins"],
                        "nonce": nn,
                        "exp": now + 300,
                    },
                    rsa_priv,
                    algorithm="RS256",
                    headers={"kid": "k1"},
                )
            }

        monkeypatch.setattr(
            "recallkeeper_mcp.oauth_flow.exchange_oidc_code",
            lambda **kw: exchange_oidc_code(**kw, http_post=route_post),
        )
        # Wrong state rejected without consuming the victim's pending transaction.
        r_bad = client.get("/oauth/oidc/callback?state=wrong&code=good-code", cookies={"rk_oidc_state": "wrong"})
        assert r_bad.status_code == 400
        # Valid state + cookie succeeds once.
        r_cb = client.get(f"/oauth/oidc/callback?state={st}&code=good-code", cookies=r_login.cookies)
        assert r_cb.status_code == 200
        assert r_cb.json()["principal"] == "alice@example.test"
        # Replayed state rejected.
        assert client.get(f"/oauth/oidc/callback?state={st}&code=good-code", cookies=r_login.cookies).status_code == 400
