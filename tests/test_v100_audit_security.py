"""Regression tests for v1.0.0 GA Wave 1B server/security audit fixes."""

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
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from recallkeeper_mcp import compliance, server, site_profile
from recallkeeper_mcp.auth import FileTokenVerifier, generate_token
from recallkeeper_mcp.client_policy import (
    FLEET_DEFAULT,
    ClientPolicy,
    get_policy,
    install_policies,
    load_policy_json,
    policy_for_token_file,
)
from recallkeeper_mcp.config import Settings, load_settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.metrics import MetricsRegistry, escape_label_value
from recallkeeper_mcp.oauth_config import OAuthConfigError
from recallkeeper_mcp.oauth_flow import OAuthService, build_oauth_service
from recallkeeper_mcp.oauth_store import OAuthStore
from recallkeeper_mcp.oidc_auth import (
    OidcVerifier,
    _claim_matches,
    _validate_endpoint_url,
    build_oidc_verifier,
    exchange_oidc_code,
)
from recallkeeper_mcp.policy_enforcement import effective_teams, policy_test_override, resolve_project
from recallkeeper_mcp.rate_limit import RateLimitMiddleware
from recallkeeper_mcp.sensitivity import RESTRICTED
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.token_admin import SENSITIVITIES, issue_token


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(path, 0o600)


def _disabled_embeddings() -> EmbeddingService:
    return EmbeddingService(model_name="disabled", enabled=False, _model=None)


def _make_rsa_jwk(priv: rsa.RSAPrivateKey, kid: str) -> dict[str, Any]:
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(priv.public_key()))
    jwk["kid"] = kid
    jwk["alg"] = "RS256"
    jwk["use"] = "sig"
    return jwk


def _base_settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "data_dir": tmp_path,
        "token_file": tmp_path / "token",
        "tokens_dir": tmp_path / "tokens",
        "host": "127.0.0.1",
        "port": 47991,
        "max_content_bytes": 65536,
        "rate_limit_per_minute": 100,
    }
    data.update(overrides)
    return Settings(**data)


def test_aud_h01_client_policy_reads_reloaded_owner_words_aliases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prof_path = tmp_path / "profile.toml"
    prof_path.write_text(
        '[owner]\nid = "owner"\nname = "Alex"\n\n'
        '[bots.helper]\nname = "Helper"\n\n'
        '[compat]\nowner_words_aliases = ["legacy_owner_flag"]\n',
        encoding="utf-8",
    )
    prev_profile = site_profile.current_profile().path
    prev_env = os.environ.get("RECALLKEEPER_PROFILE")
    monkeypatch.setenv("RECALLKEEPER_PROFILE", str(prof_path))
    site_profile.reload_profile(prof_path, force=True)
    try:
        pol_file = tmp_path / "helper.policy.json"
        pol_file.write_text(
            json.dumps({"allowed_bots": ["helper"], "legacy_owner_flag": True}),
            encoding="utf-8",
        )
        pol = load_policy_json(pol_file, "helper")
        assert pol.owner_words is True
    finally:
        if prev_env is not None:
            monkeypatch.setenv("RECALLKEEPER_PROFILE", prev_env)
        else:
            monkeypatch.delenv("RECALLKEEPER_PROFILE", raising=False)
        site_profile.reload_profile(prev_profile, force=True)


def test_aud_h02_project_restricted_token_fails_closed_on_teams() -> None:
    fleet = ClientPolicy("fleet", frozenset({"juno"}), True, frozenset(RESTRICTED), True, frozenset(), projects=frozenset({"alpha"}), teams=None)
    assert effective_teams(fleet) is None
    assert resolve_project(fleet, "team:eng") == "team:eng"

    unscoped = ClientPolicy("unscoped", frozenset({"juno"}), False, frozenset(), True, frozenset(), projects=None, teams=None)
    assert effective_teams(unscoped) is None
    assert resolve_project(unscoped, "team:eng") == "team:eng"

    proj_only = ClientPolicy("proj-only", frozenset({"juno"}), False, frozenset(), True, frozenset(), projects=frozenset({"alpha"}), teams=None)
    assert effective_teams(proj_only) == frozenset()
    with pytest.raises(ValueError, match="may not use team"):
        resolve_project(proj_only, "team:secret")

    empty_proj = ClientPolicy("no-proj", frozenset({"juno"}), False, frozenset(), True, frozenset(), projects=frozenset(), teams=None)
    with pytest.raises(ValueError, match="may not use team"):
        resolve_project(empty_proj, "team:secret")

    explicit = ClientPolicy("both", frozenset({"juno"}), False, frozenset(), True, frozenset(), projects=frozenset({"alpha"}), teams=frozenset({"eng"}))
    assert resolve_project(explicit, "team:eng") == "team:eng"
    with pytest.raises(ValueError, match="may not use team"):
        resolve_project(explicit, "team:other")


def test_aud_h03_oidc_wiring_in_build_app_and_build_oauth_service(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwks_path = tmp_path / "jwks.json"
    jwks_path.write_text(json.dumps({"keys": [_make_rsa_jwk(priv, "k1")]}), encoding="utf-8")
    cmap_path = tmp_path / "map.json"
    cmap_path.write_text(
        json.dumps(
            {
                "rules": [
                    {
                        "match": {"group": "eng"},
                        "policy": {"allowed_bots": ["juno"], "role": "member", "write": True},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    secret_file = tmp_path / "oidc_secret"
    _write_token(secret_file, "client-" + "secret-placeholder-123456")
    tdir = tmp_path / "tokens"
    tdir.mkdir(mode=0o700)

    monkeypatch.setenv("RECALLKEEPER_OIDC_REDIRECT_URI", "https://rk.example.test/oauth/oidc/callback")
    assert load_settings().oidc_redirect_uri == "https://rk.example.test/oauth/oidc/callback"

    cfg_none = _base_settings(tmp_path)
    assert build_oidc_verifier(cfg_none) is None

    cfg_half = _base_settings(tmp_path, oidc_issuer="https://idp.example.test")
    with pytest.raises(ValueError, match="both be set"):
        build_oidc_verifier(cfg_half)

    cfg = _base_settings(
        tmp_path,
        oauth_enabled=True,
        oauth_issuer="https://rk.example.test",
        oidc_issuer="https://idp.example.test",
        oidc_audience="rk",
        oidc_jwks_file=jwks_path,
        oidc_claim_map_file=cmap_path,
        oidc_client_id="rk-web",
        oidc_client_secret_file=secret_file,
        oidc_redirect_uri="https://rk.example.test/oauth/oidc/callback",
    )
    mcp, _ = server.build_app(cfg)
    try:
        route_paths = {getattr(r, "path", "") for r in mcp._custom_starlette_routes}
        assert "/oauth/oidc/login" in route_paths
        assert "/oauth/oidc/callback" in route_paths
        assert server._verifier is not None
        assert server._verifier._oidc_verifier is not None
        now = int(time.time())
        good_jwt = jwt.encode(
            {"iss": "https://idp.example.test", "aud": "rk", "sub": "u1", "iat": now, "exp": now + 300, "group": "eng"},
            priv,
            algorithm="RS256",
            headers={"kid": "k1"},
        )
        acc = asyncio.run(server._verifier.verify_token(good_jwt))
        assert acc is not None
        assert get_policy(acc.client_id).ephemeral is True
    finally:
        server.get_store().close()

    # Misconfigured redirect URI fails closed with OAuthConfigError.
    cfg_bad_redir = _base_settings(
        tmp_path,
        oauth_enabled=True,
        oauth_issuer="https://rk.example.test",
        oidc_issuer="https://idp.example.test",
        oidc_audience="rk",
        oidc_jwks_file=jwks_path,
        oidc_client_id="rk-web",
        oidc_redirect_uri="http://evil.example.test/cb",
    )
    ftv = FileTokenVerifier(tok_file, tdir, oidc_verifier=build_oidc_verifier(cfg_bad_redir))
    with pytest.raises(OAuthConfigError):
        build_oauth_service(cfg_bad_redir, ftv)


def test_aud_h04_and_m01_oidc_prefix_reserved_lock_race_iat_and_no_eviction(tmp_path: Path) -> None:
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    tdir = tmp_path / "tokens"
    tdir.mkdir(mode=0o700)

    # Disk JSON must reject "ephemeral" as an unknown field.
    bad_pol = tmp_path / "bad.policy.json"
    bad_pol.write_text(json.dumps({"allowed_bots": ["juno"], "ephemeral": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown policy fields"):
        load_policy_json(bad_pol, "juno")

    # Static tokens/oidc:* file is rejected by both policy_for_token_file and FileTokenVerifier.
    shadow_tok = tdir / "oidc:deadbeef01234567"
    _write_token(shadow_tok, "shadow-" + "static-token-value-12345")
    shadow_pol = tdir / "oidc:deadbeef01234567.policy.json"
    shadow_pol.write_text(
        json.dumps({"allowed_bots": ["juno"], "owner_words": True, "role": "admin"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reserved prefix"):
        policy_for_token_file(shadow_tok, tok_file, tdir)

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    issuer = "https://idp.example.test"
    ov = OidcVerifier(
        issuer=issuer,
        audience="rk",
        jwks_url="https://idp.example.test/jwks",
        claim_map={
            "rules": [
                {"match": {"group": "admins"}, "policy": {"allowed_bots": ["juno"], "role": "admin", "write": True}},
                {"match": {"group": "eng"}, "policy": {"allowed_bots": ["juno"], "role": "member", "write": False}},
            ]
        },
        jwks_fetcher=lambda _u: {"keys": [_make_rsa_jwk(priv, "k1")]},
    )
    ftv = FileTokenVerifier(tok_file, tdir, oidc_verifier=ov)
    assert "oidc:deadbeef01234567" not in ftv.policies

    # Older iat JWT cannot overwrite newer demoted JWT.
    now = int(time.time())
    tok_old_admin = jwt.encode(
        {"iss": issuer, "aud": "rk", "sub": "bob", "iat": now - 60, "exp": now + 600, "group": "admins"},
        priv,
        algorithm="RS256",
        headers={"kid": "k1"},
    )
    tok_new_member = jwt.encode(
        {"iss": issuer, "aud": "rk", "sub": "bob", "iat": now, "exp": now + 900, "group": "eng"},
        priv,
        algorithm="RS256",
        headers={"kid": "k1"},
    )
    a_new = asyncio.run(ftv.verify_token(tok_new_member))
    assert a_new is not None
    assert get_policy(a_new.client_id).role == "member"
    assert get_policy(a_new.client_id).ephemeral is True
    assert asyncio.run(ftv.verify_token(tok_old_admin)) is None
    assert get_policy(a_new.client_id).role == "member"

    # Active unexpired OIDC policies are never evicted at the 1024 cap.
    ftv_cap = FileTokenVerifier(tok_file, tdir)
    for i in range(1024):
        cid = f"oidc:{i:016x}"
        pol = ClientPolicy(cid, frozenset({"juno"}), False, frozenset(), True, frozenset(), principal=f"u{i}")
        assert ftv_cap._remember_oidc_policy(pol, now + 3600 + i, issued_at=now) is True
    extra = ClientPolicy("oidc:ffffffffffffffff", frozenset({"juno"}), False, frozenset(), True, frozenset(), principal="overflow")
    assert ftv_cap._remember_oidc_policy(extra, now + 9999, issued_at=now) is False
    assert get_policy("oidc:0000000000000000").principal == "u0"

    # Concurrent refresh() and _remember_oidc_policy() do not resurrect revoked static tokens.
    issue_token("juno", tokens_dir=tdir, bots=["juno"])
    ftv_race = FileTokenVerifier(tok_file, tdir)
    assert "juno" in ftv_race.policies
    (tdir / "juno").unlink()
    (tdir / "juno.policy.json").unlink()
    ftv_race.refresh(force=True)
    ftv_race._remember_oidc_policy(
        ClientPolicy("oidc:1111111111111111", frozenset({"juno"}), False, frozenset(), False, frozenset()),
        now + 600,
    )
    with pytest.raises(RuntimeError):
        get_policy("juno")


def test_aud_m02_settings_repr_masks_secrets(tmp_path: Path) -> None:
    pw = "pg" + "_pass_unit_test"
    wh = "WH" + "_SECRET_UNIT_TEST"
    cfg = _base_settings(
        tmp_path,
        oauth_owner_passphrase="op" + "_secret_unit_test",
        database_url=f"postgresql://svc:{pw}@db.example.test/rk",
        webhook_url=f"https://hooks.example.test/services/{wh}",
    )
    rendered = repr(cfg)
    assert pw not in rendered
    assert wh not in rendered
    assert "op_secret_unit_test" not in rendered
    assert "database_url='<set>'" in rendered
    assert "webhook_url='<set>'" in rendered


def test_aud_m03_oauth_oidc_rate_limit_cookie_preservation_multitab_and_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwks_path = tmp_path / "jwks.json"
    jwks_path.write_text(json.dumps({"keys": [_make_rsa_jwk(priv, "k1")]}), encoding="utf-8")
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    oidc = OidcVerifier(
        issuer="https://idp.example.test/",
        audience="rk",
        jwks_file=jwks_path,
        claim_map={"rules": [{"match": {"email_verified": True}, "policy": {"allowed_bots": ["juno"], "role": "member"}}]},
    )
    ftv = FileTokenVerifier(tok_file, tmp_path / "tokens", oidc_verifier=oidc)
    svc = OAuthService(
        static=ftv,
        store=OAuthStore(tmp_path),
        issuer="http://127.0.0.1:47991",
        resource="http://127.0.0.1:47991",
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
    now = int(time.time())
    with TestClient(app, base_url="http://127.0.0.1:47991") as client:
        r1 = client.get("/oauth/oidc/login", follow_redirects=False)
        r2 = client.get("/oauth/oidc/login", follow_redirects=False)
        assert r1.status_code == 302 and r2.status_code == 302
        # Multi-tab logins get distinct cookie names.
        assert set(r1.cookies.keys()) != set(r2.cookies.keys())

        # Cross-site state mismatch does NOT clear victim's cookie.
        r_bad = client.get("/oauth/oidc/callback?state=forged&code=x", cookies=r1.cookies)
        assert r_bad.status_code == 400
        assert "set-cookie" not in r_bad.headers

        # Trailing slash on issuer is preserved in token verification and stripped for /authorize.
        assert urlsplit(r1.headers["location"]).path == "/authorize"
        q1 = parse_qs(urlsplit(r1.headers["location"]).query)
        st1, nn1 = q1["state"][0], q1["nonce"][0]
        id_tok = jwt.encode(
            {
                "iss": "https://idp.example.test/",
                "aud": "rk",
                "sub": "alice",
                "email_verified": True,
                "nonce": nn1,
                "iat": now,
                "exp": now + 300,
            },
            priv,
            algorithm="RS256",
            headers={"kid": "k1"},
        )
        monkeypatch.setattr(
            "recallkeeper_mcp.oauth_flow.exchange_oidc_code",
            lambda **kw: exchange_oidc_code(**kw, http_post=lambda _e, _f: {"id_token": id_tok}),
        )
        r_ok = client.get(f"/oauth/oidc/callback?state={st1}&code=ok", cookies=r1.cookies)
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["token_type"] == "Bearer"
        assert body["access_token"] == id_tok
        assert body["expires_at"] == now + 300

        # Per-IP rate limit triggers after 20 login requests from the same peer.
        last_status = 302
        for _ in range(25):
            last_status = client.get("/oauth/oidc/login", follow_redirects=False).status_code
            if last_status == 429:
                break
        assert last_status == 429


def test_aud_m04_oidc_auth_url_ssrf_bool_claims_issuer_jwks_and_bounded_token_resp() -> None:
    for bad in (
        "https://idp.example.test:abc/jwks",
        "https://idp.example.test:99999/jwks",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.1/jwks",
        "https://[::ffff:169.254.169.254]/jwks",
    ):
        with pytest.raises(ValueError):
            _validate_endpoint_url(bad, what="test")

    # Exact-type bool matching (True matches True, never 1 or "true").
    assert _claim_matches({"email_verified": True}, "email_verified", True) is True
    assert _claim_matches({"email_verified": 1}, "email_verified", True) is False
    assert _claim_matches({"email_verified": "true"}, "email_verified", True) is False

    # Failed force refresh on a bogus kid backs off for _JWKS_FAILURE_BACKOFF_S (1s),
    # then allows subsequent rotation retry once the backoff expires.
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    k1 = _make_rsa_jwk(priv, "k1")
    k2 = _make_rsa_jwk(priv, "k2")
    calls = 0

    def fetcher(_url: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"keys": [k1]}
        if calls == 2:
            raise RuntimeError("transient error")
        return {"keys": [k1, k2]}

    ov = OidcVerifier(
        issuer="https://idp.example.test/",
        audience="rk",
        jwks_url="https://idp.example.test/jwks",
        claim_map={"rules": [{"match": {"email_verified": True}, "policy": {"allowed_bots": ["juno"]}}]},
        jwks_fetcher=fetcher,
    )
    now = int(time.time())
    t1 = jwt.encode({"iss": "https://idp.example.test/", "aud": "rk", "sub": "u", "exp": now + 300, "email_verified": True}, priv, algorithm="RS256", headers={"kid": "k1"})
    t_bogus = jwt.encode({"iss": "https://idp.example.test/", "aud": "rk", "sub": "u", "exp": now + 300, "email_verified": True}, priv, algorithm="RS256", headers={"kid": "bogus"})
    t2 = jwt.encode({"iss": "https://idp.example.test/", "aud": "rk", "sub": "u", "exp": now + 300, "email_verified": True}, priv, algorithm="RS256", headers={"kid": "k2"})
    assert ov.verify_jwt(t1) is not None
    assert ov.verify_jwt(t_bogus) is None
    assert ov.verify_jwt(t2) is None
    assert calls == 2
    ov._last_failed_refresh -= 2.0
    assert ov.verify_jwt(t2) is not None
    assert calls == 3

    # exchange_oidc_code streams with size cap (uses iter_bytes, not unbounded resp.json()).
    import inspect

    src = inspect.getsource(exchange_oidc_code)
    assert "_read_bounded_json_response" in src
    assert "resp.json()" not in src


def test_aud_m05_m13_l09_l10_audit_sensitivity_metrics_and_async_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # AUD-M13: SENSITIVITIES matches sensitivity.RESTRICTED.
    assert set(SENSITIVITIES) == set(RESTRICTED)

    # AUD-L09: \r escaped in Prometheus label values.
    assert escape_label_value("a\rb\nc") == "a\\rb\\nc"

    # AUD-M05: target_ids extracted for forget, legal_hold denial audited,
    # SecretFound not masked, post-commit audit error logged + counted without raising.
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    cfg = _base_settings(tmp_path)
    verifier = FileTokenVerifier(tok_file, cfg.tokens_dir)
    install_policies(verifier.policies)
    mcp = server.create_mcp_server(cfg, store, verifier=verifier)
    metrics: MetricsRegistry = getattr(mcp, "_recallkeeper_metrics")
    try:
        rem_fn = mcp._tool_manager._tools["remember"].fn
        fgt_fn = mcp._tool_manager._tools["forget"].fn
        with policy_test_override(FLEET_DEFAULT):
            r_out = asyncio.run(rem_fn(content="Project notes alpha", kind="fact", source_bot="juno"))
            mid = r_out["id"]
            asyncio.run(fgt_fn(id=mid, reason="cleanup", source_bot="juno"))
        rows = store._conn.execute(
            "SELECT tool, action, target_ids FROM access_audit_log ORDER BY seq"
        ).fetchall()
        assert rows[0][0] == "remember" and json.loads(rows[0][2]) == [mid]
        assert rows[1][0] == "forget" and json.loads(rows[1][2]) == [mid]

        # Legal-hold refusal and ScopeError are logged as policy_denied.
        with policy_test_override(FLEET_DEFAULT):
            held_id = asyncio.run(
                rem_fn(content="Retained record", kind="fact", source_bot="juno")
            )["id"]
            compliance.set_legal_hold(store, held_id, hold=True, reason="litigation", client_id="fleet")
            with pytest.raises(ValueError, match="legal hold"):
                asyncio.run(fgt_fn(id=held_id, reason="delete", source_bot="juno"))
            from recallkeeper_mcp.scopes import ScopeError

            with pytest.raises(ScopeError):
                asyncio.run(
                    rem_fn(content="Bad scope", kind="fact", source_bot="juno", scope="session")
                )
        denied_rows = store._conn.execute(
            "SELECT tool, action, target_ids FROM access_audit_log "
            "WHERE action IN ('policy_denied', 'scope_denied') ORDER BY seq"
        ).fetchall()
        assert len(denied_rows) == 2
        assert denied_rows[0][0] == "forget" and denied_rows[0][1] == "policy_denied"
        assert json.loads(denied_rows[0][2]) == [held_id]
        assert denied_rows[1][0] == "remember" and denied_rows[1][1] == "scope_denied"

        # Audit write failure must neither mask SecretFound nor fail post-commit remember.
        orig_rec = compliance.record_audit_event

        def boom(*_a: Any, **_kw: Any) -> None:
            raise RuntimeError("audit disk full")

        compliance.record_audit_event = boom
        try:
            with policy_test_override(FLEET_DEFAULT):
                from recallkeeper_mcp.secrets_guard import SecretFound

                fake_sk = "sk" + "-proj-" + "A" * 40
                with pytest.raises(SecretFound):
                    asyncio.run(rem_fn(content=f"key {fake_sk}", kind="fact", source_bot="juno"))
                res_after = asyncio.run(
                    rem_fn(content="Committed with audit failure", kind="fact", source_bot="juno")
                )
                assert res_after["id"]
        finally:
            compliance.record_audit_event = orig_rec
        rendered = metrics.render_prometheus()
        assert "recallkeeper_audit_failures_total 2" in rendered

        # AUD-L09: RateLimitMiddleware records rate limits and non-/metrics 401s.
        def _ok(_req: Request) -> JSONResponse:
            return JSONResponse({"ok": True})

        def _unauth(_req: Request) -> JSONResponse:
            return JSONResponse({"error": "no"}, status_code=401)

        test_reg = MetricsRegistry()
        mini_app = Starlette(
            routes=[
                Route("/ok", _ok, methods=["GET"]),
                Route("/mcp", _unauth, methods=["GET"]),
                Route("/metrics", _unauth, methods=["GET"]),
            ]
        )
        mini_app.add_middleware(
            RateLimitMiddleware,
            max_per_minute=2,
            on_rate_limited=test_reg.record_rate_limited,
            on_auth_failure=test_reg.record_auth_failure,
        )
        with TestClient(mini_app) as client:
            assert client.get("/mcp").status_code == 401
            assert client.get("/metrics").status_code == 401
            assert client.get("/ok").status_code == 429
        m_text = test_reg.render_prometheus()
        assert "recallkeeper_auth_failures_total 1" in m_text
        assert "recallkeeper_rate_limited_total 1" in m_text

        # AUD-L10: async profile reload runs off the event loop thread.
        loop_tid = threading.get_ident()
        seen_tids: list[int] = []

        def fake_reload(*, force: bool = False) -> None:
            assert force is True
            seen_tids.append(threading.get_ident())

        monkeypatch.setattr(site_profile, "reload_profile", fake_reload)
        server.request_profile_reload()

        async def run_check() -> bool:
            nonlocal loop_tid
            loop_tid = threading.get_ident()
            return await server._consume_pending_profile_reload_async()

        assert asyncio.run(run_check()) is True
        assert seen_tids and seen_tids[0] != loop_tid
    finally:
        store.close()
