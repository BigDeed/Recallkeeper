"""Tests for v0.5.0 Wave 1 observability (/livez, /readyz, /metrics) and SIGHUP profile reload."""

from __future__ import annotations

import os
import signal
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from starlette.testclient import TestClient

from recallkeeper_mcp import __version__, site_profile
from recallkeeper_mcp.auth import FileTokenVerifier, generate_token
from recallkeeper_mcp.client_policy import FLEET_DEFAULT
from recallkeeper_mcp.config import Settings, load_settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.metrics import MetricsRegistry, escape_label_value
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import (
    build_http_app,
    consume_pending_profile_reload,
    create_mcp_server,
    install_sighup_reload,
    request_profile_reload,
)
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.token_admin import issue_token


def _disabled_embeddings() -> EmbeddingService:
    return EmbeddingService(model_name="disabled", enabled=False, _model=None)


def _write_token(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")
    os.chmod(path, 0o600)


def _settings(tmp_path: Path, *, toolsets: str = "all", metrics_public: bool = False) -> Settings:
    return Settings(
        data_dir=tmp_path,
        token_file=tmp_path / "token",
        tokens_dir=tmp_path / "tokens",
        host="127.0.0.1",
        port=47980,
        max_content_bytes=65536,
        rate_limit_per_minute=100,
        toolsets=toolsets,
        metrics_public=metrics_public,
    )


def test_metrics_public_setting_default_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECALLKEEPER_METRICS_PUBLIC", raising=False)
    monkeypatch.delenv("NEURALINK_METRICS_PUBLIC", raising=False)
    assert load_settings().metrics_public is False

    monkeypatch.setenv("RECALLKEEPER_METRICS_PUBLIC", "1")
    assert load_settings().metrics_public is True


def test_prometheus_escaping_and_rendering() -> None:
    assert escape_label_value('a\\b"c\nd') == 'a\\\\b\\"c\\nd'
    reg = MetricsRegistry()
    reg.record_tool_call('bad"tool\\name\n', "ok", 0.125)
    reg.record_tool_call("recall", "error", -5.0)
    reg.record_auth_failure()
    reg.record_rate_limited()
    text = reg.render_prometheus(memories_total=7, embeddings_enabled=True, embeddings_missing=2)
    assert 'recallkeeper_tool_calls_total{tool="bad\\"tool\\\\name\\n",status="ok"} 1' in text
    assert 'recallkeeper_tool_calls_total{tool="recall",status="error"} 1' in text
    assert 'recallkeeper_tool_duration_seconds_sum{tool="bad\\"tool\\\\name\\n"} 0.125' in text
    assert 'recallkeeper_tool_duration_seconds_count{tool="recall"} 1' in text
    assert 'recallkeeper_tool_duration_seconds_sum{tool="recall"} 0' in text
    assert "recallkeeper_auth_failures_total 1" in text
    assert "recallkeeper_rate_limited_total 1" in text
    assert "recallkeeper_embeddings_enabled 1" in text
    assert "recallkeeper_memories_total 7" in text
    assert "recallkeeper_embeddings_missing 2" in text
    assert text.endswith("\n")


def test_livez_and_readyz_endpoints(tmp_path: Path) -> None:
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    cfg = _settings(tmp_path)
    verifier = FileTokenVerifier(tok_file, cfg.tokens_dir)
    mcp = create_mcp_server(cfg, store, verifier=verifier)
    app = build_http_app(mcp, cfg, store)
    try:
        with TestClient(app, base_url="http://127.0.0.1:47980") as client:
            r_live = client.get("/livez")
            assert r_live.status_code == 200
            assert r_live.json() == {"ok": True, "version": __version__}

            r_ready = client.get("/readyz")
            assert r_ready.status_code == 200
            assert r_ready.json() == {"ok": True, "ready": True, "version": __version__}

            with patch("recallkeeper_mcp.server.dbguard.database_missing", return_value=True):
                r_missing = client.get("/readyz")
                assert r_missing.status_code == 503
                assert r_missing.json() == {"ok": False, "ready": False, "version": __version__}
                assert str(tmp_path) not in r_missing.text

            with patch.object(FileTokenVerifier, "healthy", new=False):
                r_unhealthy = client.get("/readyz")
                assert r_unhealthy.status_code == 503
                assert r_unhealthy.json() == {"ok": False, "ready": False, "version": __version__}

            with patch.object(store, "_read_scope", side_effect=RuntimeError("/secret/path")):
                r_err = client.get("/readyz")
                assert r_err.status_code == 503
                assert r_err.json() == {"ok": False, "ready": False, "version": __version__}
                assert "/secret/path" not in r_err.text
    finally:
        store.close()


def test_metrics_auth_and_public_and_tool_recording(tmp_path: Path) -> None:
    tok_file = tmp_path / "token"
    fleet_tok = generate_token()
    _write_token(tok_file, fleet_tok)
    tokens_dir = tmp_path / "tokens"
    issue_token("juno-core", tokens_dir=tokens_dir, bots=["juno"], toolsets=["core"])
    core_tok = (tokens_dir / "juno-core").read_text(encoding="utf-8").strip()
    issue_token("juno-admin", tokens_dir=tokens_dir, bots=["juno"], toolsets=["admin"])
    admin_tok = (tokens_dir / "juno-admin").read_text(encoding="utf-8").strip()

    store = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    try:
        store.remember("Private sample body marker", "fact", "juno", client_id="fleet")
        cfg = _settings(tmp_path, toolsets="all", metrics_public=False)
        mcp = create_mcp_server(cfg, store)
        app = build_http_app(mcp, cfg, store)
        with TestClient(app, base_url="http://127.0.0.1:47980") as client:
            assert client.get("/metrics").status_code == 401
            assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
            assert client.get("/metrics", headers={"Authorization": f"Bearer {core_tok}"}).status_code == 403

            r_adm = client.get("/metrics", headers={"Authorization": f"Bearer {admin_tok}"})
            assert r_adm.status_code == 200
            assert r_adm.headers["content-type"].startswith("text/plain; version=0.0.4")
            body = r_adm.text
            assert "recallkeeper_memories_total 1" in body
            assert "recallkeeper_embeddings_enabled 0" in body
            assert "recallkeeper_embeddings_missing 1" in body
            assert "recallkeeper_auth_failures_total 2" in body
            assert "Private sample body marker" not in body
            assert str(tmp_path) not in body

            # Exercise one ok tool call and one error tool call through FastMCP wrapper.
            with policy_test_override(FLEET_DEFAULT):
                import asyncio

                asyncio.run(mcp.call_tool("bots", {}))
                with pytest.raises(Exception):
                    asyncio.run(mcp.call_tool("recall", {"query": "x", "as_bot": "no-such-bot"}))

            r_after = client.get("/metrics", headers={"Authorization": f"Bearer {fleet_tok}"})
            assert r_after.status_code == 200
            assert 'recallkeeper_tool_calls_total{tool="bots",status="ok"} 1' in r_after.text
            assert 'recallkeeper_tool_calls_total{tool="recall",status="error"} 1' in r_after.text
            assert 'recallkeeper_tool_duration_seconds_count{tool="bots"} 1' in r_after.text
            assert 'recallkeeper_tool_duration_seconds_count{tool="recall"} 1' in r_after.text
    finally:
        store.close()

    # metrics_public=True allows unauthenticated scrape.
    store2 = MemoryStore(tmp_path / "recallkeeper.db", _disabled_embeddings(), allow_create=True)
    try:
        cfg_pub = _settings(tmp_path, toolsets="core", metrics_public=True)
        app_pub = build_http_app(create_mcp_server(cfg_pub, store2), cfg_pub, store2)
        with TestClient(app_pub, base_url="http://127.0.0.1:47980") as client:
            r_pub = client.get("/metrics")
            assert r_pub.status_code == 200
            assert "recallkeeper_memories_total 1" in r_pub.text
    finally:
        store2.close()


def test_sighup_reloads_tokens_and_profile(tmp_path: Path) -> None:
    if not hasattr(signal, "SIGHUP"):
        pytest.skip("SIGHUP unavailable on this platform")
    tok_file = tmp_path / "token"
    _write_token(tok_file, generate_token())
    verifier = FileTokenVerifier(tok_file, tmp_path / "tokens")
    captured: dict[str, object] = {}

    def fake_signal(_sig: int, handler: object) -> None:
        captured["handler"] = handler

    reload_mock = MagicMock()
    with (
        patch("recallkeeper_mcp.server.signal.signal", side_effect=fake_signal),
        patch.object(site_profile, "reload_profile", reload_mock, create=True),
    ):
        assert install_sighup_reload(verifier) is True
        handler = captured["handler"]
        assert callable(handler)
        handler(signal.SIGHUP, None)

    assert verifier._force is True
    reload_mock.assert_not_called()
    with patch.object(site_profile, "reload_profile", reload_mock, create=True):
        assert consume_pending_profile_reload() is True
        reload_mock.assert_called_once_with(force=True)
        assert consume_pending_profile_reload() is False
        reload_mock.assert_called_once_with(force=True)

    # A failing deferred profile reload must be caught and never crash the server.
    request_profile_reload()
    with patch.object(site_profile, "reload_profile", side_effect=ValueError("bad toml"), create=True):
        assert consume_pending_profile_reload() is False
