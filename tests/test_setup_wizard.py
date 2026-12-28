"""First-run setup on a plain machine (no systemd, any OS), for stdio and for HTTP."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recallkeeper_mcp import setup_wizard
from recallkeeper_mcp.config import Settings


def _settings(data_dir: Path, port: int = 47840) -> Settings:
    return Settings(
        data_dir=data_dir,
        token_file=data_dir / "token",
        host="127.0.0.1",
        port=port,
        max_content_bytes=65536,
        rate_limit_per_minute=120,
    )


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    data = tmp_path / "data"
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data))
    monkeypatch.delenv("NEURALINK_DATA_DIR", raising=False)
    monkeypatch.delenv("RECALLKEEPER_PORT", raising=False)
    return data


def test_init_creates_data_dir_database_and_token(clean_env: Path) -> None:
    data = clean_env
    assert not (data / "recallkeeper.db").exists()
    code = setup_wizard.run_init("generic", quiet=True)
    assert code == 0
    assert data.is_dir()
    assert (data / "recallkeeper.db").exists()
    assert (data / "token").exists()
    assert (data / "token").read_text(encoding="utf-8").strip()


def test_init_is_idempotent_and_keeps_the_same_token(clean_env: Path) -> None:
    data = clean_env
    setup_wizard.run_init("generic", quiet=True)
    first = (data / "token").read_text(encoding="utf-8").strip()
    setup_wizard.run_init("generic", quiet=True)
    assert (data / "token").read_text(encoding="utf-8").strip() == first


def test_init_reports_existing_state_rather_than_failing(clean_env: Path, capsys) -> None:
    setup_wizard.run_init("generic", quiet=False)
    capsys.readouterr()
    setup_wizard.run_init("generic", quiet=False)
    out = capsys.readouterr().out
    assert "already present" in out
    assert "created" not in out.split("database:")[1].split("\n")[0]


def test_grok_bot_config_has_url_auth_and_transport(clean_env: Path) -> None:
    setup_wizard.run_init("generic", quiet=True)
    settings = _settings(clean_env, port=47840)
    body = json.loads(setup_wizard.client_config("grok-bot", settings, "tok123"))
    assert body["url"] == "http://127.0.0.1:47840/mcp"
    assert body["headers"]["Authorization"] == "Bearer tok123"
    assert body["transport"] == "http"


def test_claude_and_cursor_configs_use_mcp_servers_shape(clean_env: Path) -> None:
    settings = _settings(clean_env)
    for client in ("claude", "cursor", "antigravity", "windsurf"):
        body = json.loads(setup_wizard.client_config(client, settings, "tok", "http"))
        assert "recallkeeper" in body["mcpServers"]
        assert body["mcpServers"]["recallkeeper"]["url"].endswith("/mcp")
    zed_http = json.loads(setup_wizard.client_config("zed", settings, "tok", "http"))
    assert "recallkeeper" in zed_http["context_servers"]
    assert zed_http["context_servers"]["recallkeeper"]["url"].endswith("/mcp")


def test_desktop_clients_get_a_stdio_command_by_default(clean_env: Path) -> None:
    """The normal MCP setup: the client starts the server, no URL and no token."""
    import sys

    settings = _settings(clean_env)
    for client in ("generic", "claude", "cursor", "antigravity", "windsurf", "zed"):
        text = setup_wizard.client_config(client, settings, "tok-secret")
        top_key = "context_servers" if client == "zed" else "mcpServers"
        entry = json.loads(text)[top_key]["recallkeeper"]
        assert entry["command"] == sys.executable, client
        assert entry["args"][-2:] == ["serve", "--stdio"], client
        assert "url" not in entry and "headers" not in entry
        assert "tok-secret" not in text
        # clean_env sets the data dir, so the started server must be told about it.
        assert entry["env"]["RECALLKEEPER_DATA_DIR"] == str(settings.data_dir)


def test_stdio_config_omits_env_for_a_default_install(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RECALLKEEPER_DATA_DIR")
    monkeypatch.delenv("RECALLKEEPER_PROFILE")
    entry = json.loads(setup_wizard.client_config("generic", _settings(clean_env), "tok"))
    assert "env" not in entry["mcpServers"]["recallkeeper"]


def test_grok_bot_defaults_to_http(clean_env: Path) -> None:
    assert setup_wizard.CLIENT_SPECS["grok-bot"].transport == "http"
    assert setup_wizard.DEFAULT_CLIENT == "generic"


def test_unknown_transport_is_rejected_cleanly(clean_env: Path, capsys) -> None:
    assert setup_wizard.run_init("generic", quiet=True, transport="carrier-pigeon") == 2
    assert "unknown transport" in capsys.readouterr().err


def test_codex_config_is_toml_with_data_dir(clean_env: Path) -> None:
    settings = _settings(clean_env)
    text = setup_wizard.client_config("codex", settings, "tok")
    assert "[mcp_servers.recallkeeper]" in text
    assert "RECALLKEEPER_DATA_DIR" in text
    # The command really is a stdio server: it used to print the HTTP `serve` command here.
    assert '"--stdio"' in text
    import tomllib

    parsed = tomllib.loads(text)["mcp_servers"]["recallkeeper"]
    assert parsed["env"]["RECALLKEEPER_DATA_DIR"] == str(settings.data_dir)
    assert parsed["args"][-1] == "--stdio"
    http = tomllib.loads(setup_wizard.client_config("codex", settings, "tok", "http"))
    assert http["mcp_servers"]["recallkeeper"]["url"].endswith("/mcp")


def test_wildcard_bind_prints_a_usable_loopback_url(clean_env: Path) -> None:
    settings = Settings(
        data_dir=clean_env, token_file=clean_env / "token", host="0.0.0.0", port=47840,
        max_content_bytes=65536, rate_limit_per_minute=120,
    )
    body = json.loads(setup_wizard.client_config("grok-bot", settings, "tok"))
    assert body["url"] == "http://127.0.0.1:47840/mcp"


def test_every_advertised_client_renders(clean_env: Path) -> None:
    settings = _settings(clean_env)
    for client in setup_wizard.CLIENTS:
        for transport in setup_wizard.TRANSPORTS:
            text = setup_wizard.client_config(client, settings, "tok", transport)
            assert text.strip(), (client, transport)


def test_unknown_client_is_rejected_cleanly(clean_env: Path, capsys) -> None:
    code = setup_wizard.run_init("not-a-client", quiet=True)
    assert code == 2
    err = capsys.readouterr().err
    assert "unknown client" in err
    assert "grok-bot" in err


def test_owner_name_override_reaches_agent_instructions(monkeypatch: pytest.MonkeyPatch) -> None:
    """A release for other people cannot address every agent as the original owner."""
    from recallkeeper_mcp.config import owner_name
    from recallkeeper_mcp.server import server_instructions

    monkeypatch.delenv("RECALLKEEPER_OWNER_NAME", raising=False)
    monkeypatch.delenv("NEURALINK_OWNER_NAME", raising=False)
    assert owner_name() == "Robin"
    assert "Robin" in server_instructions()

    monkeypatch.setenv("RECALLKEEPER_OWNER_NAME", "Alex")
    assert owner_name() == "Alex"
    text = server_instructions()
    assert "Alex" in text
    assert "Robin" not in text


def test_blank_owner_name_falls_back_to_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from recallkeeper_mcp.config import owner_name

    monkeypatch.setenv("RECALLKEEPER_OWNER_NAME", "   ")
    assert owner_name() == "Robin"


def test_legacy_owner_name_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    from recallkeeper_mcp.config import owner_name

    monkeypatch.delenv("RECALLKEEPER_OWNER_NAME", raising=False)
    monkeypatch.setenv("NEURALINK_OWNER_NAME", "Alex")
    assert owner_name() == "Alex"


def test_init_survives_a_filesystem_without_posix_modes(clean_env: Path, monkeypatch) -> None:
    """Windows has no mode bits; a chmod failure must not break first-run setup."""
    from recallkeeper_mcp import setup_wizard

    def no_chmod(self, mode, *a, **k):  # noqa: ANN001
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(Path, "chmod", no_chmod)
    code = setup_wizard.run_init("generic", quiet=True)
    assert code == 0
    assert (clean_env / "token").read_text(encoding="utf-8").strip()


def test_new_agent_presets_register_bot_id_on_init(clean_env: Path, capsys) -> None:
    for idx, client in enumerate(("antigravity", "windsurf", "zed")):
        data = clean_env / f"c{idx}"
        profile = data / "profile.toml"
        import os

        old_d = os.environ.get("RECALLKEEPER_DATA_DIR")
        old_p = os.environ.get("RECALLKEEPER_PROFILE")
        os.environ["RECALLKEEPER_DATA_DIR"] = str(data)
        os.environ["RECALLKEEPER_PROFILE"] = str(profile)
        try:
            assert setup_wizard.run_init(client, quiet=False) == 0
            out = capsys.readouterr().out
            assert f'source_bot "{client}"' in out
            assert f"[bots.{client}]" in profile.read_text(encoding="utf-8")
        finally:
            if old_d is None:
                os.environ.pop("RECALLKEEPER_DATA_DIR", None)
            else:
                os.environ["RECALLKEEPER_DATA_DIR"] = old_d
            if old_p is None:
                os.environ.pop("RECALLKEEPER_PROFILE", None)
            else:
                os.environ["RECALLKEEPER_PROFILE"] = old_p
