"""First-run setup that works on any machine.

`recallkeeper init` creates the data directory, the database, the site profile and a token,
then prints a ready-to-paste configuration block for the client it was asked about.

There are two ways for a client to reach the server, and init prints the one that fits:

  stdio   the client starts the server itself as a child process. Nothing listens on the
          network and no token is involved. This is how most MCP servers are set up, and
          the default for desktop clients.
  http    one long-running `recallkeeper serve` that several clients, or clients on other
          machines, share. Each client sends a bearer token.

Both use the same data directory, so they can be mixed.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass

from recallkeeper_mcp import __version__
from recallkeeper_mcp.auth import generate_token
from recallkeeper_mcp.config import Settings, env, load_settings

TRANSPORTS = ("stdio", "http")
CLIENTS = (
    "generic",
    "claude",
    "claude-code",
    "codex",
    "cursor",
    "antigravity",
    "windsurf",
    "zed",
    "grok-bot",
    "gemini-cli",
    "vscode",
)
DEFAULT_CLIENT = "generic"


@dataclass(frozen=True)
class ClientSpec:
    """How one agentic client is told about an MCP server."""

    key: str
    label: str
    note: str
    transport: str = "stdio"  # what init prints when --transport is not given
    bot: tuple[str, str, tuple[str, ...]] | None = None  # (id, name, aliases) it writes as


CLIENT_SPECS: dict[str, ClientSpec] = {
    "generic": ClientSpec(
        "generic", "any MCP client",
        "Most clients read this block from their MCP settings file.",
    ),
    "claude": ClientSpec(
        "claude", "Claude (Desktop or Code)",
        "Add this to claude_desktop_config.json (Desktop) or .mcp.json (Code).",
        bot=("claude", "Claude", ()),
    ),
    "claude-code": ClientSpec(
        "claude-code", "Claude Code",
        "Add this to .mcp.json in a project, or ~/.claude.json.",
        bot=("claude-code", "Claude Code", ()),
    ),
    "codex": ClientSpec(
        "codex", "Codex",
        "Add this to ~/.codex/config.toml.",
        bot=("codex", "Codex", ()),
    ),
    "cursor": ClientSpec(
        "cursor", "Cursor",
        "Add this to .cursor/mcp.json in a project, or the global mcp.json in Cursor settings.",
        bot=("cursor", "Cursor", ()),
    ),
    "antigravity": ClientSpec(
        "antigravity", "Antigravity",
        "Add this to ~/.gemini/antigravity/mcp_config.json (or your MCP servers config).",
        bot=("antigravity", "Antigravity", ()),
    ),
    "windsurf": ClientSpec(
        "windsurf", "Windsurf",
        "Add this to ~/.codeium/windsurf/mcp_config.json.",
        bot=("windsurf", "Windsurf", ()),
    ),
    "zed": ClientSpec(
        "zed", "Zed",
        "Add this to your Zed settings.json.",
        bot=("zed", "Zed", ()),
    ),
    "grok-bot": ClientSpec(
        "grok-bot", "Grok Bot",
        "Add this server under MCP servers in the bot's settings.",
        transport="http",
        bot=("grok", "Grok", ("grok-bot",)),
    ),
    "gemini-cli": ClientSpec(
        "gemini-cli", "Gemini CLI",
        "Add this to ~/.gemini/settings.json (or .gemini/settings.json in a project).",
        bot=("gemini", "Gemini CLI", ("gemini-cli",)),
    ),
    "vscode": ClientSpec(
        "vscode", "VS Code",
        "Add this to .vscode/mcp.json in a workspace (or User MCP settings).",
        bot=("vscode", "VS Code", ()),
    ),
}


def _mcp_url(settings: Settings, *, public_url: str | None = None) -> str:
    """The URL a client should use (normalized `public_url` when supplied)."""
    if public_url and public_url.strip():
        base = public_url.strip().rstrip("/")
        if not base.endswith("/mcp"):
            base = f"{base}/mcp"
        return base
    host = settings.host
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{settings.port}/mcp"


def _local_command(settings: Settings) -> tuple[str, list[str]]:
    """The command a client runs to start the server over stdio.

    The interpreter is given by its full path: desktop clients start servers without the
    user's shell PATH, so a bare `recallkeeper` often cannot be found.
    """
    return sys.executable, ["-m", "recallkeeper_mcp.entry", "serve", "--stdio"]


def _stdio_env(settings: Settings) -> dict[str, str]:
    """Settings the started server needs to find the same data. Empty for a default install."""
    out: dict[str, str] = {}
    if env("DATA_DIR"):
        out["RECALLKEEPER_DATA_DIR"] = str(settings.data_dir)
    if env("PROFILE"):
        from recallkeeper_mcp.site_profile import profile_path

        out["RECALLKEEPER_PROFILE"] = str(profile_path())
    return out


def _toml_inline_table(values: dict[str, str]) -> str:
    from recallkeeper_mcp.site_profile import _toml_str

    return "{ " + ", ".join(f"{_toml_str(k)} = {_toml_str(v)}" for k, v in values.items()) + " }"


def client_config(
    client: str,
    settings: Settings,
    token: str,
    transport: str | None = None,
    *,
    public_url: str | None = None,
) -> str:
    """A ready-to-paste configuration block for one client."""
    transport = transport or CLIENT_SPECS[client].transport
    if transport == "http":
        return _http_config(client, settings, token, public_url=public_url)
    command, args = _local_command(settings)
    extra_env = _stdio_env(settings)
    if client == "codex":
        from recallkeeper_mcp.site_profile import _toml_str

        args_toml = "[" + ", ".join(_toml_str(a) for a in args) + "]"
        text = (
            "[mcp_servers.recallkeeper]\n"
            f"command = {_toml_str(command)}\n"
            f"args = {args_toml}\n"
        )
        if extra_env:
            text += f"env = {_toml_inline_table(extra_env)}\n"
        return text
    if client == "vscode":
        vscode_entry: dict[str, object] = {"type": "stdio", "command": command, "args": args}
        if extra_env:
            vscode_entry["env"] = extra_env
        return json.dumps({"servers": {"recallkeeper": vscode_entry}}, indent=2)
    entry: dict[str, object] = {"command": command, "args": args}
    if extra_env:
        entry["env"] = extra_env
    top_key = "context_servers" if client == "zed" else "mcpServers"
    return json.dumps({top_key: {"recallkeeper": entry}}, indent=2)


def _http_config(
    client: str,
    settings: Settings,
    token: str,
    *,
    public_url: str | None = None,
) -> str:
    url = _mcp_url(settings, public_url=public_url)
    auth = {"Authorization": f"Bearer {token}"}
    if client == "claude-code":
        return json.dumps(
            {"mcpServers": {"recallkeeper": {"type": "http", "url": url, "headers": auth}}},
            indent=2,
        )
    if client == "gemini-cli":
        return json.dumps(
            {"mcpServers": {"recallkeeper": {"httpUrl": url, "headers": auth}}},
            indent=2,
        )
    if client == "vscode":
        return json.dumps(
            {"servers": {"recallkeeper": {"type": "http", "url": url, "headers": auth}}},
            indent=2,
        )
    if client in ("claude", "cursor", "antigravity", "windsurf"):
        return json.dumps({"mcpServers": {"recallkeeper": {"url": url, "headers": auth}}}, indent=2)
    if client == "zed":
        return json.dumps({"context_servers": {"recallkeeper": {"url": url, "headers": auth}}}, indent=2)
    if client == "codex":
        from recallkeeper_mcp.site_profile import _toml_str

        return (
            "[mcp_servers.recallkeeper]\n"
            f"url = {_toml_str(url)}\n"
            f"http_headers = {_toml_inline_table(auth)}\n"
        )
    if client == "grok-bot":
        body = {"name": "recallkeeper", "url": url, "transport": "http", "headers": auth}
        return json.dumps(body, indent=2)
    return (
        f"URL: {url}\n"
        f"Header: Authorization: Bearer {token}\n"
        "Transport: streamable HTTP at /mcp"
    )


def _ensure_profile(client: str, owner_name: str | None) -> tuple[str, str | None]:
    """Create the site profile when there is none. Returns (state, bot id for this client).

    An existing profile is never rewritten here: it is the owner's file. `recallkeeper
    bot-add` changes it on request.
    """
    from recallkeeper_mcp.site_profile import (
        DEFAULT_OWNER_NAME,
        ProfileError,
        SiteProfile,
        load_profile,
        profile_path,
        with_bot,
        write_profile,
    )

    path = profile_path()
    spec = CLIENT_SPECS[client]
    if path.exists():
        current = load_profile(path)
        known = current.registry()
        bot_id = spec.bot[0] if spec.bot and spec.bot[0] in known else None
        return "already present", bot_id
    profile = SiteProfile(owner_name=(owner_name or "").strip() or DEFAULT_OWNER_NAME)
    bot_id = None
    if spec.bot:
        slug, name, aliases = spec.bot
        try:
            profile = with_bot(profile, slug, name, aliases)
            bot_id = slug
        except ProfileError:
            bot_id = None
    write_profile(profile, path)
    return "created", bot_id


def _ensure_token(settings: Settings) -> tuple[str, bool]:
    """Create the owner token if missing. Returns (token, created)."""
    from recallkeeper_mcp.site_profile import write_private_atomic

    path = settings.token_file
    if path.exists():
        token = path.read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError(f"Token file is empty: {path}")
        return token, False
    token = generate_token()
    write_private_atomic(path, token + "\n")
    return token, True


def _ensure_database(settings: Settings) -> bool:
    """Create the database and apply every migration. Returns True when it was created."""
    from recallkeeper_mcp.embeddings import EmbeddingService
    from recallkeeper_mcp.store import MemoryStore

    existed = settings.db_path.exists()
    store = MemoryStore(
        settings.db_path,
        EmbeddingService(model_name="disabled", enabled=False, _model=None),
    )
    try:
        pass
    finally:
        store.close()
    return not existed


def run_init(
    client: str = DEFAULT_CLIENT,
    *,
    quiet: bool = False,
    transport: str | None = None,
    owner_name: str | None = None,
) -> int:
    """First-run setup. Prints what happened and the client configuration."""
    if client not in CLIENT_SPECS:
        print(
            f"recallkeeper: unknown client {client!r}. Choose one of: {', '.join(CLIENTS)}",
            file=sys.stderr,
        )
        return 2
    if transport is not None and transport not in TRANSPORTS:
        print(
            f"recallkeeper: unknown transport {transport!r}. Choose one of: {', '.join(TRANSPORTS)}",
            file=sys.stderr,
        )
        return 2
    from recallkeeper_mcp.site_profile import ProfileError, profile_path

    settings = load_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    created_db = _ensure_database(settings)
    try:
        token, created_token = _ensure_token(settings)
    except ValueError as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        return 2
    try:
        profile_state, bot_id = _ensure_profile(client, owner_name)
    except ProfileError as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        return 2
    spec = CLIENT_SPECS[client]
    transport = transport or spec.transport

    if not quiet:
        print(f"Recallkeeper {__version__}")
        print(f"  data directory: {settings.data_dir}")
        print(f"  database:       {settings.db_path}"
              f" ({'created' if created_db else 'already present'})")
        print(f"  profile:        {profile_path()} ({profile_state})")
        print(f"  token file:     {settings.token_file}"
              f" ({'created' if created_token else 'already present'})")
        print()
        if transport == "http":
            print(f"Start the server (it listens on {settings.host}:{settings.port}):")
            print("  recallkeeper serve" if _on_path() else f"  {sys.executable} -m recallkeeper_mcp.cli serve")
            print()
        print(f"Add it to {spec.label}. {spec.note}")
        if transport == "stdio":
            print("The client starts the server itself; there is nothing to keep running.")
        print()
        print(client_config(client, settings, token, transport))
        print()
        if bot_id:
            print(f"This client writes memories as source_bot \"{bot_id}\".")
        if profile_state == "created":
            print("Your name, your bots and who may read medical or id records are set in the profile.")
            print("Add another bot with: recallkeeper bot-add <id>")
        other = "http" if transport == "stdio" else "stdio"
        print(f"For the {other} setup, run: recallkeeper init --client {client} --transport {other}")
        if transport == "http":
            print("Keep the token private: anyone with it can read and write this memory.")
    return 0


def _on_path() -> bool:
    """Whether the console script is importable by name, so the hint is accurate."""
    from shutil import which

    return which("recallkeeper") is not None
