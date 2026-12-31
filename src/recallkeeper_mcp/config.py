from __future__ import annotations

import os
import sys
from dataclasses import dataclass, fields
from pathlib import Path

from recallkeeper_mcp import __version__

DEFAULT_PORT = 47840
DEFAULT_HOST = "127.0.0.1"
DEFAULT_MAX_CONTENT_BYTES = 65_536
DEFAULT_RATE_LIMIT_PER_MINUTE = 120
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# The name this project shipped under before the rename. Every RECALLKEEPER_* setting still
# accepts its NEURALINK_* spelling as a fallback, and an install that already has a data
# directory under the old default keeps using it, so an upgrade never starts on an empty
# memory. See `env` and `default_data_dir`.
LEGACY_ENV_PREFIX = "NEURALINK_"
ENV_PREFIX = "RECALLKEEPER_"
LEGACY_DEFAULT_DATA_DIR = "~/.local/share/neuralink-mcp"
DEFAULT_DATA_DIR = "~/.local/share/recallkeeper-mcp"
LEGACY_DB_NAME = "neuralink.db"
DB_NAME = "recallkeeper.db"
# Backup copies written before the rename. New copies use the new name; the old files stay
# where they are and still count as backups. Rotation does not delete them.
LEGACY_BACKUP_GLOB = "neuralink-*.db"
BACKUP_GLOB = "recallkeeper-*.db"
BACKUP_GLOBS = (BACKUP_GLOB, LEGACY_BACKUP_GLOB)
LEGACY_BACKUP_MARKER = ".neuralink-backup-target"
BACKUP_MARKER = ".recallkeeper-backup-target"
LEGACY_UNIT_GLOB = "neuralink-*"
UNIT_GLOB = "recallkeeper-*"
LEGACY_SITE_ENV = "~/.config/neuralink-mcp/env"
DEFAULT_SITE_ENV = "~/.config/recallkeeper-mcp/env"


def env(name: str, default: str | None = None) -> str | None:
    """Read a RECALLKEEPER_* setting, falling back to its NEURALINK_* spelling.

    `name` is the name without the prefix, for example "DATA_DIR". The new name wins when
    both are set, so a half-finished upgrade cannot silently keep an old value.
    """
    new = os.environ.get(ENV_PREFIX + name)
    if new is not None and new.strip():
        return new
    old = os.environ.get(LEGACY_ENV_PREFIX + name)
    if old is not None and old.strip():
        return old
    return default


def _looks_used(path: Path) -> bool:
    """Whether a data directory holds a store this project would care about."""
    return (path / ".initialized").exists() or (path / DB_NAME).exists() or (
        path / LEGACY_DB_NAME
    ).exists()


def default_data_dir() -> Path:
    """The data directory: an existing legacy one wins, else the platform default.

    An install from before the rename has its database in the old default directory. If that
    directory looks used and the new one does not, keep using it: starting on a new empty
    path would look like every memory had been lost.

    Otherwise the new platform directory is used: ``%LOCALAPPDATA%\\Recallkeeper`` on Windows,
    ``~/Library/Application Support/Recallkeeper`` on macOS, and the XDG data directory
    (``~/.local/share/recallkeeper-mcp``) on Linux. RECALLKEEPER_DATA_DIR overrides all of it.
    """
    old = Path(LEGACY_DEFAULT_DATA_DIR).expanduser()
    new = _platform_data_dir()
    if _looks_used(new) or not _looks_used(old):
        return new
    return old


def _platform_data_dir() -> Path:
    """The per-user data directory for this operating system."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "Recallkeeper"
    elif sys.platform == "darwin":
        return Path("~/Library/Application Support/Recallkeeper").expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg).expanduser() / "recallkeeper-mcp"
    return Path(DEFAULT_DATA_DIR).expanduser()


def existing_db_name(data_dir: Path) -> str:
    """The database file name already present in `data_dir`, else the new default."""
    if (data_dir / DB_NAME).exists():
        return DB_NAME
    if (data_dir / LEGACY_DB_NAME).exists():
        return LEGACY_DB_NAME
    return DB_NAME


def env_if_set(name: str, default: str | None = None) -> str | None:
    """The RECALLKEEPER_* value when that key is present, else NEURALINK_*, else default.

    Unlike `env`, a blank value is kept. Backup keep-counts use this: an empty
    RECALLKEEPER_BACKUP_KEEP is a configuration error, not a request for the default.
    """
    new_key = ENV_PREFIX + name
    if new_key in os.environ:
        return os.environ[new_key]
    old_key = LEGACY_ENV_PREFIX + name
    if old_key in os.environ:
        return os.environ[old_key]
    return default


def default_site_env() -> Path:
    """Site settings file: the new path, or the pre-rename file when only that one exists."""
    new = Path(DEFAULT_SITE_ENV).expanduser()
    old = Path(LEGACY_SITE_ENV).expanduser()
    if new.exists() or not old.exists():
        return new
    return old


def owner_name() -> str:
    """How server-written text refers to the person the agents work for.

    RECALLKEEPER_OWNER_NAME wins, then the name in the site profile, then the neutral default
    ("the owner"). No name is built into the code.
    """
    from recallkeeper_mcp.site_profile import PROFILE

    configured = (env("OWNER_NAME") or "").strip()
    return configured or PROFILE.owner_name


def owner_name_start() -> str:
    """owner_name() for the start of a sentence ("The owner said ...")."""
    name = owner_name()
    return name[:1].upper() + name[1:]


def __getattr__(name: str) -> str:
    # OWNER_ENTITY is the owner's entity id. It is on so many memories that ask never treats
    # it as a shared topic. It comes from the site profile, which imports this module, so it
    # is resolved on first use instead of at import.
    if name == "OWNER_ENTITY":
        from recallkeeper_mcp.site_profile import OWNER_ENTITY

        return OWNER_ENTITY
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Relevance floor for recall. With embeddings on, a semantic candidate is kept when
#   (cosine >= hard floor AND z >= hub z)  OR  (cosine >= soft floor AND z >= min z),
# where z = (cosine - mean) / std of this query's cosines over the rows the caller may see.
# With too few rows for the statistics (RECALL_Z_MIN_ROWS) only the hard floor applies.
# A real keyword hit is kept regardless (see store.RECALL_COMMON_WORDS and the df rule).
RECALL_MIN_COSINE = 0.64  # hard floor (calibrated on a real corpus of a few thousand memories)
RECALL_SOFT_COSINE = 0.60  # soft floor, needs a clear outlier (z >= RECALL_MIN_Z)
RECALL_MIN_Z = 3.0
RECALL_HUB_Z = 2.5  # a row above the hard floor but not an outlier is a hub, close to everything
RECALL_Z_MIN_ROWS = 20
RECALL_MIN_COSINE_ENV = "RECALL_MIN_COSINE"
RECALL_SOFT_COSINE_ENV = "RECALL_SOFT_COSINE"
RECALL_MIN_Z_ENV = "RECALL_MIN_Z"
RECALL_HUB_Z_ENV = "RECALL_HUB_Z"
# A query word counts as a real keyword only when at most this share of the caller's active
# rows contain it (and never fewer than RECALL_KEYWORD_MIN_DF rows).
RECALL_KEYWORD_MAX_DF_SHARE = 0.15
RECALL_KEYWORD_MIN_DF = 3


def parse_min_cosine(value: object) -> float:
    """A recall cosine floor: a number from 0 to 1. Raises ValueError otherwise."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid recall cosine floor {value!r}: expected a number from 0 to 1")
    try:
        floor = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid recall cosine floor {value!r}: expected a number from 0 to 1"
        ) from None
    if not 0.0 <= floor <= 1.0:  # also rejects nan
        raise ValueError(f"Invalid recall cosine floor {value!r}: expected a number from 0 to 1")
    return floor


def parse_z(value: object) -> float:
    """A z threshold: a finite number from -100 to 100. Raises ValueError otherwise."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid recall z threshold {value!r}: expected a number")
    try:
        z = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid recall z threshold {value!r}: expected a number") from None
    if not -100.0 <= z <= 100.0:  # also rejects nan and inf
        raise ValueError(f"Invalid recall z threshold {value!r}: expected a number from -100 to 100")
    return z


def _from_env(name: str, default: float, parse) -> float:  # noqa: ANN001
    raw = (env(name) or "").strip()
    if not raw:
        return default
    try:
        return parse(raw)
    except ValueError as exc:
        # Report the canonical name, whichever spelling supplied the value.
        raise ValueError(f"{ENV_PREFIX}{name}: {exc}") from None


def recall_min_cosine_from_env() -> float:
    """The hard floor from RECALLKEEPER_RECALL_MIN_COSINE, or RECALL_MIN_COSINE when unset."""
    return _from_env(RECALL_MIN_COSINE_ENV, RECALL_MIN_COSINE, parse_min_cosine)


@dataclass(frozen=True)
class RecallFloor:
    """The four tunable values of the semantic relevance floor (see RECALL_MIN_COSINE)."""

    hard: float = RECALL_MIN_COSINE
    soft: float = RECALL_SOFT_COSINE
    min_z: float = RECALL_MIN_Z
    hub_z: float = RECALL_HUB_Z
    min_rows: int = RECALL_Z_MIN_ROWS

    def __post_init__(self) -> None:
        parse_min_cosine(self.hard)
        parse_min_cosine(self.soft)
        parse_z(self.min_z)
        parse_z(self.hub_z)
        if isinstance(self.min_rows, bool) or not isinstance(self.min_rows, int) or self.min_rows < 2:
            raise ValueError(f"Invalid min_rows {self.min_rows!r}: expected an integer >= 2")

    @classmethod
    def from_env(cls) -> RecallFloor:
        return cls(
            hard=recall_min_cosine_from_env(),
            soft=_from_env(RECALL_SOFT_COSINE_ENV, RECALL_SOFT_COSINE, parse_min_cosine),
            min_z=_from_env(RECALL_MIN_Z_ENV, RECALL_MIN_Z, parse_z),
            hub_z=_from_env(RECALL_HUB_Z_ENV, RECALL_HUB_Z, parse_z),
        )


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    token_file: Path
    host: str
    port: int
    max_content_bytes: int
    rate_limit_per_minute: int
    tokens_dir: Path | None = None
    version: str = __version__
    recall_min_cosine: float = RECALL_MIN_COSINE
    recall_soft_cosine: float = RECALL_SOFT_COSINE
    recall_min_z: float = RECALL_MIN_Z
    recall_hub_z: float = RECALL_HUB_Z
    # Which MCP tools to register, as a RECALLKEEPER_TOOLSETS value (see toolsets.py). None
    # registers every tool, which is what a Settings built in code gets; load_settings reads
    # the variable, default core. It is parsed only when a server is built (`tools`), so a bad
    # value stops `serve` and never the other commands.
    toolsets: str | None = None
    # Hours until a session memory expires when the write gives no ttl_hours, as the
    # RECALLKEEPER_SESSION_TTL_HOURS text (None: 24, see scopes.py). Parsed only when a server
    # is built (`session_ttl_hours`), like toolsets, so a bad value never stops other commands.
    session_ttl: str | None = None
    # Optional OAuth 2.1 authorization server. Off unless oauth_enabled is set. The issuer is
    # the public URL operators configure; it is never taken from a request Host header.
    oauth_enabled: bool = False
    oauth_issuer: str | None = None
    oauth_resource: str | None = None
    oauth_base_path: str = "/mcp"
    oauth_redirect_allow: tuple[str, ...] | None = None
    oauth_owner_passphrase: str | None = None
    allowed_origins: tuple[str, ...] = ()
    # Trust the rightmost X-Forwarded-For entry from a loopback peer (opt-in behind a reverse proxy).
    trust_proxy: bool = False
    # Expose /metrics without a Bearer token (off by default; requires stats access otherwise).
    metrics_public: bool = False
    # Optional v0.5.0 Wave 3 settings (console UI, Postgres URL, webhook sink, OIDC SSO / CI JWT).
    console_enabled: bool = False
    database_url: str | None = None
    webhook_url: str | None = None
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_jwks_url: str | None = None
    oidc_jwks_file: Path | None = None
    oidc_client_id: str | None = None
    oidc_client_secret_file: Path | None = None
    oidc_claim_map_file: Path | None = None
    oidc_redirect_uri: str | None = None
    # Lifetimes and the consent failure cap. Not environment variables: the HTTP server uses
    # these defaults, and tests pass shorter values on the Settings they build.
    oauth_access_ttl: int = 3600
    oauth_code_ttl: int = 60
    oauth_refresh_ttl: int = 30 * 24 * 3600
    oauth_failure_limit: int = 8

    def __repr__(self) -> str:
        parts: list[str] = []
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in ("oauth_owner_passphrase", "database_url", "webhook_url"):
                value = "<set>" if value else None
            parts.append(f"{field.name}={value!r}")
        return "Settings(" + ", ".join(parts) + ")"

    def __post_init__(self) -> None:
        # Read the property so its validation runs; the value itself is not kept here.
        _ = self.recall_floor

    @property
    def recall_floor(self) -> RecallFloor:
        return RecallFloor(
            hard=self.recall_min_cosine,
            soft=self.recall_soft_cosine,
            min_z=self.recall_min_z,
            hub_z=self.recall_hub_z,
        )

    @property
    def tools(self) -> frozenset[str] | None:
        """The tool names to register, or None for every tool. Raises ToolsetError."""
        if self.toolsets is None:
            return None
        from recallkeeper_mcp.toolsets import parse_toolsets

        return parse_toolsets(self.toolsets)

    @property
    def session_ttl_hours(self) -> float:
        """Hours a session memory lives by default. Raises ScopeError for a bad value."""
        from recallkeeper_mcp.scopes import DEFAULT_SESSION_TTL_HOURS, ScopeError, parse_ttl_hours

        try:
            hours = parse_ttl_hours(self.session_ttl)
        except ScopeError as exc:
            raise ScopeError(f"RECALLKEEPER_SESSION_TTL_HOURS: {exc}") from None
        return DEFAULT_SESSION_TTL_HOURS if hours is None else hours

    @property
    def db_path(self) -> Path:
        return self.data_dir / existing_db_name(self.data_dir)


def load_settings() -> Settings:
    data_dir = Path(env("DATA_DIR") or default_data_dir()).expanduser()
    token_file = Path(env("TOKEN_FILE") or str(data_dir / "token")).expanduser()
    tokens_dir = Path(env("TOKENS_DIR") or str(data_dir / "tokens")).expanduser()
    host = env("HOST", DEFAULT_HOST) or DEFAULT_HOST
    port = int(env("PORT", str(DEFAULT_PORT)) or DEFAULT_PORT)
    max_content_bytes = int(
        env("MAX_CONTENT_BYTES", str(DEFAULT_MAX_CONTENT_BYTES)) or DEFAULT_MAX_CONTENT_BYTES
    )
    rate_limit_per_minute = int(
        env("RATE_LIMIT_PER_MINUTE", str(DEFAULT_RATE_LIMIT_PER_MINUTE))
        or DEFAULT_RATE_LIMIT_PER_MINUTE
    )
    floor = RecallFloor.from_env()
    from recallkeeper_mcp.toolsets import DEFAULT_TOOLSETS, TOOLSETS_ENV

    allow_raw = env("OAUTH_REDIRECT_ALLOW")
    redirect_allow = (
        tuple(part.strip() for part in allow_raw.split(",") if part.strip())
        if allow_raw
        else None
    )
    return Settings(
        data_dir=data_dir,
        token_file=token_file,
        tokens_dir=tokens_dir,
        host=host,
        port=port,
        max_content_bytes=max_content_bytes,
        rate_limit_per_minute=rate_limit_per_minute,
        recall_min_cosine=floor.hard,
        recall_soft_cosine=floor.soft,
        recall_min_z=floor.min_z,
        recall_hub_z=floor.hub_z,
        toolsets=env(TOOLSETS_ENV) or DEFAULT_TOOLSETS,
        session_ttl=env("SESSION_TTL_HOURS"),
        oauth_enabled=_flag_on("OAUTH"),
        oauth_issuer=(env("OAUTH_ISSUER") or "").strip() or None,
        oauth_resource=(env("OAUTH_RESOURCE") or "").strip() or None,
        oauth_base_path=(env("OAUTH_BASE_PATH") or "/mcp").strip() or "/mcp",
        oauth_redirect_allow=redirect_allow,
        oauth_owner_passphrase=env("OAUTH_OWNER_PASSPHRASE"),
        allowed_origins=_csv("ALLOWED_ORIGINS"),
        trust_proxy=_flag_on("TRUST_PROXY"),
        metrics_public=_flag_on("METRICS_PUBLIC"),
        console_enabled=_flag_on("CONSOLE"),
        database_url=(env("DATABASE_URL") or "").strip() or None,
        webhook_url=(env("WEBHOOK_URL") or "").strip() or None,
        oidc_issuer=(env("OIDC_ISSUER") or "").strip() or None,
        oidc_audience=(env("OIDC_AUDIENCE") or "").strip() or None,
        oidc_jwks_url=(env("OIDC_JWKS_URL") or "").strip() or None,
        oidc_jwks_file=_opt_path("OIDC_JWKS_FILE"),
        oidc_client_id=(env("OIDC_CLIENT_ID") or "").strip() or None,
        oidc_client_secret_file=_opt_path("OIDC_CLIENT_SECRET_FILE"),
        oidc_claim_map_file=_opt_path("OIDC_CLAIM_MAP_FILE"),
        oidc_redirect_uri=(env("OIDC_REDIRECT_URI") or "").strip() or None,
    )


def _opt_path(name: str) -> Path | None:
    raw = (env(name) or "").strip()
    return Path(raw).expanduser() if raw else None


def _flag_on(name: str) -> bool:
    """True for 1, true, yes or on. Anything else, including unset, is false."""
    return (env(name) or "").strip().lower() in {"1", "true", "yes", "on"}


def _csv(name: str) -> tuple[str, ...]:
    raw = env(name) or ""
    items: list[str] = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if any(char in item for char in " \t\r\n"):
            raise ValueError(f"{ENV_PREFIX}{name} entry {item!r} must not contain whitespace")
        items.append(item)
    return tuple(items)
