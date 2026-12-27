#!/usr/bin/env python3
"""Print shell assignments for the maintenance scripts.

Values come from recallkeeper_mcp.config, the same resolver the server uses:
RECALLKEEPER_* first, then NEURALINK_*, then the legacy data directory and
database name when that is the install on disk. Run as:

    eval "$(python3 scripts/ops_env.py backup|notify|perms|install)"
"""
from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from recallkeeper_mcp.config import (  # noqa: E402
    BACKUP_MARKER,
    DEFAULT_DATA_DIR,
    DEFAULT_HOST,
    DEFAULT_PORT,
    LEGACY_BACKUP_MARKER,
    LEGACY_DEFAULT_DATA_DIR,
    LEGACY_UNIT_GLOB,
    UNIT_GLOB,
    _looks_used,
    default_data_dir,
    default_site_env,
    env,
    env_if_set,
    existing_db_name,
)


def emit(name: str, value: object) -> None:
    text = "" if value is None else str(value)
    print(f"{name}={shlex.quote(text)}")


def data_dir() -> Path:
    chosen = env("DATA_DIR")
    return Path(chosen).expanduser() if chosen else default_data_dir()


def systemd_data_dir() -> Path:
    """Data dir for Linux systemd unit rendering (XDG default, never macOS Application Support)."""
    chosen = env("DATA_DIR")
    if chosen:
        return Path(chosen).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    new = Path(xdg).expanduser() / "recallkeeper-mcp" if xdg else Path(DEFAULT_DATA_DIR).expanduser()
    old = Path(LEGACY_DEFAULT_DATA_DIR).expanduser()
    return new if (_looks_used(new) or not _looks_used(old)) else old


def site_env() -> Path:
    chosen = env("SITE_ENV")
    return Path(chosen).expanduser() if chosen else default_site_env()


def chosen_path(name: str, fallback: Path) -> Path:
    chosen = env(name)
    return Path(chosen).expanduser() if chosen else fallback


def backup(data: Path) -> None:
    emit("RECALLKEEPER_DATA_DIR", data)
    emit("RECALLKEEPER_DB_NAME", existing_db_name(data))
    emit("RECALLKEEPER_BACKUP_DIR", chosen_path("BACKUP_DIR", data / "backups"))
    emit("RECALLKEEPER_BACKUP_KEEP", env_if_set("BACKUP_KEEP", "14"))
    emit("RECALLKEEPER_OFFSITE_DIR", env("OFFSITE_DIR") or "")
    emit("RECALLKEEPER_OFFSITE_MOUNT", env("OFFSITE_MOUNT") or "")
    emit("RECALLKEEPER_OFFSITE_KEEP", env_if_set("OFFSITE_KEEP", "90"))
    emit("RECALLKEEPER_OFFSITE_REQUIRED", env("OFFSITE_REQUIRED") or "")
    emit("RECALLKEEPER_SITE_ENV", site_env())
    emit(
        "RECALLKEEPER_UNIT_DIR",
        chosen_path("UNIT_DIR", Path("~/.config/systemd/user").expanduser()),
    )
    emit("RECALLKEEPER_TOKENS_DIR", chosen_path("TOKENS_DIR", data / "tokens"))
    repo = env("REPO_DIR")
    emit("RECALLKEEPER_REPO_DIR", Path(repo).expanduser() if repo else Path(__file__).resolve().parents[1])
    emit("RECALLKEEPER_BACKUP_SKIP_DEVICE_CHECK", env("BACKUP_SKIP_DEVICE_CHECK") or "")
    emit("RECALLKEEPER_BACKUP_TEST_CORRUPT_OFFSITE", env("BACKUP_TEST_CORRUPT_OFFSITE") or "")
    emit("RECALLKEEPER_RETENTION_DAYS", env("RETENTION_DAYS", "90") or "90")
    emit("RECALLKEEPER_BACKUP_MARKER", BACKUP_MARKER)
    emit("RECALLKEEPER_LEGACY_BACKUP_MARKER", LEGACY_BACKUP_MARKER)
    emit("RECALLKEEPER_UNIT_GLOB", UNIT_GLOB)
    emit("RECALLKEEPER_LEGACY_UNIT_GLOB", LEGACY_UNIT_GLOB)


def notify(data: Path) -> None:
    emit("RECALLKEEPER_DATA_DIR", data)
    emit("RECALLKEEPER_ALERT_CMD", env("ALERT_CMD") or "")


def perms(data: Path) -> None:
    emit("RECALLKEEPER_DATA_DIR", data)
    emit("RECALLKEEPER_BACKUP_DIR", chosen_path("BACKUP_DIR", data / "backups"))
    emit("RECALLKEEPER_TOKENS_DIR", chosen_path("TOKENS_DIR", data / "tokens"))
    emit("RECALLKEEPER_TOKEN_FILE", chosen_path("TOKEN_FILE", data / "token"))
    emit("RECALLKEEPER_SITE_ENV", site_env())


def install(data: Path) -> None:
    emit("RECALLKEEPER_DATA_DIR", data)
    emit("RECALLKEEPER_TOKEN_FILE", chosen_path("TOKEN_FILE", data / "token"))
    emit("RECALLKEEPER_HOST", env("HOST", DEFAULT_HOST) or DEFAULT_HOST)
    emit("RECALLKEEPER_PORT", env("PORT", str(DEFAULT_PORT)) or str(DEFAULT_PORT))
    emit("RECALLKEEPER_SITE_ENV", site_env())
    emit("RECALLKEEPER_SANDBOX_STRICT", env("SANDBOX_STRICT") or "")
    emit("RECALLKEEPER_UV_PYTHON_DIR", env("UV_PYTHON_DIR") or "")
    emit("RECALLKEEPER_OFFSITE_DIR", env("OFFSITE_DIR") or "")


def main(argv: list[str]) -> int:
    profile = argv[1] if len(argv) > 1 else ""
    if profile == "backup":
        backup(data_dir())
    elif profile == "notify":
        notify(data_dir())
    elif profile == "perms":
        perms(data_dir())
    elif profile == "install":
        install(systemd_data_dir())
    else:
        print("usage: ops_env.py backup|notify|perms|install", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
