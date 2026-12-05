#!/usr/bin/env python3
"""recallkeeper health check (stdlib only). Prints one JSON object, exit 1 on any problem.

Env: RECALLKEEPER_DATA_DIR, RECALLKEEPER_BACKUP_DIR, RECALLKEEPER_PORT (47840),
RECALLKEEPER_HEALTH_URL, RECALLKEEPER_TOKEN_FILE, RECALLKEEPER_OFFSITE_DIR,
RECALLKEEPER_MIN_FREE_MB (500), RECALLKEEPER_ALERT_REVIEW_BACKLOG,
RECALLKEEPER_OFFSITE_REQUIRED (1 makes a missing RECALLKEEPER_OFFSITE_DIR a problem).

Each RECALLKEEPER_* name falls back to NEURALINK_*. The data directory, database
file and backup names are resolved by recallkeeper_mcp.config, the same way the
server does, so this still runs on the system Python when the venv is broken.
"""
from __future__ import annotations

import glob
import json
import math
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from recallkeeper_mcp.config import (  # noqa: E402
    BACKUP_GLOBS,
    default_data_dir,
    env,
    env_if_set,
    existing_db_name,
)

MAX_AGE_H = 26


SQLITE_MAGIC = b"SQLite format 3\x00"


def newest(directory: str, names: tuple[str, ...]):
    """Return (age in hours, path) of the newest file matching any name, or None."""
    files: list[str] = []
    for name in names:
        files.extend(glob.glob(os.path.join(directory, name)))
    if not files:
        return None
    best = max(files, key=os.path.getmtime)
    return (time.time() - os.path.getmtime(best)) / 3600, best


def bad_db_file(path: str) -> str | None:
    try:
        if os.path.getsize(path) == 0:
            return "is empty"
        with open(path, "rb") as fh:
            if fh.read(16) != SQLITE_MAGIC:
                return "does not start with the SQLite header"
    except OSError as e:
        return f"is unreadable ({type(e).__name__})"
    return None


def finite_float(name: str, default: str | None, problems: list[str]):
    raw = env_if_set(name.removeprefix("RECALLKEEPER_"), default)
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
    except ValueError:
        problems.append(f"{name} is not a number")
        return None
    if not math.isfinite(v):
        problems.append(f"{name} is not a finite number")
        return None
    return v


def backlog_of(body: dict):
    for key in ("review_backlog", "review_backlog_count", "review_pending"):
        v = body.get(key)
        if isinstance(v, dict):
            v = v.get("count", v.get("total"))
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
    return None


def _path(value: str | None, fallback: Path) -> str:
    return str(Path(value).expanduser() if value else fallback)


def main() -> int:
    data_path = Path(env("DATA_DIR") or default_data_dir()).expanduser()
    data = str(data_path)
    backup_dir = _path(env("BACKUP_DIR"), data_path / "backups")
    port = env("PORT") or "47840"
    url = env("HEALTH_URL") or f"http://127.0.0.1:{port}/health"
    token_file = _path(env("TOKEN_FILE"), data_path / "token")
    offsite = env("OFFSITE_DIR") or None
    if offsite:
        offsite = str(Path(offsite).expanduser())
    checks: dict = {}
    problems: list[str] = []

    headers = {}
    try:
        with open(token_file, encoding="utf-8") as fh:
            tok = fh.read().strip()
        if tok:
            headers["Authorization"] = "Bearer " + tok
    except OSError:
        pass

    body = None
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            checks["http_status"] = resp.status
            body = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        checks["http_status"] = e.code
        problems.append(f"health endpoint returned HTTP {e.code}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"health endpoint unreachable: {type(e).__name__}")
        # The server refuses to start when its database file is missing in a used folder
        # (the .initialized marker). Say so, instead of only "unreachable".
        db = str(data_path / existing_db_name(data_path))
        if os.path.exists(os.path.join(data, ".initialized")) and (
            not os.path.exists(db) or os.path.getsize(db) == 0
        ):
            problems.append("the memory database file is missing or empty")
    if isinstance(body, dict):
        checks["ok"] = body.get("ok")
        if body.get("ok") is not True:
            problems.append("health ok is not true")
        if "database_present" in body:
            checks["database_present"] = body["database_present"]
            if body["database_present"] is False:
                problems.append("the memory database file is missing (database_present is false)")
        if "embeddings_enabled" in body:
            checks["embeddings_enabled"] = body["embeddings_enabled"]
            if body["embeddings_enabled"] is False:
                problems.append("embeddings_enabled is false")
        limit = finite_float("RECALLKEEPER_ALERT_REVIEW_BACKLOG", None, problems)
        if limit is not None:
            n = backlog_of(body)
            if n is not None:
                checks["review_backlog"] = n
                if n > limit:
                    problems.append(f"review backlog {n} above {limit:g}")
    elif body is not None:
        problems.append("health response is not a JSON object")

    if env("OFFSITE_REQUIRED") == "1" and not offsite:
        problems.append("RECALLKEEPER_OFFSITE_REQUIRED=1 but RECALLKEEPER_OFFSITE_DIR is not set")
    targets = [("local_backup_age_h", backup_dir, "local backup")]
    if offsite:
        targets.append(("offsite_backup_age_h", os.path.join(offsite, "db"), "off-device backup"))
    for key, directory, label in targets:
        found = newest(directory, BACKUP_GLOBS)
        if found is None:
            checks[key] = None
            problems.append(f"no {label} found")
            continue
        age, path = found
        checks[key] = round(age, 2)
        if age < 0:
            problems.append(f"newest {label} has a modification time in the future")
        elif age > MAX_AGE_H:
            problems.append(f"newest {label} is {age:.1f} h old (limit {MAX_AGE_H})")
        why = bad_db_file(path)
        if why:
            problems.append(f"newest {label} {why}")

    min_free = finite_float("RECALLKEEPER_MIN_FREE_MB", "500", problems)
    if min_free is not None:
        for key, d in [("free_mb", data)] + ([("offsite_free_mb", offsite)] if offsite else []):
            try:
                free_mb = shutil.disk_usage(d).free / (1024 * 1024)
            except OSError as e:
                problems.append(f"disk check failed for {key}: {type(e).__name__}")
                continue
            checks[key] = round(free_mb)
            if free_mb < min_free:
                problems.append(f"free disk {free_mb:.0f} MB below {min_free:.0f} MB ({key})")

    print(json.dumps({"ok": not problems, "checks": checks, "problems": problems}))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
