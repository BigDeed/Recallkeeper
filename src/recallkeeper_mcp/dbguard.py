"""The missing-database guard: never start a new empty database in a folder that was used.

A missing database file used to be created again, empty and migrated, by whichever command
opened the store first (the server, or a nightly timer such as ingest-inbox). The bots then
saw an empty memory, and the loss looked like "nothing is stored".

The rule. After the store has opened its database and finished the schema work, it writes a
marker file `<data dir>/.initialized` (atomic write, mode 600, JSON with the first-seen time,
the schema version and the database file name). The marker is written once and then left
alone. When a store is opened later and its database file is missing or has size 0, and the
marker names that file, the store refuses to open (`MissingDatabaseError`), unless the
caller passed allow_create=True (restore, and `recallkeeper migrate --new-database`) or
RECALLKEEPER_ALLOW_NEW_DB is exactly "1". A plain `recallkeeper migrate` refuses too (R3-d1). A folder without the marker is a fresh install and opens as before.

The marker names the database file, so a folder that holds other databases (test folders,
copies) is guarded only for the file the marker names. A marker that cannot be read counts
as naming the file: when in doubt, refuse.

An install that existed before this guard has no marker until its first successful open
after the update, so its protection begins there.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from recallkeeper_mcp.config import env

log = logging.getLogger(__name__)

MARKER_NAME = ".initialized"
ALLOW_NEW_DB_ENV = "RECALLKEEPER_ALLOW_NEW_DB"
MISSING_SENTENCE = (
    "The memory database file is missing, but this folder was used before. Restore a backup "
    "with `recallkeeper restore`, or set RECALLKEEPER_ALLOW_NEW_DB=1 for one start if you really "
    "want a new empty one."
)


class MissingDatabaseError(RuntimeError):
    """The database file is missing or empty, but its folder was used before."""

    def __init__(self) -> None:
        super().__init__(MISSING_SENTENCE)


def marker_path(db_path: Path) -> Path:
    return db_path.parent / MARKER_NAME


def database_missing(db_path: Path) -> bool:
    """True when the file does not exist (a dangling link included) or has size 0, the same
    test as migrations.schema_status."""
    try:
        return db_path.stat().st_size == 0
    except FileNotFoundError:
        return True


def _marker_names(db_path: Path) -> bool:
    """Whether the marker in the database's folder names this database file."""
    path = marker_path(db_path)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("database") == db_path.name
    except (OSError, ValueError, AttributeError):
        return True  # unreadable: refuse rather than start empty


def check_database(db_path: Path, *, allow_create: bool = False) -> None:
    """Raise MissingDatabaseError when the store must not create this database file."""
    if allow_create or str(db_path) == ":memory:" or not database_missing(db_path):
        return
    if (env("ALLOW_NEW_DB") or "") == "1":
        return
    if _marker_names(db_path):
        raise MissingDatabaseError()


def write_marker(db_path: Path, schema_version: int) -> None:
    """Write the marker once (temp file, then rename). An existing marker is left alone. A
    failure is logged and does not stop the store: the marker only adds protection."""
    if str(db_path) == ":memory:":
        return
    path = marker_path(db_path)
    if path.exists():
        return
    body = {
        "first_seen": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "schema_version": schema_version,
        "database": db_path.name,
    }
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(prefix=".initialized-", dir=str(path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(body, fh)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
        if path.exists():  # another process was first
            os.unlink(tmp)
            return
        os.replace(tmp, path)
        tmp = None
    except OSError as exc:
        log.warning("could not write the %s marker (%s)", MARKER_NAME, type(exc).__name__)
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
