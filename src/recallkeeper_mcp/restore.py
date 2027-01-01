"""Restore the database from a backup file. Safe, reversible and boring.

Commands (wired in cli.py):

    recallkeeper restore --list [--dir D]   list candidate backups, newest first
    recallkeeper restore FILE               dry run: stage and check FILE, print counts
    recallkeeper restore FILE --yes         replace the live database with FILE

Rules:

- FILE is never opened in place. It is copied byte for byte to a 0600 staging
  file in the data dir, and every check runs on that copy. The staged copy is
  switched to journal_mode=DELETE, so the file put in place does not depend on
  any -wal file.
- --yes refuses (exit 2) unless the exclusive restore lock is free (no
  MemoryStore has the database open, see dblock.py) and nothing listens on the
  configured host and port. It also refuses FILE when FILE is the live database
  or has a sibling FILE-wal or FILE-journal (an unclean copy).
- Nothing is deleted. A clean copy of the current database goes to
  <data dir>/backups/pre-restore-<stamp>.db, and the current .db, -wal, -shm and
  -journal files are moved to <data dir>/pre-restore-<stamp>/.
- If anything fails after the move, the original files are moved back and the
  exact manual recovery steps are printed.
- Output holds counts and paths only, never memory content.

Exit codes: 0 success, 1 bad backup or failed restore (rolled back), 2 refused.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import socket
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from recallkeeper_mcp import dblock
from recallkeeper_mcp.config import BACKUP_GLOBS, Settings
from recallkeeper_mcp.migrations import MIGRATIONS

EXIT_OK = 0
EXIT_BAD = 1
EXIT_REFUSED = 2

# pre-rollback copies are the only copy of data that a schema rollback removes (R3-d1).
BACKUP_PATTERNS = (*BACKUP_GLOBS, "pre-migration-*.db", "pre-restore-*.db", "pre-rollback-*.db")
STAGING_PREFIX = "restore-staging-"
SIDECARS = ("-wal", "-shm", "-journal")
STOP_HINT = (
    "systemctl --user stop recallkeeper-mcp.service recallkeeper-audit.timer "
    "recallkeeper-ingest.timer recallkeeper-backup.timer"
)
START_HINT = (
    "systemctl --user start recallkeeper-mcp.service recallkeeper-audit.timer "
    "recallkeeper-ingest.timer recallkeeper-backup.timer"
)
_STAMP_RE = re.compile(r"(\d{8}T\d{6}Z)")


class BadBackupError(Exception):
    """FILE cannot be used: unreadable, corrupt, no memories table or schema too new."""


@dataclass(frozen=True)
class DbSummary:
    schema_version: int
    active: int
    total: int

    def describe(self) -> str:
        return (
            f"schema version {self.schema_version}, "
            f"{self.active} active memories, {self.total} total memories"
        )


@dataclass(frozen=True)
class BackupEntry:
    path: Path
    size: int
    mtime: float
    schema_version: int | None
    unclean: bool
    sort_key: float


def max_known_version() -> int:
    """The highest schema version this code can run."""
    return max(version for version, *_rest in MIGRATIONS)


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _q(path: Path | str) -> str:
    return shlex.quote(str(path))


def _sidecar(path: Path, suffix: str) -> Path:
    return Path(str(path) + suffix)


def _say_err(msg: str, out: TextIO, err: TextIO) -> None:
    """Flush stdout first so messages keep their order on a terminal."""
    out.flush()
    print(msg, file=err)


# ---------------------------------------------------------------- read-only access


def _open_ro(path: Path, *, immutable: bool) -> sqlite3.Connection:
    """Open read-only. `immutable` reads only the main file and creates no -wal or -shm."""
    uri = Path(path).absolute().as_uri() + "?mode=ro"
    if immutable:
        uri += "&immutable=1"
    return sqlite3.connect(uri, uri=True)


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _schema_version(conn: sqlite3.Connection, tables: set[str]) -> int:
    if "schema_migrations" not in tables:
        return 0
    return int(conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()[0])


def summarize(conn: sqlite3.Connection) -> DbSummary:
    """Counts only. Active means not forgotten and not superseded."""
    tables = _tables(conn)
    if "memories" not in tables:
        raise BadBackupError("it has no memories table")
    cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
    total = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
    conds = [f"{col} IS NULL" for col in ("forgotten_at", "superseded_by") if col in cols]
    if conds:
        active = int(
            conn.execute("SELECT COUNT(*) FROM memories WHERE " + " AND ".join(conds)).fetchone()[0]
        )
    else:
        active = total
    return DbSummary(_schema_version(conn, tables), active, total)


def _current_summary(db: Path) -> DbSummary | None | str:
    """Summary of the live database, read-only. None when it does not exist."""
    if not db.exists():
        return None
    # Without a -wal or -journal the main file is complete: read it as immutable so nothing
    # is created. With either sidecar, a normal read-only open lets SQLite see/recover it.
    immutable = not _sidecar(db, "-wal").exists() and not _sidecar(db, "-journal").exists()
    try:
        conn = _open_ro(db, immutable=immutable)
        try:
            return summarize(conn)
        finally:
            conn.close()
    except (sqlite3.Error, BadBackupError) as exc:
        return f"unreadable ({exc})"


def _describe_current(current: DbSummary | None | str) -> str:
    if current is None:
        return "none (no database file)"
    if isinstance(current, str):
        return current
    return current.describe()


# ---------------------------------------------------------------- listing


def list_backups(directory: Path) -> list[BackupEntry]:
    """Candidate backups in `directory`, newest first (UTC stamp in the name, else mtime)."""
    found: dict[Path, None] = {}
    for pattern in BACKUP_PATTERNS:
        for path in directory.glob(pattern):
            if path.is_file():
                found[path] = None
    entries = []
    for path in found:
        st = path.stat()
        version: int | None
        try:
            conn = _open_ro(path, immutable=True)
            try:
                version = _schema_version(conn, _tables(conn))
            finally:
                conn.close()
        except sqlite3.Error:
            version = None
        key = st.st_mtime
        match = _STAMP_RE.search(path.name)
        if match:
            try:
                key = (
                    datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ")
                    .replace(tzinfo=timezone.utc)
                    .timestamp()
                )
            except ValueError:
                pass
        unclean = any(_sidecar(path, s).exists() for s in ("-wal", "-journal"))
        entries.append(BackupEntry(path, st.st_size, st.st_mtime, version, unclean, key))
    entries.sort(key=lambda e: (e.sort_key, e.mtime, e.path.name), reverse=True)
    return entries


def run_list(settings: Settings, directory: Path | None, out: TextIO, err: TextIO) -> int:
    directory = (directory or settings.data_dir / "backups").expanduser()
    if not directory.is_dir():
        _say_err(f"Refused: not a directory: {directory}", out, err)
        return EXIT_REFUSED
    entries = list_backups(directory)
    known = max_known_version()
    if not entries:
        print(f"No backups found in {directory}", file=out)
        print(f"Patterns: {', '.join(BACKUP_PATTERNS)}", file=out)
        return EXIT_OK
    print(f"Backups in {directory} (newest first):", file=out)
    width = max(len(e.path.name) for e in entries)
    print(f"{'NAME':<{width}}  {'SIZE (BYTES)':>12}  {'MODIFIED (UTC)':<20}  SCHEMA", file=out)
    for e in entries:
        mtime = datetime.fromtimestamp(e.mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if e.schema_version is None:
            version = "unreadable"
        else:
            version = f"v{e.schema_version}"
            if e.schema_version > known:
                version += " (too new)"
        note = "  unclean copy (has -wal or -journal)" if e.unclean else ""
        print(f"{e.path.name:<{width}}  {e.size:>12}  {mtime:<20}  {version}{note}", file=out)
    print(f"This code knows schema versions up to v{known}.", file=out)
    return EXIT_OK


# ---------------------------------------------------------------- staging and checks


def _fsync_file(path: Path) -> None:
    flags = os.O_RDWR if os.name == "nt" else os.O_RDONLY
    fd = os.open(str(path), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _remove_staging(staging: Path) -> None:
    """Remove the staging file and any SQLite sidecar of it. All of them are ours."""
    for path in (staging, *(_sidecar(staging, s) for s in SIDECARS)):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def _stage(source: Path, data_dir: Path) -> Path:
    """Copy `source` byte for byte to a new 0600 staging file inside the data dir."""
    fd, name = tempfile.mkstemp(prefix=STAGING_PREFIX, suffix=".db", dir=str(data_dir))
    staging = Path(name)
    try:
        with os.fdopen(fd, "wb") as dst, source.open("rb") as src:
            shutil.copyfileobj(src, dst, 1 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        os.chmod(staging, 0o600)
    except BaseException:
        _remove_staging(staging)
        raise
    return staging


def _check_ro(path: Path) -> DbSummary:
    """integrity_check plus counts on a DELETE-mode file, read-only."""
    try:
        conn = _open_ro(path, immutable=False)
        try:
            rows = conn.execute("PRAGMA integrity_check").fetchall()
            if rows != [("ok",)]:
                raise BadBackupError(f"integrity_check failed ({len(rows)} problem(s) reported)")
            return summarize(conn)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise BadBackupError(f"it is not a readable SQLite database ({exc})") from None


def verify_staged(staging: Path) -> DbSummary:
    """Make the staged copy self-contained (journal_mode=DELETE), then check it."""
    try:
        conn = sqlite3.connect(str(staging))
        try:
            mode = conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise BadBackupError(f"it is not a readable SQLite database ({exc})") from None
    if str(mode).lower() != "delete":
        raise BadBackupError(f"could not switch the staged copy to journal_mode=DELETE (got {mode})")
    summary = _check_ro(staging)
    known = max_known_version()
    if summary.schema_version > known:
        raise BadBackupError(
            f"its schema version v{summary.schema_version} is newer than this code knows "
            f"(v{known}). Upgrade recallkeeper-mcp before restoring it."
        )
    return summary


def _verify_installed(db: Path, expected: DbSummary) -> None:
    """Read-only check of the file now at the live path."""
    summary = _check_ro(db)
    if summary != expected:
        raise BadBackupError(
            f"the installed file does not match the checked copy "
            f"({summary.describe()} versus {expected.describe()})"
        )


def _file_problem(source: Path, db: Path) -> str | None:
    """Reasons to refuse FILE itself (exit 2)."""
    same = os.path.realpath(source) == os.path.realpath(db)
    if not same and db.exists():
        try:
            same = os.path.samefile(source, db)
        except OSError:
            same = False
    if same:
        return (
            f"{source} is the live database. Restore from a backup file, "
            f"for example one listed by 'recallkeeper restore --list'."
        )
    candidates = [source]
    resolved = Path(os.path.realpath(source))
    if resolved != source:
        candidates.append(resolved)
    for candidate in candidates:
        for suffix in ("-wal", "-journal"):
            side = _sidecar(candidate, suffix)
            if os.path.lexists(side):
                return (
                    f"{source} has a sibling {side.name}, so it is an unclean copy of a database "
                    f"that was in use. Its newest writes may be only in that file. Make a clean "
                    f"copy with scripts/backup.sh (or the sqlite3 backup API) and restore that."
                )
    return None


def _port_problem(host: str, port: int, timeout_s: float = 5.0) -> str | None:
    """None when a TCP connect to host:port is refused (nothing listens). Port only in messages."""
    # Windows loopback RST can take slightly over 2 seconds before raising ConnectionRefusedError.
    target = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1", "[::]": "::1"}.get(host, host)
    if target.startswith("[") and target.endswith("]"):
        target = target[1:-1]
    try:
        with socket.create_connection((target, port), timeout=timeout_s):
            return f"something is listening on the configured port {port}"
    except ConnectionRefusedError:
        return None
    except OSError as exc:
        return (
            f"could not confirm that the configured port {port} is free "
            f"({exc.__class__.__name__})"
        )


def _lock_free(db: Path) -> bool:
    """Probe the restore lock without creating it. Used by the dry run only."""
    if not dblock.lock_path(db).exists():
        return True
    lock = dblock.try_exclusive(db)
    if lock is None:
        return False
    lock.release()
    return True


def _leftover_staging(data_dir: Path, out: TextIO) -> None:
    for path in sorted(data_dir.glob(STAGING_PREFIX + "*.db")):
        print(
            f"Note: {path} is a staging copy left by an interrupted restore run. "
            f"It is a copy of a backup and is safe to delete.",
            file=out,
        )


def _unique_targets(data_dir: Path, stamp: str) -> tuple[Path, Path]:
    for n in range(1, 100):
        tag = stamp if n == 1 else f"{stamp}-{n}"
        aside = data_dir / f"pre-restore-{tag}"
        copy = data_dir / "backups" / f"pre-restore-{tag}.db"
        if not os.path.lexists(aside) and not os.path.lexists(copy):
            return aside, copy
    raise RuntimeError(f"no free pre-restore name for stamp {stamp}")


def _pre_restore_copy(db: Path, dest: Path) -> str:
    """Copy the live database with the sqlite3 backup API. Returns the integrity result."""
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    try:
        immutable = not _sidecar(db, "-wal").exists() and not _sidecar(db, "-journal").exists()
        src = _open_ro(db, immutable=immutable)
        try:
            dst = sqlite3.connect(str(dest))
            try:
                src.backup(dst)
                dst.execute("PRAGMA journal_mode=DELETE").fetchall()
            finally:
                dst.close()
        finally:
            src.close()
        os.chmod(dest, 0o600)
        _fsync_file(dest)
        _fsync_dir(dest.parent)
    except BaseException:
        # Only files this function created.
        for path in (dest, *(_sidecar(dest, s) for s in SIDECARS)):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        raise
    try:
        conn = _open_ro(dest, immutable=False)
        try:
            rows = conn.execute("PRAGMA integrity_check").fetchall()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return f"integrity_check could not run ({exc})"
    return "integrity ok" if rows == [("ok",)] else f"integrity_check reported {len(rows)} problem(s)"


# ---------------------------------------------------------------- dry run and restore


def _print_comparison(
    source: Path, staged: DbSummary, db: Path, current: DbSummary | None | str, out: TextIO
) -> None:
    print(f"Backup file: {source} ({source.stat().st_size} bytes)", file=out)
    print("  integrity_check: ok", file=out)
    print(f"  backup:  {staged.describe()}", file=out)
    print(f"Live database: {db}", file=out)
    print(f"  current: {_describe_current(current)}", file=out)
    if isinstance(current, DbSummary):
        print(
            f"  change if restored: active {staged.active - current.active:+d}, "
            f"total {staged.total - current.total:+d}",
            file=out,
        )
    known = max_known_version()
    if staged.schema_version < known:
        print(
            f"  The service will apply migrations v{staged.schema_version + 1} to v{known} "
            f"on its next start (it writes a pre-migration copy first).",
            file=out,
        )


def run_restore(
    settings: Settings, file: str | Path, *, yes: bool, out: TextIO, err: TextIO
) -> int:
    source = Path(file).expanduser().absolute()
    data_dir = settings.data_dir.expanduser().absolute()
    db = data_dir / settings.db_path.name

    problem = _file_problem(source, db)
    if problem:
        _say_err(f"Refused: {problem}", out, err)
        return EXIT_REFUSED
    if not source.is_file():
        _say_err(f"Bad backup: {source} does not exist or is not a regular file.", out, err)
        return EXIT_BAD

    data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not yes:
        return _dry_run(settings, source, data_dir, db, out, err)

    lock = dblock.try_exclusive(db)
    if lock is None:
        _say_err(
            f"Refused: another process has {db} open (the recallkeeper-mcp service, or an "
            f"audit or ingest job). Stop them first:\n  {STOP_HINT}",
            out,
            err,
        )
        return EXIT_REFUSED
    try:
        port_problem = _port_problem(settings.host, settings.port)
        if port_problem:
            _say_err(
                f"Refused: {port_problem}. The recallkeeper-mcp service may still be running. "
                f"Stop it first:\n  {STOP_HINT}",
                out,
                err,
            )
            return EXIT_REFUSED
        return _restore_locked(source, data_dir, db, out, err)
    finally:
        lock.release()


def _dry_run(
    settings: Settings, source: Path, data_dir: Path, db: Path, out: TextIO, err: TextIO
) -> int:
    print("DRY RUN: nothing will be changed. Add --yes to restore.", file=out)
    try:
        staging = _stage(source, data_dir)
    except OSError as exc:
        _say_err(f"Bad backup: cannot copy {source} ({exc.__class__.__name__}: {exc.strerror}).", out, err)
        return EXIT_BAD
    try:
        try:
            staged = verify_staged(staging)
        except BadBackupError as exc:
            _say_err(f"Bad backup: {source}: {exc}", out, err)
            return EXIT_BAD
        _print_comparison(source, staged, db, _current_summary(db), out)
    finally:
        _remove_staging(staging)
    blockers = []
    if not _lock_free(db):
        blockers.append(f"another process has {db} open")
    port_problem = _port_problem(settings.host, settings.port)
    if port_problem:
        blockers.append(port_problem)
    if blockers:
        print(f"--yes would be refused now: {'; '.join(blockers)}. Stop first:\n  {STOP_HINT}", file=out)
    else:
        print("Service check: the database is not open and the port is free.", file=out)
    _leftover_staging(data_dir, out)
    return EXIT_OK


def _restore_locked(source: Path, data_dir: Path, db: Path, out: TextIO, err: TextIO) -> int:
    """Runs with the exclusive lock held and the port checked."""
    try:
        staging = _stage(source, data_dir)
    except OSError as exc:
        _say_err(f"Bad backup: cannot copy {source} ({exc.__class__.__name__}: {exc.strerror}).", out, err)
        return EXIT_BAD
    try:
        staged = verify_staged(staging)
    except BadBackupError as exc:
        _remove_staging(staging)
        _say_err(f"Bad backup: {source}: {exc}. Nothing was changed.", out, err)
        return EXIT_BAD
    except BaseException:
        _remove_staging(staging)
        raise

    current = _current_summary(db)
    _print_comparison(source, staged, db, current, out)
    aside, copy = _unique_targets(data_dir, _stamp())

    # Clean copy of the current database. When the current file cannot be read, the raw
    # files moved aside below are the only copy, which is still enough to undo the restore.
    copy_note: str | None = None
    if isinstance(current, DbSummary):
        try:
            copy_note = _pre_restore_copy(db, copy)
        except BaseException as exc:
            _remove_staging(staging)
            _say_err(
                f"Failed: could not write the pre-restore copy {copy} "
                f"({exc.__class__.__name__}: {exc}). Nothing was changed.",
                out,
                err,
            )
            return EXIT_BAD
        print(f"Pre-restore copy: {copy} ({copy_note})", file=out)
    elif isinstance(current, str):
        print(
            f"Warning: the current database is {current}; no pre-restore copy was made. "
            f"The raw files are kept in {aside}.",
            file=out,
        )

    names = [db.name + suffix for suffix in ("", *SIDECARS)]
    to_move = [name for name in names if os.path.lexists(data_dir / name)]
    moved: list[str] = []
    placed = False
    aside_created = False
    try:
        if to_move:
            os.mkdir(aside, 0o700)
            aside_created = True
            os.chmod(aside, 0o700)
            for name in to_move:
                os.rename(data_dir / name, aside / name)
                moved.append(name)
            _fsync_dir(aside)
            _fsync_dir(data_dir)
        os.replace(staging, db)
        placed = True
        _fsync_file(db)
        _fsync_dir(data_dir)
        _verify_installed(db, staged)
    except BaseException as exc:
        out.flush()
        _rollback(
            exc, staging, db, data_dir, aside, aside_created, moved, placed,
            copy if copy_note else None, err,
        )
        return EXIT_BAD

    print(f"Restored {db} from {source}.", file=out)
    print(f"  now:      {staged.describe()}", file=out)
    print(f"  previous: {_describe_current(current)}", file=out)
    if moved:
        print(f"Original files moved aside to {aside}: {', '.join(moved)}", file=out)
    else:
        print("There was no previous database file to move aside.", file=out)
    _leftover_staging(data_dir, out)
    print(f"Start the service again:\n  {START_HINT}", file=out)
    return EXIT_OK


def _rollback(
    exc: BaseException,
    staging: Path,
    db: Path,
    data_dir: Path,
    aside: Path,
    aside_created: bool,
    moved: list[str],
    placed: bool,
    copy: Path | None,
    err: TextIO,
) -> None:
    """Undo a failed restore: put the original files back. Prints the exact manual steps."""
    print(f"RESTORE FAILED while swapping files: {exc.__class__.__name__}: {exc}", file=err)
    problems: list[str] = []
    if placed:
        # The file at the live path is our restored copy. Move it back to the staging
        # name, so the cleanup below removes only a file this command created.
        try:
            os.rename(db, staging)
        except OSError as e:
            problems.append(f"could not move the restored file away from {db} ({e.strerror})")
    for name in reversed(moved):
        src, dst = aside / name, data_dir / name
        if os.path.lexists(dst):
            problems.append(f"{dst} exists, so {src} was not moved back")
            continue
        try:
            os.rename(src, dst)
        except OSError as e:
            problems.append(f"could not move {src} back ({e.strerror})")
    for d in (data_dir, aside) if aside_created else (data_dir,):
        try:
            _fsync_dir(d)
        except OSError:
            pass
    left = [name for name in moved if os.path.lexists(aside / name)]
    if aside_created and not left:
        try:
            os.rmdir(aside)  # created by this run and now empty
        except OSError:
            pass
    _remove_staging(staging)  # our copy only, never the live path

    if not problems and not left:
        print(f"Rolled back: the original files are back in {data_dir}. The live database is unchanged.", file=err)
        print("Manual recovery: none needed. Every original file is back at its own path.", file=err)
    else:
        print("AUTOMATIC ROLLBACK DID NOT FINISH: " + "; ".join(problems), file=err)
        print("Manual recovery, with the service stopped, in this order:", file=err)
        print(f"  {STOP_HINT}", file=err)
        if os.path.lexists(db) and db.name in left:
            print(f"  mv -- {_q(db)} {_q(data_dir / ('restore-failed-' + _stamp() + '.db'))}", file=err)
        for name in left:
            print(f"  mv -- {_q(aside / name)} {_q(data_dir / name)}", file=err)
        print(f"  ls -l {_q(data_dir)}", file=err)
    if copy is not None:
        print(f"A clean copy of the original database is also kept at {copy}.", file=err)


def main_restore(args: object, settings: Settings) -> int:
    """Entry point for `recallkeeper restore` (argparse namespace from cli.py)."""
    out, err = sys.stdout, sys.stderr
    file = getattr(args, "file", None)
    if getattr(args, "list", False):
        if file:
            _say_err("Refused: use either --list or FILE, not both.", out, err)
            return EXIT_REFUSED
        if getattr(args, "yes", False):
            _say_err("Refused: --yes does not apply to --list.", out, err)
            return EXIT_REFUSED
        directory = Path(args.dir) if getattr(args, "dir", None) else None  # type: ignore[attr-defined]
        return run_list(settings, directory, out, err)
    if getattr(args, "dir", None):
        _say_err("Refused: --dir works only with --list.", out, err)
        return EXIT_REFUSED
    if not file:
        _say_err("Refused: give a backup FILE, or --list to see the candidates.", out, err)
        return EXIT_REFUSED
    return run_restore(settings, file, yes=bool(getattr(args, "yes", False)), out=out, err=err)
