"""Advisory file lock that guards a database against a restore.

Every MemoryStore holds a shared lock on `<db path>.lock` while it is open.
A restore command takes the exclusive lock with `try_exclusive`. It gets the
lock only when no store has the database open.
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator
from typing import Any

# Windows has no fcntl. Its advisory locking is msvcrt.locking, which locks a byte range
# instead of the whole file, so this module keeps the same API over two backends. Everything
# in the codebase uses acquire_shared/release/try_exclusive and never touches a backend.
IS_WINDOWS = sys.platform == "win32"

if not IS_WINDOWS:
    import fcntl

# Lock modes as opaque tokens; only the backend helpers below interpret them.
_SHARED = "shared"
_EXCLUSIVE = "exclusive"


class RestoreInProgressError(RuntimeError):
    """The database is locked exclusively (a restore is in progress)."""


def lock_path(db_path: Path) -> Path:
    return Path(str(db_path) + ".lock")


def migrate_lock_path(db_path: Path) -> Path:
    return Path(str(db_path) + ".migrate.lock")


def _same_file(fd: int, path: Path) -> bool:
    """True if `path` still names the file `fd` has open (the lock file was not replaced)."""
    try:
        st_fd = os.fstat(fd)
        st_path = os.stat(str(path))
    except OSError:
        return False
    return (st_fd.st_dev, st_fd.st_ino) == (st_path.st_dev, st_path.st_ino)


def _open(path: Path) -> int:
    return os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)


def _msvcrt() -> Any:
    """The Windows locking module, looked up at call time.

    Importing it at module scope would make the Windows branch impossible to exercise on a
    POSIX host; looking it up here also keeps the import off the POSIX path entirely.
    """
    import importlib

    return importlib.import_module("msvcrt")


def _try_lock(fd: int, op: str) -> bool:
    """Attempt a non-blocking lock. True when taken, False when another holder has it."""
    if IS_WINDOWS:  # pragma: no cover - exercised by the Windows simulation test
        lock_mod = _msvcrt()
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            lock_mod.locking(fd, lock_mod.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    flag = fcntl.LOCK_SH if op == _SHARED else fcntl.LOCK_EX
    try:
        fcntl.flock(fd, flag | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _unlock(fd: int) -> None:
    """Release a lock held by this descriptor (Windows only; close releases it on POSIX)."""
    if not IS_WINDOWS:  # pragma: no cover - POSIX path returns here
        return
    lock_mod = _msvcrt()
    try:  # pragma: no cover - Windows-only
        os.lseek(fd, 0, os.SEEK_SET)
        lock_mod.locking(fd, lock_mod.LK_UNLCK, 1)
    except OSError:  # pragma: no cover
        pass


def _lock(path: Path, op: str, timeout_s: float, poll_s: float = 0.1) -> int | None:
    """Lock `path` without blocking, polling until the deadline. Returns the fd, or None on
    timeout. After each lock the fd is checked against the path, and the attempt is repeated
    if the lock file was replaced meanwhile. Never deletes the file."""
    deadline = time.monotonic() + timeout_s
    while True:
        fd = _open(path)
        try:
            if not _try_lock(fd, op):
                os.close(fd)
                if time.monotonic() >= deadline:
                    return None
                time.sleep(poll_s)
                continue
        except BaseException:
            os.close(fd)
            raise
        if _same_file(fd, path):
            return fd
        _unlock(fd)
        os.close(fd)  # lock file was replaced under us: lock the new one
        if time.monotonic() >= deadline:
            return None


def acquire_shared(db_path: Path, timeout_s: float = 30.0, poll_s: float = 0.1) -> int:
    """Take a shared lock, retrying up to `timeout_s`. Returns the file descriptor."""
    fd = _lock(lock_path(db_path), _SHARED, timeout_s, poll_s)
    if fd is None:
        raise RestoreInProgressError(
            f"Database {db_path} is locked exclusively: restore in progress. "
            f"Waited {timeout_s:.0f} s."
        )
    return fd


def release(fd: int) -> None:
    """Drop a lock by closing the descriptor. On POSIX there is no LOCK_UN: after a fork, an
    unlock would release the parent's lock too, because the open file description is shared.
    Windows locks a byte range, so it must be unlocked before the descriptor closes."""
    _unlock(fd)
    os.close(fd)


class ExclusiveLock:
    """Handle for an exclusive lock. Use `release()` or a with block."""

    def __init__(self, fd: int) -> None:
        self._fd: int | None = fd

    def release(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            release(fd)

    def __enter__(self) -> "ExclusiveLock":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def try_exclusive(db_path: Path) -> ExclusiveLock | None:
    """Take the exclusive lock without waiting. Returns None if any store holds the DB."""
    path = lock_path(db_path)
    for _ in range(2):  # one retry if the lock file was replaced under us
        fd = _open(path)
        try:
            if not _try_lock(fd, _EXCLUSIVE):
                os.close(fd)
                return None
        except BaseException:
            os.close(fd)
            raise
        if _same_file(fd, path):
            return ExclusiveLock(fd)
        _unlock(fd)
        os.close(fd)
    return None


@contextmanager
def migrate_lock(db_path: Path, timeout_s: float = 120.0) -> Iterator[None]:
    """Exclusive lock that serializes schema migrations across processes."""
    fd = _lock(migrate_lock_path(db_path), _EXCLUSIVE, timeout_s, 0.05)
    if fd is None:
        raise RuntimeError(
            f"Timed out after {timeout_s:.0f} s waiting for another process to finish "
            f"migrating {db_path}"
        )
    try:
        yield
    finally:
        release(fd)
