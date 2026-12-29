"""Advisory file lock that guards a database against a restore.

Every MemoryStore holds a shared lock on `<db path>.lock` while it is open.
A restore command takes the exclusive lock with `try_exclusive`. It gets the
lock only when no store has the database open.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator
from typing import Any

# Windows has no fcntl, and msvcrt.locking only supports exclusive byte-range locks.
# This module uses Win32 CreateFileW (with FILE_SHARE_DELETE) + LockFileEx so multiple
# Windows stdio/HTTP processes can share one database while restore takes an exclusive lock.
IS_WINDOWS = sys.platform == "win32"

fcntl: Any = None
if not IS_WINDOWS:
    import fcntl as _fcntl

    fcntl = _fcntl

# Win32 constants for CreateFileW and LockFileEx.
_WIN_GENERIC_RW = 0xC0000000
_WIN_FILE_SHARE_ALL = 0x00000007  # READ | WRITE | DELETE
_WIN_OPEN_ALWAYS = 4
_WIN_FILE_ATTRIBUTE_NORMAL = 0x80
_WIN_LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
_WIN_LOCKFILE_EXCLUSIVE_LOCK = 0x00000002
_WIN_ERROR_LOCK_VIOLATION = 33


class _OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", ctypes.c_uint32),
        ("OffsetHigh", ctypes.c_uint32),
        ("hEvent", ctypes.c_void_p),
    ]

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


def _msvcrt() -> Any:
    """The Windows CRT module, looked up at call time."""
    import importlib

    return importlib.import_module("msvcrt")


def _win_kernel32() -> Any:
    """Load kernel32 with explicit argtypes/restype for 32- and 64-bit Windows ABI safety."""
    win_dll = getattr(ctypes, "WinDLL")
    kernel32 = win_dll("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    kernel32.LockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_OVERLAPPED),
    ]
    kernel32.LockFileEx.restype = ctypes.c_int
    kernel32.UnlockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_OVERLAPPED),
    ]
    kernel32.UnlockFileEx.restype = ctypes.c_int
    return kernel32


def _win_error(err: int, filename: str | None = None) -> OSError:
    """Build an OSError from a Win32 error code without misinterpreting it as POSIX errno."""
    win_error = getattr(ctypes, "WinError", None)
    if win_error is not None:
        exc: OSError = win_error(err)
        if filename is not None:
            exc.filename = filename
        return exc
    format_error = getattr(ctypes, "FormatError", None)
    msg = str(format_error(err)) if format_error is not None else f"Win32 error {err}"
    return OSError(None, msg, filename) if filename is not None else OSError(None, msg)


def _win_open(path: Path) -> int:
    kernel32 = _win_kernel32()
    handle = kernel32.CreateFileW(
        str(path),
        _WIN_GENERIC_RW,
        _WIN_FILE_SHARE_ALL,
        None,
        _WIN_OPEN_ALWAYS,
        _WIN_FILE_ATTRIBUTE_NORMAL,
        None,
    )
    invalid = ctypes.c_void_p(-1).value
    if handle is None or handle == invalid:
        err = int(getattr(ctypes, "get_last_error")())
        if err:
            raise _win_error(err, str(path))
        raise OSError("CreateFileW failed", str(path))
    try:
        return int(_msvcrt().open_osfhandle(handle, os.O_RDWR))
    except BaseException:
        kernel32.CloseHandle(ctypes.c_void_p(handle))
        raise


def _win_lock(fd: int, *, exclusive: bool) -> bool:
    handle = _msvcrt().get_osfhandle(fd)
    flags = _WIN_LOCKFILE_FAIL_IMMEDIATELY | (_WIN_LOCKFILE_EXCLUSIVE_LOCK if exclusive else 0)
    overlapped = _OVERLAPPED()
    ok = _win_kernel32().LockFileEx(
        ctypes.c_void_p(handle), flags, 0, 1, 0, ctypes.byref(overlapped)
    )
    if ok:
        return True
    err = int(getattr(ctypes, "get_last_error")())
    if err == _WIN_ERROR_LOCK_VIOLATION:
        return False
    raise _win_error(err)


def _win_unlock(fd: int) -> None:
    try:
        handle = _msvcrt().get_osfhandle(fd)
        overlapped = _OVERLAPPED()
        _win_kernel32().UnlockFileEx(
            ctypes.c_void_p(handle), 0, 1, 0, ctypes.byref(overlapped)
        )
    except OSError:
        pass


def _open(path: Path) -> int:
    if IS_WINDOWS:
        return _win_open(path)
    return os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)


def _try_lock(fd: int, op: str) -> bool:
    """Attempt a non-blocking lock. True when taken, False when another holder has it."""
    if IS_WINDOWS:
        return _win_lock(fd, exclusive=(op == _EXCLUSIVE))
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
    _win_unlock(fd)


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
