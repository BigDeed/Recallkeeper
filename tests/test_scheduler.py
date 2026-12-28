"""The in-process scheduler, and the Windows file-lock backend.

The background jobs (backup, upkeep, audit) used to exist only as systemd timers, so any
deployment that is not systemd Linux — macOS, Windows, a container, a plain `recallkeeper
serve` — got no backups and no maintenance. These tests cover the portable path.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from recallkeeper_mcp import dblock
from recallkeeper_mcp.scheduler import Job, Scheduler

from .test_audit import BowEmbeddings
from recallkeeper_mcp.store import MemoryStore

NOON = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)  # a Wednesday


@pytest.fixture
def store(tmp_path: Path):
    mem = MemoryStore(tmp_path / "s.db", BowEmbeddings(model_name="bow", enabled=True, _model=None))
    yield mem
    mem.close()


# ------------------------------------------------------------------ job timing


def test_a_daily_job_runs_once_after_its_hour() -> None:
    job = Job("x", lambda: None, hour=3)
    assert job.due(datetime(2026, 11, 18, 2, 59, tzinfo=timezone.utc)) is False
    assert job.due(datetime(2026, 11, 18, 3, 0, tzinfo=timezone.utc)) is True
    job.last_run = date(2026, 11, 18)
    assert job.due(datetime(2026, 11, 18, 23, 0, tzinfo=timezone.utc)) is False


def test_a_weekly_job_runs_only_on_its_day() -> None:
    job = Job("x", lambda: None, hour=3, weekday=0)  # Monday
    assert job.due(datetime(2026, 11, 16, 4, 0, tzinfo=timezone.utc)) is True   # Monday
    assert job.due(datetime(2026, 11, 18, 4, 0, tzinfo=timezone.utc)) is False  # Wednesday


# ------------------------------------------------------------------ running


def test_run_due_runs_a_due_job_and_records_it(store: MemoryStore, tmp_path: Path) -> None:
    ran: list[str] = []
    sched = Scheduler(store=store, data_dir=tmp_path, jobs=[Job("probe", lambda: ran.append("y"), hour=3)])
    out = sched.run_due(NOON)
    assert out == {"probe": "ok"}
    assert ran == ["y"]
    # A second tick the same day does nothing.
    assert sched.run_due(NOON) == {}


def test_run_due_skips_jobs_before_their_hour(store: MemoryStore, tmp_path: Path) -> None:
    ran: list[str] = []
    sched = Scheduler(store=store, data_dir=tmp_path, jobs=[Job("probe", lambda: ran.append("y"), hour=23)])
    assert sched.run_due(NOON) == {}
    assert ran == []


def test_one_failing_job_does_not_stop_the_others(store: MemoryStore, tmp_path: Path) -> None:
    ran: list[str] = []

    def boom() -> None:
        raise RuntimeError("nope")

    sched = Scheduler(
        store=store, data_dir=tmp_path,
        jobs=[Job("bad", boom, hour=3), Job("good", lambda: ran.append("y"), hour=3)],
    )
    out = sched.run_due(NOON)
    assert out["bad"].startswith("failed:")
    assert out["good"] == "ok"
    assert ran == ["y"]


def test_a_failed_job_is_not_retried_all_day(store: MemoryStore, tmp_path: Path) -> None:
    calls: list[int] = []

    def boom() -> None:
        calls.append(1)
        raise RuntimeError("nope")

    sched = Scheduler(store=store, data_dir=tmp_path, jobs=[Job("bad", boom, hour=3)])
    sched.run_due(NOON)
    sched.run_due(NOON.replace(hour=13))
    assert len(calls) == 1


def test_start_and_stop_are_idempotent(store: MemoryStore, tmp_path: Path) -> None:
    sched = Scheduler(store=store, data_dir=tmp_path, jobs=[], tick_seconds=0.01)
    sched.start()
    sched.start()
    sched.stop()
    sched.stop()


# ------------------------------------------------------------------ backup job


def test_backup_job_writes_a_readable_copy_and_rotates(store: MemoryStore, tmp_path: Path) -> None:
    mid = store.remember("Something worth backing up", "fact", "juno")
    sched = Scheduler(store=store, data_dir=tmp_path, keep_backups=2)
    dest = Path(sched._run_backup())
    assert dest.exists()

    # The copy holds the memory: it is a real database, not a byte copy of a live WAL file.
    con = sqlite3.connect(dest)
    try:
        assert con.execute("SELECT COUNT(*) FROM memories WHERE id = ?", (mid,)).fetchone()[0] == 1
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        con.close()


def test_backup_job_keeps_only_the_configured_number(store: MemoryStore, tmp_path: Path) -> None:
    bdir = tmp_path / "backups"
    bdir.mkdir()
    for i in range(5):
        (bdir / f"recallkeeper-2026010{i}T000000Z.db").write_bytes(b"old")
    sched = Scheduler(store=store, data_dir=tmp_path, keep_backups=2)
    sched._run_backup()
    assert len(list(bdir.glob("recallkeeper-*.db"))) == 2


def test_scheduler_disabled_returns_none(store: MemoryStore, tmp_path: Path) -> None:
    from recallkeeper_mcp.scheduler import start_scheduler

    assert start_scheduler(store, tmp_path, enabled=False) is None


# ------------------------------------------------------------------ windows locks

WIN = pytest.mark.skipif(sys.platform == "win32", reason="simulates the non-Windows host")


@WIN
def test_windows_lock_backend_works_without_fcntl(tmp_path: Path, monkeypatch) -> None:
    """On Windows there is no fcntl; LockFileEx supports concurrent shared and exclusive locks."""
    # Model per-file shared reader counts and exclusive owner (keyed by file identity), plus
    # tracking which descriptors hold which mode.
    files: dict[tuple[int, int], dict[str, object]] = {}
    fd_locks: dict[int, tuple[tuple[int, int], bool]] = {}

    def _state(key: tuple[int, int]) -> dict[str, object]:
        return files.setdefault(key, {"readers": 0, "writer": False})

    def _win_open(path: Path) -> int:
        return os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)

    def _win_lock(fd: int, *, exclusive: bool) -> bool:
        st = os.fstat(fd)
        key = (st.st_dev, st.st_ino)
        state = _state(key)
        readers = int(state["readers"])  # type: ignore[arg-type]
        writer = bool(state["writer"])
        if exclusive:
            if writer or readers > 0:
                return False
            state["writer"] = True
        else:
            if writer:
                return False
            state["readers"] = readers + 1
        fd_locks[fd] = (key, exclusive)
        return True

    def _win_unlock(fd: int) -> None:
        info = fd_locks.pop(fd, None)
        if info is None:
            return
        key, exclusive = info
        state = _state(key)
        if exclusive:
            state["writer"] = False
        else:
            state["readers"] = max(0, int(state["readers"]) - 1)  # type: ignore[arg-type]

    monkeypatch.setattr(dblock, "IS_WINDOWS", True)
    monkeypatch.setattr(dblock, "_win_open", _win_open)
    monkeypatch.setattr(dblock, "_win_lock", _win_lock)
    monkeypatch.setattr(dblock, "_win_unlock", _win_unlock)

    db = tmp_path / "x.db"
    # Two concurrent shared locks succeed together while blocking exclusive.
    fd1 = dblock.acquire_shared(db)
    fd2 = dblock.acquire_shared(db)
    assert dblock.try_exclusive(db) is None
    dblock.release(fd1)
    assert dblock.try_exclusive(db) is None
    dblock.release(fd2)
    assert fd_locks == {}

    # Exclusive lock blocks both shared and a second exclusive until released.
    lock = dblock.try_exclusive(db)
    assert lock is not None
    assert dblock.try_exclusive(db) is None
    with pytest.raises(dblock.RestoreInProgressError):
        dblock.acquire_shared(db, timeout_s=0.1, poll_s=0.02)
    lock.release()
    assert fd_locks == {}

    again = dblock.try_exclusive(db)
    assert again is not None
    again.release()
