"""In-process scheduler for the background jobs, so no service manager is required.

The backup, audit, nightly ingest and health check used to exist only as systemd timers. That
excluded every deployment that is not systemd Linux: macOS, Windows, a container, or a plain
`recallkeeper serve` in a terminal. Those users got no backups and no maintenance at all.

This runs the same jobs from inside the server process, once a day, at an hour the owner
chooses. It is deliberately small and boring:

- every job is one existing code path (the same functions the CLI commands and the systemd
  units call), so there is no second implementation to drift
- a job holds the store's write lock while it runs, so it cannot race a tool call
- a failing job is logged and never stops the others or the server
- each job runs at most once per day, tracked in memory; a restart may re-run it, which is
  safe because every job is idempotent (ingest dedupes, audit only adds flags, backup
  rotates, upkeep skips work it already did)
- RECALLKEEPER_BACKGROUND_JOBS=0 disables the whole thing for an operator who schedules the
  CLI commands themselves

The systemd timers remain the right choice on a server, because they survive a crashed or
restarted service. This is the portable default, not a replacement.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

log = logging.getLogger(__name__)

# How often the scheduler wakes to see whether a job is due. One minute is far more precise
# than a daily job needs and costs nothing.
TICK_SECONDS = 60.0

DEFAULT_BACKUP_HOUR = 3
DEFAULT_UPKEEP_HOUR = 2
DEFAULT_AUDIT_WEEKDAY = 0  # Monday, matching the systemd timer
DEFAULT_DREAM_INTERVAL_SECONDS = 21600
MIN_DREAM_INTERVAL_SECONDS = 60


def _dream_enabled() -> bool:
    from recallkeeper_mcp.config import env

    return (env("DREAM") or "").strip().lower() in ("1", "true", "yes", "on")


def _dream_interval_seconds() -> int:
    from recallkeeper_mcp.config import env

    raw = (env("DREAM_INTERVAL_SECONDS") or "").strip()
    if not raw:
        return DEFAULT_DREAM_INTERVAL_SECONDS
    try:
        parsed = int(float(raw))
    except ValueError:
        return DEFAULT_DREAM_INTERVAL_SECONDS
    return max(MIN_DREAM_INTERVAL_SECONDS, parsed)


@dataclass
class Job:
    """One recurring job."""

    name: str
    run: Callable[[], Any]
    hour: int
    weekday: int | None = None  # None = daily; 0 = Monday
    last_run: date | None = None
    interval_seconds: float | None = None
    last_run_at: datetime | None = None

    def due(self, now: datetime) -> bool:
        """Whether this job should run now: interval elapsed, or past its daily hour."""
        if self.interval_seconds is not None:
            if self.last_run_at is None:
                return True
            return (now - self.last_run_at).total_seconds() >= self.interval_seconds
        if self.weekday is not None and now.weekday() != self.weekday:
            return False
        if self.last_run == now.date():
            return False
        return now.hour >= self.hour


@dataclass
class Scheduler:
    """Runs the background jobs on a timer in a daemon thread."""

    store: "MemoryStore"
    data_dir: Path
    backup_hour: int = DEFAULT_BACKUP_HOUR
    upkeep_hour: int = DEFAULT_UPKEEP_HOUR
    audit_weekday: int = DEFAULT_AUDIT_WEEKDAY
    keep_backups: int = 14
    tick_seconds: float = TICK_SECONDS
    jobs: list[Job] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)
    _lifecycle_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if not self.jobs:
            self.jobs = [
                Job("upkeep", self._run_upkeep, self.upkeep_hour),
                Job("backup", self._run_backup, self.backup_hour),
                Job("audit", self._run_audit, self.upkeep_hour, weekday=self.audit_weekday),
            ]
            if _dream_enabled():
                self.jobs.append(
                    Job(
                        "dream",
                        self._run_dream,
                        hour=0,
                        interval_seconds=float(_dream_interval_seconds()),
                    )
                )

    # ---- jobs ------------------------------------------------------------------------

    def _run_dream(self) -> Any:
        from recallkeeper_mcp.dream import run_dream

        if getattr(self.store, "db_path", None) is None:
            return run_dream(self.store)
        with self.store._hold_write_lock():
            return run_dream(self.store)

    def _run_upkeep(self) -> Any:
        from recallkeeper_mcp.upkeep import run_upkeep

        if getattr(self.store, "db_path", None) is None:
            return run_upkeep(self.store, today=datetime.now(timezone.utc).date())
        with self.store._hold_write_lock():
            return run_upkeep(self.store, today=datetime.now(timezone.utc).date())

    def _run_audit(self) -> Any:
        out = self.store.run_audit(trigger="timer")
        try:
            from recallkeeper_mcp.config import env

            webhook_url = (env("WEBHOOK_URL") or "").strip()
            if webhook_url:
                from recallkeeper_mcp.webhooks import send_review_card_webhook

                pending = int(
                    self.store.review_cards(limit=1, with_last_run=False)["pending_cards"]
                )
                if pending > 0:
                    console_url = None
                    if (env("CONSOLE") or "").strip().lower() in ("1", "true", "yes", "on"):
                        base = (env("PUBLIC_URL") or "").strip().rstrip("/")
                        if base:
                            from recallkeeper_mcp.webhooks import validate_webhook_url

                            candidate = f"{base}/console/cards"
                            try:
                                console_url = validate_webhook_url(candidate)
                            except ValueError:
                                log.warning("review webhook omitted invalid console URL")
                    send_review_card_webhook(webhook_url, pending, console_url=console_url)
        except Exception as exc:  # noqa: BLE001 - webhook delivery must never fail the audit job
            log.warning("review webhook delivery skipped (%s)", type(exc).__name__)
        return out

    def _run_backup(self) -> Any:
        """Take an online backup into <data dir>/backups and rotate, in pure Python.

        The shell script is the systemd path and stays the richer one (off-device copies,
        git bundle). This covers the essential case without requiring bash or a mount.
        """
        import os
        import sqlite3
        import tempfile

        if getattr(self.store, "db_path", None) is None:
            log.info("skipping local SQLite backup for non-SQLite backend")
            return None

        dest_dir = self.data_dir / "backups"
        dest_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        # "Once a day" is tracked in memory, and a stdio server is a new process for every
        # client session. Without this check each session after the backup hour would write
        # another copy, and rotation would push whole days out of the kept set.
        today = sorted(dest_dir.glob(f"recallkeeper-{now.strftime('%Y%m%d')}T*.db"))
        if today:
            return str(today[-1])
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        dest = dest_dir / f"recallkeeper-{stamp}.db"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".recallkeeper-backup-", suffix=".tmp", dir=dest_dir
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.chmod(0o600)
        except OSError:  # Windows: the profile ACL governs access
            pass
        busy_ms = int(getattr(self.store, "_busy_timeout_ms", 5000))
        try:
            src = sqlite3.connect(self.store.db_path)
            try:
                src.execute(f"PRAGMA busy_timeout={busy_ms}")
                dst = sqlite3.connect(tmp_path)
                try:
                    src.backup(dst)
                finally:
                    dst.close()
            finally:
                src.close()
            try:
                tmp_path.chmod(0o600)
            except OSError:  # Windows: the profile ACL governs access
                pass
            os.replace(tmp_path, dest)
        except BaseException:
            for suffix in ("", "-wal", "-shm"):
                try:
                    Path(str(tmp_path) + suffix).unlink()
                except OSError:
                    pass
            raise
        self._rotate(dest_dir)
        return str(dest)

    def _rotate(self, dest_dir: Path) -> None:
        files = sorted(dest_dir.glob("recallkeeper-*.db"))
        for old in files[: max(0, len(files) - self.keep_backups)]:
            for suffix in ("", "-wal", "-shm"):
                try:
                    Path(str(old) + suffix).unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    log.warning("could not remove old backup %s: %s", old, exc)

    # ---- loop ------------------------------------------------------------------------

    def run_due(self, now: datetime | None = None) -> dict[str, str]:
        """Run every job that is due. Returns job name -> outcome. Never raises."""
        now = now or datetime.now(timezone.utc)
        out: dict[str, str] = {}
        for job in self.jobs:
            if not job.due(now):
                continue
            try:
                job.run()
                job.last_run = now.date()
                job.last_run_at = now
                out[job.name] = "ok"
                log.info("background job %s finished", job.name)
            except Exception as exc:  # noqa: BLE001 - one failure must not stop the rest
                job.last_run = now.date()  # do not hammer a broken job all day
                job.last_run_at = now
                out[job.name] = f"failed: {type(exc).__name__}"
                log.exception("background job %s failed", job.name)
        return out

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="recallkeeper-jobs", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lifecycle_lock:
            self._stop.set()
            thread = self._thread
            self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_due()
            except Exception:  # noqa: BLE001 - the loop must never die
                log.exception("background scheduler tick failed")
            self._stop.wait(self.tick_seconds)


def start_scheduler(
    store: "MemoryStore", data_dir: Path, *, enabled: bool = True
) -> Scheduler | None:
    """Start the in-process scheduler unless it is disabled by configuration."""
    if not enabled:
        log.info("background jobs disabled (RECALLKEEPER_BACKGROUND_JOBS=0)")
        return None
    scheduler = Scheduler(store=store, data_dir=data_dir)
    scheduler.start()
    return scheduler
