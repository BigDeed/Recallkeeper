"""The nightly upkeep (R3-b): automatic changes that need no owner input, each with a receipt.

Runs from `recallkeeper ingest-inbox` (the nightly timer, recallkeeper-ingest.timer, 02:30) after the
inbox is ingested, and by hand with `recallkeeper upkeep`. No new timer. Each job runs on its own
and a failing job is logged and counted, never stopping the others:
  expired      forget memories whose expiry has passed, session memories above all (scopes.py);
               reads hide them already, this retires them for good. No receipt: the writer
               asked for the expiry, Recallkeeper decided nothing
  summaries    fold old series members into summary notes (summaries.py, item 3)
  owner_updates  retire an older rule, decision or preference that the owner's newer words
               changed (owner_updates.py); a write of the owner's words already does this for
               its own row, this catches the rest (ingest, rows embedded later). OFF by
               default: without RECALLKEEPER_OWNER_UPDATES=1 it is a dry run that only counts
               what it would retire (would_replace). Its first night on an existing store
               looks at every old pair at once, so the owner should see the count, and take
               a backup, before it runs on its own
  auto_close   close low-stakes review cards nobody answered in 30 days (autoclose.py, item 7)
  entities     learn new names and clear variants (entity_learning.py, item 8). OFF by default:
               without RECALLKEEPER_ENTITY_LEARNING=1 it is a dry run that only counts what it
               would learn (on a copy of the live store it would add about 40 names on the
               first night, which the owner should see before it runs on its own)
Every job reads rows of normal sensitivity only, so the hidden-row rule holds, and shared rows
only, so nothing private, project or session ends up in what every agent sees.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

from recallkeeper_mcp.config import env

log = logging.getLogger(__name__)


def run_upkeep(
    store: MemoryStore,
    today: date | None = None,
    now: str | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    from recallkeeper_mcp.autoclose import auto_close_cards
    from recallkeeper_mcp.entity_learning import learn_entities
    from recallkeeper_mcp.owner_updates import apply_owner_updates
    from recallkeeper_mcp.summaries import run_summaries

    today = today or datetime.now(timezone.utc).date()
    is_non_sqlite = getattr(store, "db_path", None) is None
    out: dict[str, Any] = {}
    if is_non_sqlite:
        expired_job = (
            (lambda: {"dry_run": True, "would_forget": store.count_expired_due(now)})
            if dry_run
            else (lambda: {"forgotten": store.expire_due(now)})
        )
        jobs: list[tuple[str, Any]] = [
            ("expired", expired_job),
            ("summaries", lambda: {"skipped": "postgres"}),
            ("owner_updates", lambda: {"skipped": "postgres"}),
            ("auto_close", lambda: {"skipped": "postgres"}),
            ("entities", lambda: {"skipped": "postgres"}),
        ]
    elif dry_run:
        jobs = [
            ("expired", lambda: {"dry_run": True, "would_forget": store.count_expired_due(now)}),
            ("summaries", lambda: run_summaries(store, today, now, dry_run=True)),
            (
                "owner_updates",
                lambda: {**apply_owner_updates(store, now, dry_run=True), "enabled": env("OWNER_UPDATES") == "1"},
            ),
            ("auto_close", lambda: auto_close_cards(store, today, now, dry_run=True)),
            (
                "entities",
                lambda: {
                    "dry_run": True,
                    **learn_entities(store, today, now, dry_run=True),
                    "enabled": env("ENTITY_LEARNING") == "1",
                },
            ),
        ]
    else:
        jobs = [
            ("expired", lambda: {"forgotten": store.expire_due(now)}),
            ("summaries", lambda: run_summaries(store, today, now)),
            ("owner_updates", lambda: _owner_updates(store, now)),
            ("auto_close", lambda: auto_close_cards(store, today, now)),
            ("entities", lambda: learn_entities(
                store, today, now, dry_run=env("ENTITY_LEARNING") != "1"
            )),
        ]
    retention_note_raw = env("RETENTION_NOTE_DAYS")
    retention_event_raw = env("RETENTION_EVENT_DAYS")
    has_retention = bool(
        (retention_note_raw and retention_note_raw.strip())
        or (retention_event_raw and retention_event_raw.strip())
    )
    if has_retention:
        from recallkeeper_mcp.compliance import apply_retention_policy

        jobs.append((
            "retention",
            lambda: apply_retention_policy(
                store,
                note_max_days=_parse_retention_days("RETENTION_NOTE_DAYS"),
                event_max_days=_parse_retention_days("RETENTION_EVENT_DAYS"),
                dry_run=dry_run,
                today=today,
            ),
        ))
    for name, job in jobs:
        try:
            out[name] = job()
        except Exception as exc:  # noqa: BLE001 - one failing job must not stop the others
            log.error("upkeep job %s failed (%s)", name, type(exc).__name__)
            out[name] = {"error": type(exc).__name__}
    return out


def _parse_retention_days(name: str) -> int | None:
    raw = env(name)
    if raw is None or not raw.strip():
        return None
    days = int(raw.strip())
    if days <= 0:
        raise ValueError(f"RECALLKEEPER_{name} must be a positive integer")
    return days


def _owner_updates(store: MemoryStore, now: str | None) -> dict[str, Any]:
    from recallkeeper_mcp.owner_updates import apply_owner_updates

    if env("OWNER_UPDATES") != "1":
        return apply_owner_updates(store, now, dry_run=True)
    return {"replaced": apply_owner_updates(store, now)["replaced"]}
