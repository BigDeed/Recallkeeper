"""Low-stakes review cards close themselves after AUTO_CLOSE_DAYS (R3-b item 7).

"Set it and forget it": a question nobody answered takes the safe default. The nightly upkeep
closes a pending review flag when ALL of these hold:
  - its type is stale_dated or stale_series (never conflict, never unverified_rule, never
    stale_event, which has no card). A conflict stays open (R3-d1): ask reads only pending
    flags as a dispute, so closing a conflict turned "not sure" into "sure" while the two notes
    still disagree. The safe default for a conflict is to keep saying "not sure";
  - it is pending (nobody answered) and was first raised at least AUTO_CLOSE_DAYS ago;
  - every memory it names still exists, is current (not forgotten, superseded or folded), has
    normal sensitivity and is a plain fact or note: never a rule, decision, preference or event,
    and never a note that was asked to be one of those (an unverified rule).
The safe default is "keep both values": no memory changes. The flag is closed as dismissed by
system with a resolution note that starts with "auto_closed", and a card_auto_closed receipt is
written; undo reopens it, and the undo sticks: it blocks the scope "autoclose:<flag id>"
(receipts.block_scope), and the job never closes a blocked flag again. The audit leaves a dismissed flag closed when it finds the same pair
again (it only reopens obsolete flags), so the same question is not raised again.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

AUTO_CLOSE_DAYS = 30
AUTO_CLOSE_TYPES = ("stale_dated", "stale_series")
AUTO_CLOSE_NOTE = "auto_closed: no answer in 30 days; every note was kept as it was."
GOVERNED = ("rule", "decision", "preference", "event")

_WHAT = {
    "stale_dated": "a note that may be out of date",
    "stale_series": "a series of notes where only the newest may still be true",
}


def _plain_normal_live(row: Any) -> bool:
    if row is None or row["sensitivity"] != "normal":
        return False
    if row["forgotten_at"] or row["superseded_by"] or row["hidden_by"]:
        return False
    if row["note"]:
        if row["kind"] in GOVERNED:
            return False
        return (row["requested_kind"] or "note") not in GOVERNED
    return row["kind"] == "fact"


def _raised_before(created_at: str, cutoff: date) -> bool:
    try:
        when = datetime.fromisoformat(str(created_at))
    except ValueError:
        return False
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc).date() <= cutoff


def auto_close_cards(
    store: MemoryStore, today: date, now: str | None = None, *, dry_run: bool = False
) -> dict[str, Any]:
    """Close the low-stakes flags nobody answered, each with a receipt. Counts only."""
    from recallkeeper_mcp.audit import flag_memory_ids
    from recallkeeper_mcp.receipts import write_receipt
    from recallkeeper_mcp.store import utc_now_iso

    now = now or utc_now_iso()
    cutoff = today - timedelta(days=AUTO_CLOSE_DAYS)
    counts = {"closed": 0, "kept_open": 0}
    conn = store._conn
    marks = ",".join("?" * len(AUTO_CLOSE_TYPES))
    if dry_run:
        with store._read_scope():
            rconn = store._conn
            flags = rconn.execute(
                f"SELECT * FROM pending_review WHERE status = 'pending' AND flag_type IN ({marks}) ORDER BY id",
                AUTO_CLOSE_TYPES,
            ).fetchall()
            blocked = {
                r[0] for r in rconn.execute(
                    "SELECT scope FROM summary_state WHERE disabled = 1 AND scope LIKE 'autoclose:%'"
                )
            }
            would_close = 0
            kept_open = 0
            for f in flags:
                if not _raised_before(f["created_at"], cutoff):
                    continue
                if f"autoclose:{f['id']}" in blocked:
                    kept_open += 1
                    continue
                ids = flag_memory_ids(json.loads(f["memory_ids"]), json.loads(f["detail"]))
                rows = [rconn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone() for mid in ids]
                if not ids or not all(_plain_normal_live(r) for r in rows):
                    kept_open += 1
                    continue
                would_close += 1
        return {"dry_run": True, "would_close": would_close, "kept_open": kept_open}
    with store._write_transaction():
        flags = conn.execute(
            f"SELECT * FROM pending_review WHERE status = 'pending' AND flag_type IN ({marks}) ORDER BY id",
            AUTO_CLOSE_TYPES,
        ).fetchall()
        blocked = {
            r[0] for r in conn.execute(
                "SELECT scope FROM summary_state WHERE disabled = 1 AND scope LIKE 'autoclose:%'"
            )
        }
        for f in flags:
            if not _raised_before(f["created_at"], cutoff):
                continue
            if f"autoclose:{f['id']}" in blocked:
                # The owner undid an auto-close of this card: it stays open for good.
                counts["kept_open"] += 1
                continue
            ids = flag_memory_ids(json.loads(f["memory_ids"]), json.loads(f["detail"]))
            rows = [conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone() for mid in ids]
            if not ids or not all(_plain_normal_live(r) for r in rows):
                counts["kept_open"] += 1
                continue
            conn.execute(
                "UPDATE pending_review SET status = 'dismissed', resolved_at = ?, resolved_by = 'system', "
                "resolution_note = ?, written_by = 'system' WHERE id = ? AND status = 'pending'",
                (now, AUTO_CLOSE_NOTE, f["id"]),
            )
            write_receipt(
                store, "card_auto_closed",
                f"A review question about {_WHAT.get(f['flag_type'], 'some notes')} got no answer in "
                f"{AUTO_CLOSE_DAYS} days. It closed itself and every note was kept as it was.",
                memory_ids=ids, ref={"flag_ids": [f["id"]], "flag_type": f["flag_type"]}, now=now,
            )
            counts["closed"] += 1
    return counts
