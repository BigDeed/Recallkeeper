"""The owner changed their mind: their newer words replace the older rule on their own.

When the owner says something new about a rule, decision or preference they gave before, the
newer words are the answer. Asking the owner "which one is right?" about their own change of
mind is a question they should never have to answer. So a conflict pair (audit.scan_conflicts)
where ALL of these hold is no review card. Recallkeeper retires the older memory instead:
  - the newer memory is in the owner's own words (provenance owner_words) and is a rule,
    decision or preference;
  - the newer memory was written through a token the owner trusts to make that change
    (client_policy.may_replace_owner_rules): an owner-level token, or a quoting token
    (owner_quotes) whose policy also has quotes_replace_rules. A quoting token only says where
    the owner said it (source_ref), which nothing can check, so a bot that was misled could
    otherwise loosen one of the owner's rules on its own. A row with no recorded writer (from
    before written_by, or one an earlier migration labeled as the owner's words from its text)
    never replaces anything on its own either;
  - the older memory is a rule, decision or preference too, or a note that was asked to be one
    (a rule a bot could not back with the owner's words);
  - the newer one was written on a later day (UTC) than the older one. Two opposite statements
    from the same day stay a question: which came last in the day is not clear enough;
  - both have normal sensitivity, and both are shared (audit._active_rows reads shared rows only);
  - the owner has not undone this very replacement before.
Everything else still raises a card as before: two bot notes that disagree, a bot note that
contradicts the owner, same-day contradictions, and the weak "different amounts" pairs.

The older memory is superseded by the newer one (kept in history, include_superseded finds it),
any open conflict flag for the pair is closed as obsolete, and an owner_update receipt is
written. undo puts the older memory back and blocks the scope "owner_update:<old>:<new>"
(receipts.block_scope), so the job never replaces it again; the next audit then puts the pair
to the owner as a normal card.

It runs right after a write of the owner's own words (MemoryStore.remember_detailed, for the new
row only) and in the nightly upkeep (upkeep.py) for everything else. The nightly pass is a dry
run unless RECALLKEEPER_OWNER_UPDATES=1: on an existing database its first night would look at
every old pair at once, so it only counts what it would replace (would_replace) until the
owner turns it on, as entity learning does.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import TYPE_CHECKING, Any

from recallkeeper_mcp.crypto_at_rest import decrypt_content, is_encrypted

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

log = logging.getLogger(__name__)

OWNER_KINDS = ("rule", "decision", "preference")
SCOPE_PREFIX = "owner_update:"
RECEIPT_KIND = "owner_update"
RESOLUTION_NOTE = "owner_update: the owner's newer words replaced the older memory."

_KIND_WORDS = {"rule": "rule", "decision": "decision", "preference": "preference"}


def scope_for(old_id: str, new_id: str) -> str:
    return f"{SCOPE_PREFIX}{old_id}:{new_id}"


def blocked_pairs(store: MemoryStore) -> set[tuple[str, str]]:
    """The (older, newer) pairs the owner undid, which are never replaced on their own again."""
    try:
        rows = store._conn.execute(
            "SELECT scope FROM summary_state WHERE disabled = 1 AND scope LIKE ?",
            (SCOPE_PREFIX + "%",),
        ).fetchall()
    except sqlite3.OperationalError:  # a store from before the receipts tables
        return set()
    out: set[tuple[str, str]] = set()
    for (scope,) in rows:
        old, _, new = scope[len(SCOPE_PREFIX):].partition(":")
        if old and new:
            out.add((old, new))
    return out


def _owner_kind(row: dict[str, Any]) -> str | None:
    """The rule, decision or preference a row stands for, or None."""
    kind = row.get("effective_kind")
    if kind in OWNER_KINDS:
        return kind
    if kind == "note":
        if row.get("requested_kind") in OWNER_KINDS:
            return row["requested_kind"]
        if row.get("kind") in OWNER_KINDS:
            return row["kind"]
    return None


def _day(created_at: Any) -> str:
    from recallkeeper_mcp.dates import normalize_created_at

    try:
        return normalize_created_at(str(created_at))[:10]
    except ValueError:
        return str(created_at)[:10]


def is_owner_update(
    older: dict[str, Any], newer: dict[str, Any], blocked: set[tuple[str, str]] | None = None
) -> bool:
    """Whether `newer` is the owner changing their mind about `older` (see the module doc).
    Both are audit rows (audit._active_rows) that the conflict scan found to disagree."""
    from recallkeeper_mcp.client_policy import may_replace_owner_rules

    if newer.get("provenance") != "owner_words" or newer.get("effective_kind") not in OWNER_KINDS:
        return False
    if not may_replace_owner_rules(newer.get("written_by")):
        return False
    if _owner_kind(older) is None:
        return False
    if (older.get("sensitivity") or "normal") != "normal" or (newer.get("sensitivity") or "normal") != "normal":
        return False
    if not _day(newer["created_at"]) > _day(older["created_at"]):
        return False
    return (older["id"], newer["id"]) not in (blocked or set())


def _live(row: Any) -> bool:
    return (
        row is not None
        and row["forgotten_at"] is None
        and row["superseded_by"] is None
        and row["hidden_by"] is None
        and row["sensitivity"] == "normal"
        and not row["legal_hold"]
    )


def apply_owner_updates(
    store: MemoryStore, now: str | None = None, focus: str | None = None, dry_run: bool = False
) -> dict[str, Any]:
    """Retire every older memory that the owner's newer words replaced, each with a receipt.

    With `focus`, only pairs that include that memory id. Returns counts and the replaced pairs
    as (older id, newer id), for the caller's own use only. With `dry_run`, nothing is written:
    `would_replace` counts the older memories that a real run would retire."""
    from recallkeeper_mcp.audit import _fingerprint, scan_conflicts
    from recallkeeper_mcp.receipts import write_receipt
    from recallkeeper_mcp.store import utc_now_iso

    if dry_run:
        with store._read_scope():
            scan = scan_conflicts(store, focus=focus)
            old_ids = sorted({old for old, _new in scan.owner_update_pairs})
            held: set[str] = set()
            if old_ids:
                marks = ",".join("?" * len(old_ids))
                held = {
                    r[0]
                    for r in store._conn.execute(
                        f"SELECT id FROM memories WHERE legal_hold != 0 AND id IN ({marks})",
                        old_ids,
                    )
                }
        return {
            "dry_run": True,
            "would_replace": sum(1 for oid in old_ids if oid not in held),
        }
    out: dict[str, Any] = {"replaced": 0, "pairs": []}
    with store._read_scope():
        scan = scan_conflicts(store, focus=focus)
    if not scan.owner_update_pairs:
        return out
    stamp = now or utc_now_iso()
    with store._write_transaction():
        conn = store._conn
        rows: dict[str, Any] = {}
        for r in conn.execute(
            "SELECT * FROM memories WHERE id IN ({})".format(
                ",".join("?" * len({i for p in scan.owner_update_pairs for i in p}))
            ),
            sorted({i for p in scan.owner_update_pairs for i in p}),
        ):
            if isinstance(r["content"], str) and is_encrypted(r["content"]):
                d = dict(r)
                d["content"] = decrypt_content(d["content"], memory_id=str(d["id"]))
                rows[str(d["id"])] = d
            else:
                rows[str(r["id"])] = r
        # Oldest replacement first: a rule changed twice becomes a chain old -> middle -> new.
        pairs = sorted(
            scan.owner_update_pairs,
            key=lambda p: (str(rows[p[1]]["created_at"]) if p[1] in rows else "", p),
        )
        done: set[str] = set()
        for old_id, new_id in pairs:
            old, new = rows.get(old_id), rows.get(new_id)
            # The scan ran before this transaction took the write lock; check again.
            if old_id in done or not _live(old) or not _live(new):
                continue
            current = conn.execute(
                "SELECT superseded_by, forgotten_at, legal_hold FROM memories WHERE id = ?", (old_id,)
            ).fetchone()
            if (
                current is None
                or current["superseded_by"]
                or current["forgotten_at"]
                or current["legal_hold"]
            ):
                continue
            cur = conn.execute(
                "UPDATE memories SET superseded_by = ? "
                "WHERE id = ? AND superseded_by IS NULL AND legal_hold = 0",
                (new_id, old_id),
            )
            if cur.rowcount != 1:
                continue
            conn.execute(
                "UPDATE pending_review SET status = 'obsolete', resolved_at = ?, "
                "resolved_by = 'system', resolution_note = ? "
                "WHERE status = 'pending' AND fingerprint = ?",
                (stamp, RESOLUTION_NOTE, _fingerprint("conflict", [old_id, new_id])),
            )
            kind = _owner_kind({**dict(old), "effective_kind": "note" if old["note"] else old["kind"]})
            write_receipt(
                store,
                RECEIPT_KIND,
                f"Newer words from the owner replaced an older {_KIND_WORDS.get(kind or '', 'note')} "
                "on the same topic. The older one is kept in history.",
                memory_ids=[old_id, new_id],
                ref={"old_id": old_id, "new_id": new_id},
                now=stamp,
            )
            done.add(old_id)
            out["pairs"].append((old_id, new_id))
    out["replaced"] = len(out["pairs"])
    return out


def apply_for_new_row(store: MemoryStore, memory_id: str) -> list[str]:
    """Run right after a write of the owner's own words: retire what that row replaces.

    Never fails the write: an error is logged and the nightly upkeep tries again. Returns the
    ids of the memories it replaced."""
    try:
        return [old for old, _new in apply_owner_updates(store, focus=memory_id)["pairs"]]
    except Exception:  # noqa: BLE001 - the write already committed; upkeep retries
        log.warning("owner update after write skipped", exc_info=True)
        return []


def undo_owner_update(store: MemoryStore, ref: dict[str, Any], stamp: str) -> str:
    """Put the older memory back as current and never replace it with that newer one again.
    Runs inside the store's write transaction (receipts.undo)."""
    from recallkeeper_mcp.receipts import _refuse, block_scope

    conn = store._conn
    old_id, new_id = ref.get("old_id"), ref.get("new_id")
    row = conn.execute(
        "SELECT superseded_by, forgotten_at FROM memories WHERE id = ?", (old_id,)
    ).fetchone()
    if row is None or row["forgotten_at"] is not None or row["superseded_by"] != new_id:
        _refuse("The older memory changed again since, so this replacement cannot be undone.")
    new_row = conn.execute(
        "SELECT superseded_by, forgotten_at FROM memories WHERE id = ?", (new_id,)
    ).fetchone()
    if new_row is None or new_row["forgotten_at"] is not None or new_row["superseded_by"] is not None:
        _refuse("The newer memory changed again since, so this replacement cannot be undone.")
    conn.execute(
        "UPDATE memories SET superseded_by = NULL WHERE id = ? AND superseded_by = ?",
        (old_id, new_id),
    )
    block_scope(store, scope_for(str(old_id), str(new_id)), stamp)
    return "The older memory is current again, and Recallkeeper will ask before replacing it."
