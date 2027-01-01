"""Receipts and undo for automatic changes (R3-b item 6).

"Set it and forget it": Recallkeeper may change things on its own (fold old notes into a summary,
close a low-stakes review card, learn a new name), but every such change writes a receipt to
auto_changes, and the owner can undo any one of them. A receipt has a plain-sentence
description and keeps every id inside its `ref` (a JSON object), never in the sentence.

Receipt kinds and what undo does:
  summary_built     unfold the originals (hidden_by cleared), retire the summary, and stop
                    folding that scope again.
  card_auto_closed  reopen the flags the job closed, and never close them on its own again.
  entity_added      delete the learned entity (its links go with it), and never learn that
                    name again.
  alias_added       remove the learned alias, and never learn it again.
  value_rejected    remove the rejection, so the value may be stored again.
  rejection_removed put the rejection back.
  owner_update      the owner's newer words replaced an older rule, decision or preference
                    (owner_updates.py): put the older one back, and never replace it with that
                    newer one on its own again.
  summary_unfolded  nothing to reverse: it only brought notes back into normal search (a
                    summary that quoted a row made private, a forgotten summary, or a series
                    whose newest value was forgotten). Folding them again would hide them
                    again, so undo refuses with one sentence; a later night may fold the rest.

Undo refuses, with one plain sentence, a receipt that is already undone, an unknown receipt,
and a change that something later depends on (a newer summary built on top of this one, a card
answered since, an entity that gained manual links or was edited, a later receipt about the
same rejection).

Visibility: a receipt is shown only when the viewer may see every memory it names (rows that
no longer exist fail closed, as review flags do). undo uses the same test with the caller's
viewer: a receipt the caller may not list is "No such receipt." The jobs that write receipts only ever read
rows of normal sensitivity, so a restricted viewer sees the same receipts as if the private
rows did not exist.
"""

from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, NoReturn

from recallkeeper_mcp.sensitivity import resolve_viewer

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

RECEIPT_KINDS = (
    "summary_built",
    "card_auto_closed",
    "entity_added",
    "alias_added",
    "value_rejected",
    "rejection_removed",
    "summary_unfolded",
    "owner_update",
    "goal_superseded",
)
RECEIPTS_MAX = 100
UNDO_NOT_ALLOWED = (
    "Only a token that may act for the owner can undo an automatic change."
)
NO_SUCH_RECEIPT = "No such receipt."
UNFOLD_NOT_UNDONE = (
    "This change only brought notes back into normal search, so there is nothing to undo. "
    "Recallkeeper may fold them into a new summary later."
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_key(seed: str = "") -> str:
    """An opaque random key for a receipt or a rejected value: 16 hex characters. Tools and undo
    use it instead of the autoincrement id, whose gaps would show a restricted viewer that a
    hidden receipt exists. `seed` names what the key is for; it is not used here (the hidden-row
    tests derive stable keys from it, tests/invariance.py)."""
    del seed
    return secrets.token_hex(8)


def write_receipt(
    store: MemoryStore,
    kind: str,
    description: str,
    *,
    memory_ids: list[str] | None = None,
    ref: dict[str, Any] | None = None,
    actor: str = "system",
    now: str | None = None,
) -> str:
    """Record one automatic change and return its key. Must run inside the store's write
    transaction, so the receipt and the change commit together."""
    if store._tx_depth < 1:
        raise RuntimeError("write_receipt must run inside _write_transaction")
    if kind not in RECEIPT_KINDS:
        raise ValueError(f"Unknown receipt kind: {kind}")
    ids_json = json.dumps(sorted(set(memory_ids or [])))
    ref_json = json.dumps(ref or {}, sort_keys=True)
    key = new_key(f"receipt\x00{kind}\x00{ids_json}\x00{ref_json}")
    store._conn.execute(
        "INSERT INTO auto_changes (key, created_at, kind, description, memory_ids, ref, actor) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (key, now or utc_now(), kind, description, ids_json, ref_json, actor),
    )
    return key


def _receipt_visible(store: MemoryStore, memory_ids: list[str], viewer: str | None, client_id: str) -> bool:
    if not memory_ids:
        return True
    rows = {
        r["id"]: r
        for r in store._conn.execute(
            f"SELECT id, sensitivity, source_bot FROM memories WHERE id IN ({','.join('?' * len(memory_ids))})",
            memory_ids,
        )
    }
    if len(rows) < len(set(memory_ids)):
        # A named row was purged: fail closed, like a review flag.
        return client_id == "fleet" and resolve_viewer(viewer).privileged
    return all(store._can_view(r, viewer, client_id) for r in rows.values())


def list_receipts(
    store: MemoryStore,
    *,
    limit: int = 20,
    kind: str | None = None,
    viewer: str | None = None,
    client_id: str = "fleet",
) -> dict[str, Any]:
    """The newest receipts the viewer may see, newest first, at most `limit`. `total` counts
    every receipt the viewer may see (of that kind)."""
    limit = max(1, min(int(limit), RECEIPTS_MAX))
    if kind is not None and kind not in RECEIPT_KINDS:
        raise ValueError(f"kind must be one of: {', '.join(RECEIPT_KINDS)}")
    sql = "SELECT * FROM auto_changes"
    params: list[Any] = []
    if kind is not None:
        sql += " WHERE kind = ?"
        params.append(kind)
    items: list[dict[str, Any]] = []
    total = 0
    for r in store._conn.execute(sql + " ORDER BY id DESC", params):
        ids = json.loads(r["memory_ids"])
        if not _receipt_visible(store, ids, viewer, client_id):
            continue
        total += 1
        if len(items) >= limit:
            continue
        ref = json.loads(r["ref"])
        ref["receipt_id"] = r["key"]
        items.append(
            {
                "kind": r["kind"],
                "when": r["created_at"],
                "description": r["description"],
                "undone": r["undone_at"] is not None,
                "ref": ref,
            }
        )
    return {"receipts": items, "total": total}


def _refuse(sentence: str) -> NoReturn:
    raise ValueError(sentence)


def undo(
    store: MemoryStore,
    receipt_id: str,
    *,
    by: str,
    client_id: str,
    viewer: str | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    """Reverse exactly the change of one receipt, named by its key (ref.receipt_id). Runs inside
    the store's write transaction. Returns {"undone": True, "summary": one plain sentence}.

    A receipt the caller (`viewer` through `client_id`) may not list is refused with exactly the
    sentence of an unknown receipt, before any other check, so undo never tells whether a
    hidden receipt exists or what state it is in. An owner-level token that may not read
    medical or id rows therefore cannot undo a change about them."""
    from recallkeeper_mcp.client_policy import owner_level

    if store._tx_depth < 1:
        raise RuntimeError("undo must run inside _write_transaction")
    if not owner_level(client_id):
        _refuse(UNDO_NOT_ALLOWED)
    conn = store._conn
    key = receipt_id if isinstance(receipt_id, str) else None
    row = conn.execute("SELECT * FROM auto_changes WHERE key = ?", (key,)).fetchone() if key else None
    if row is None or not _receipt_visible(store, json.loads(row["memory_ids"]), viewer, client_id):
        _refuse(NO_SUCH_RECEIPT)
    rid = int(row["id"])
    if row["undone_at"] is not None:
        _refuse("This change was already undone.")
    ref = json.loads(row["ref"])
    stamp = now or utc_now()
    kind = row["kind"]
    if kind == "summary_built":
        summary = _undo_summary(store, rid, ref, client_id, stamp)
    elif kind == "card_auto_closed":
        summary = _undo_auto_close(store, ref, client_id, stamp)
    elif kind == "entity_added":
        summary = _undo_entity(store, ref, stamp, client_id)
    elif kind == "alias_added":
        summary = _undo_alias(store, ref, stamp)
    elif kind == "value_rejected":
        summary = _set_rejection(store, rid, ref, active=False, client_id=client_id, stamp=stamp)
    elif kind == "rejection_removed":
        summary = _set_rejection(store, rid, ref, active=True, client_id=client_id, stamp=stamp)
    elif kind == "owner_update":
        from recallkeeper_mcp.owner_updates import undo_owner_update

        summary = undo_owner_update(store, ref, stamp)
    elif kind == "goal_superseded":
        summary = _undo_goal_superseded(store, ref, stamp)
    elif kind == "summary_unfolded":
        _refuse(UNFOLD_NOT_UNDONE)
    else:  # pragma: no cover - the CHECK is in write_receipt
        _refuse(NO_SUCH_RECEIPT)
    conn.execute(
        "UPDATE auto_changes SET undone_at = ?, undone_by = ? WHERE id = ?", (stamp, client_id, rid)
    )
    return {"undone": True, "summary": summary}


def _later_receipts(store: MemoryStore, rid: int, kind: str) -> list[Any]:
    return store._conn.execute(
        "SELECT * FROM auto_changes WHERE id > ? AND kind = ? AND undone_at IS NULL", (rid, kind)
    ).fetchall()


def _undo_summary(store: MemoryStore, rid: int, ref: dict[str, Any], client_id: str, stamp: str) -> str:
    conn = store._conn
    sid = ref.get("summary_id")
    for later in _later_receipts(store, rid, "summary_built"):
        if json.loads(later["ref"]).get("replaces") == sid:
            _refuse("A newer summary was built on top of this one. Undo that one first.")
    row = conn.execute(
        "SELECT id, forgotten_at, superseded_by, legal_hold FROM memories WHERE id = ?", (sid,)
    ).fetchone()
    if row is not None and row["legal_hold"]:
        _refuse("This summary is under legal hold and cannot be retired.")
    unfolded = conn.execute("SELECT COUNT(*) FROM memories WHERE hidden_by = ?", (sid,)).fetchone()[0]
    if unfolded == 0 and (row is None or row["forgotten_at"] is not None or row["superseded_by"] is not None):
        _refuse("This summary was already undone or retired, so there is nothing left to undo.")
    conn.execute("UPDATE memories SET hidden_by = NULL WHERE hidden_by = ?", (sid,))
    if row is not None and row["forgotten_at"] is None:
        conn.execute(
            "UPDATE memories SET forgotten_at = ?, forget_reason = ?, forget_source_bot = 'system', "
            "forget_source_bot_raw = 'system', forget_written_by = ? WHERE id = ? AND legal_hold = 0",
            (stamp, "Summary undone by the owner; the original notes are back.", client_id, sid),
        )
    scope = ref.get("scope")
    if scope:
        conn.execute(
            "INSERT INTO summary_state (scope, signature, built_at, summary_id, disabled) "
            "VALUES (?, '', ?, NULL, 1) ON CONFLICT(scope) DO UPDATE SET disabled = 1, summary_id = NULL",
            (scope, stamp),
        )
    n = "note is" if unfolded == 1 else "notes are"
    return f"The summary is gone and {unfolded} original {n} back in normal search."


def _undo_auto_close(store: MemoryStore, ref: dict[str, Any], client_id: str, stamp: str) -> str:
    conn = store._conn
    flag_ids = [int(f) for f in ref.get("flag_ids", [])]
    rows = [conn.execute("SELECT * FROM pending_review WHERE id = ?", (f,)).fetchone() for f in flag_ids]
    if not rows or any(
        r is None or r["status"] != "dismissed" or not str(r["resolution_note"] or "").startswith("auto_closed")
        for r in rows
    ):
        _refuse("This card was changed after it closed itself, so it cannot be reopened this way.")
    for f in flag_ids:
        conn.execute(
            "UPDATE pending_review SET status = 'pending', resolved_at = NULL, resolved_by = NULL, "
            "resolution_note = NULL, written_by = ? WHERE id = ?",
            (client_id, f),
        )
        # The undo is the owner's decision: the nightly job never closes this card again.
        block_scope(store, f"autoclose:{f}", stamp)
    return "The review card is open again and will not close itself again."


def block_scope(store: MemoryStore, scope: str, stamp: str) -> None:
    """Remember that the owner undid an automatic change in `scope`, so the job never makes it
    again (summary_state row with disabled = 1)."""
    store._conn.execute(
        "INSERT INTO summary_state (scope, signature, built_at, summary_id, disabled) "
        "VALUES (?, '', ?, NULL, 1) ON CONFLICT(scope) DO UPDATE SET disabled = 1",
        (scope, stamp),
    )


def _undo_entity(store: MemoryStore, ref: dict[str, Any], stamp: str, client_id: str) -> str:
    conn = store._conn
    eid = ref.get("entity_id")
    row = conn.execute("SELECT * FROM entities WHERE id = ?", (eid,)).fetchone()
    if row is None:
        _refuse("That name is no longer stored.")
    if row["source"] != "auto" or json.loads(row["aliases"]) != ref.get("aliases", []):
        _refuse("That name was edited after it was learned, so it is kept.")
    manual = conn.execute(
        "SELECT COUNT(*) FROM memory_entities WHERE entity_id = ? AND source = 'manual'", (eid,)
    ).fetchone()[0]
    if manual:
        _refuse("A bot linked notes to that name on purpose since, so it is kept.")
    held = conn.execute(
        "SELECT COUNT(*) FROM memory_entities me JOIN memories m ON m.id = me.memory_id "
        "WHERE me.entity_id = ? AND m.legal_hold != 0",
        (eid,),
    ).fetchone()[0]
    if held:
        _refuse("A memory linked to that name is under legal hold, so the name is kept.")
    # Summaries the job built on this name are taken apart first (with their own receipt), so
    # no original stays hidden under a summary of a name that is gone.
    from recallkeeper_mcp.summaries import SUMMARY_LINK_SOURCE, unfold

    for (sid,) in conn.execute(
        "SELECT me.memory_id FROM memory_entities me JOIN memories m ON m.id = me.memory_id "
        "WHERE me.entity_id = ? AND me.source = ? AND m.forgotten_at IS NULL AND m.superseded_by IS NULL "
        "ORDER BY me.memory_id",
        (eid, SUMMARY_LINK_SOURCE),
    ).fetchall():
        unfold(store, sid, reason="name_gone", now=stamp)
    conn.execute("DELETE FROM memory_entities WHERE entity_id = ?", (eid,))
    conn.execute("DELETE FROM entities WHERE id = ?", (eid,))
    block_scope(store, f"entity:{ref.get('name_key')}", stamp)
    return f"Recallkeeper forgot the name {row['name']} and will not learn it again."


def _undo_alias(store: MemoryStore, ref: dict[str, Any], stamp: str) -> str:
    from recallkeeper_mcp.entities import update_entity

    conn = store._conn
    eid, alias = ref.get("entity_id"), ref.get("alias")
    if not isinstance(eid, str) or not isinstance(alias, str):
        _refuse("That other name is no longer stored.")
    row = conn.execute("SELECT * FROM entities WHERE id = ?", (eid,)).fetchone()
    if row is None or alias not in json.loads(row["aliases"]):
        _refuse("That other name is no longer stored.")
    update_entity(conn, eid, remove_aliases=[alias], commit=False)
    block_scope(store, f"alias:{eid}:{str(alias).lower()}", stamp)
    return f"{alias} is no longer another name for {row['name']}, and Recallkeeper will not learn it again."


def _set_rejection(
    store: MemoryStore, rid: int, ref: dict[str, Any], *, active: bool, client_id: str, stamp: str
) -> str:
    conn = store._conn
    rej = ref.get("rejection_id")
    row = conn.execute("SELECT * FROM rejected_values WHERE key = ?", (rej,)).fetchone()
    if row is None:
        _refuse("That rejected value is no longer stored.")
    for later in store._conn.execute(
        "SELECT * FROM auto_changes WHERE id > ? AND kind IN ('value_rejected', 'rejection_removed') "
        "AND undone_at IS NULL",
        (rid,),
    ):
        if json.loads(later["ref"]).get("rejection_id") == rej:
            _refuse("A later change to this rejected value exists. Undo that one first.")
    if active:
        conn.execute("UPDATE rejected_values SET removed_at = NULL, removed_by = NULL WHERE id = ?", (row["id"],))
        return "The value is rejected again: bots cannot store it."
    conn.execute(
        "UPDATE rejected_values SET removed_at = ?, removed_by = ? WHERE id = ?", (stamp, client_id, row["id"])
    )
    return "The value is no longer rejected: bots may store it again."


def _undo_goal_superseded(store: MemoryStore, ref: dict[str, Any], stamp: str) -> str:
    conn = store._conn
    old_id, new_id = ref.get("old_id"), ref.get("new_id")
    row = conn.execute(
        "SELECT superseded_by, forgotten_at FROM memories WHERE id = ?", (old_id,)
    ).fetchone()
    if row is None or row["forgotten_at"] is not None or row["superseded_by"] != new_id:
        _refuse("The previous project goal changed again since, so this replacement cannot be undone.")
    new_row = conn.execute(
        "SELECT superseded_by, forgotten_at FROM memories WHERE id = ?", (new_id,)
    ).fetchone()
    if new_row is None or new_row["forgotten_at"] is not None or new_row["superseded_by"] is not None:
        _refuse("The newer project goal changed again since, so this replacement cannot be undone.")
    conn.execute(
        "UPDATE memories SET superseded_by = NULL WHERE id = ? AND superseded_by = ?",
        (old_id, new_id),
    )
    block_scope(store, f"goal_keep:{old_id}", stamp)
    return "The previous project goal is active again, and Recallkeeper will not replace it on its own."
