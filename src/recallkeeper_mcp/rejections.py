"""Rejected values (R3-b item 4): a value the owner said is wrong cannot be stored again.

`forget(..., rejected=True)` by an owner-level token writes a tombstone to rejected_values:
the normalized content hash of the forgotten row, plus a subject key and a value key when the
text holds exactly one labelled value (series.value_labels, such as money:$82). The subject key
(R3-d1) names the item: every word of the text that is not the value, a stop word or a filler
word such as "came", "costs" or "paid" (item_words), the memory's subject, and the people and
things the row is linked to (not the owner). From then on remember, supersede, ingest and a
card's replace refuse:
  - the same text (same normalized hash), from anyone, the owner included (an owner who wants it
    back removes the rejection with `recallkeeper rejected remove`), unless both rows have a
    subject and the subjects differ; and
  - the same value of the same item in other words: the same value key, the same item words,
    the same linked people and things, and the same subject when both have one. The owner's own
    words through an owner-level token are never matched this way.
So the same amount for another month ("In December the water bill came to $82"), another
utility, person or item is stored: its item words differ. When in doubt the write is stored,
because a wrong refusal loses a real value. The owner's own words about the same item with a
DIFFERENT value never match: the value key differs. A text with no value, or with more than
one, is matched by its hash only.

Hidden rows (R3-d1): a rejection counts only when the writer may see the row it was made from
(store._can_view with the writer's bot and token client). A restricted writer on a store with a
rejected medical row behaves exactly as on a store without it, so a refusal never confirms a
private value. The price: such a writer may store that value again, as its own row.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from recallkeeper_mcp.site_profile import OWNER_ENTITY
from recallkeeper_mcp.series import _EMAIL, _ID, _MONEY, _NUMBER, _PCT, _PHONE, _STOP, _WORD, _stem, value_labels

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

REJECTED_SENTENCE = (
    "Not stored: the owner said this value is wrong. Do not store it again; "
    "ask the owner for the right value instead."
)
REASON_CHARS = 300


class RejectedValueError(ValueError):
    """A write repeats a value the owner said is wrong."""


# Words that say how a value relates to its item but not which item it is ("came to", "costs",
# "paid"), and "month" (in "this month"; "last month" keeps the word "last"). Months, weekdays
# and years are kept: they name another occurrence of the item.
FILLER_WORDS = frozenset(
    "came come comes coming cost costing paid pay pays paying total totaled totalled totaling "
    "amount amounted run ran running around roughly approximately exactly month".split()
)


def item_words(content: str) -> frozenset[str]:
    """The words that name the item a value belongs to: lower case, possessives and plurals cut,
    without amounts, numbers, ids, contact details, stop words and FILLER_WORDS. Unlike
    series.item_words, month names are kept."""
    masked = content
    for rx in (_EMAIL, _PHONE, _MONEY, _PCT, _ID, _NUMBER):
        masked = rx.sub(" ", masked)
    out = set()
    for w in _WORD.findall(masked.lower()):
        w = re.sub(r"'s?$", "", w).strip("'-")
        if len(w) < 3 or w in _STOP:
            continue
        w = _stem(w)
        if w not in FILLER_WORDS:
            out.add(w)
    return frozenset(out)


def value_keys(
    content: str, subject: str | None = None, entities: list[str] | tuple[str, ...] = ()
) -> tuple[str | None, str | None]:
    """(subject_key, value_key) when the text holds exactly one labelled value, else (None, None).
    The subject key is JSON: the item words, the memory's subject and its linked entity ids
    (not the owner), all sorted."""
    found = [(kind, value, label) for kind, value, label in value_labels(content) if label]
    if len(found) != 1:
        return None, None
    kind, value, _label = found[0]
    key = {
        "words": sorted(item_words(content)),
        "subject": (subject or "").strip().lower(),
        "entities": sorted(set(entities) - {OWNER_ENTITY}),
    }
    return json.dumps(key, sort_keys=True), f"{kind}:{value.lower()}"


def _subjects_differ(a: str | None, b: str | None) -> bool:
    a, b = (a or "").strip().lower(), (b or "").strip().lower()
    return bool(a and b and a != b)


def _write_entities(store: MemoryStore, content: str, subject: str | None, tags: list[str],
                    entities: list[str] | None) -> list[str]:
    """The entity ids a write would be linked to: its explicit ones and the names in its text."""
    from recallkeeper_mcp.entities import EntityMatcher, memory_haystack, require_entities

    out = set()
    if entities:
        try:
            out.update(require_entities(store._conn, entities))
        except ValueError:
            out.update(entities)  # the write itself refuses an unknown entity
    out.update(EntityMatcher(store._conn).match(memory_haystack(content, subject, tags)))
    return sorted(out)


def _writer_may_see(store: MemoryStore, cand: Any, bot: str | None, client_id: str) -> bool:
    """Whether the writer may see the row a rejection was made from (hard rule 1: a tombstone of
    a row the writer may not see must act as if it did not exist). A row that was purged fails
    closed, like a receipt: it counts only for a privileged viewer on the fleet token."""
    from recallkeeper_mcp.sensitivity import resolve_viewer

    mid = cand["memory_id"]
    row = (
        store._conn.execute(
            "SELECT id, sensitivity, source_bot FROM memories WHERE id = ?", (mid,)
        ).fetchone()
        if mid
        else None
    )
    if row is None:
        return client_id == "fleet" and resolve_viewer(bot).privileged
    return store._can_view(row, bot, client_id)


def matching_rejection(
    store: MemoryStore,
    content_hash: str,
    content: str,
    subject: str | None,
    *,
    owner_words: bool,
    bot: str | None,
    client_id: str,
    entities: list[str] | None = None,
    tags: list[str] | None = None,
) -> Any | None:
    """The active rejection a write by `bot` through token `client_id` would repeat, or None.
    Only rejections of rows the writer may see count. `entities` are the write's explicit
    entities and `tags` its tags (for the names its text links to)."""
    conn = store._conn
    for cand in conn.execute(
        "SELECT * FROM rejected_values WHERE content_hash = ? AND removed_at IS NULL ORDER BY id",
        (content_hash,),
    ):
        old = _key(cand)
        if old is not None and _subjects_differ(old.get("subject"), subject):
            continue
        if _writer_may_see(store, cand, bot, client_id):
            return cand
    if owner_words:
        return None
    value_key = value_keys(content, subject)[1]
    if value_key is None:
        return None
    cands = conn.execute(
        "SELECT * FROM rejected_values WHERE value_key = ? AND removed_at IS NULL ORDER BY id", (value_key,)
    ).fetchall()
    if not cands:
        return None
    new_subject_key = value_keys(
        content, subject, _write_entities(store, content, subject, tags or [], entities)
    )[0]
    if new_subject_key is None:
        return None
    new = json.loads(new_subject_key)
    for cand in cands:
        old = _key(cand)
        if old is None or _subjects_differ(old.get("subject"), new["subject"]):
            continue
        if old.get("words") != new["words"] or old.get("entities", []) != new["entities"]:
            continue
        if _writer_may_see(store, cand, bot, client_id):
            return cand
    return None


def _key(cand: Any) -> dict[str, Any] | None:
    try:
        key = json.loads(cand["subject_key"]) if cand["subject_key"] else None
    except ValueError:
        return None
    return key if isinstance(key, dict) else None


def reject(
    store: MemoryStore, row: Any, *, reason: str, by: str, client_id: str, now: str
) -> str:
    """Write the tombstone for a forgotten row and its receipt, and return the tombstone's key.
    Inside the write transaction."""
    from recallkeeper_mcp import receipts

    linked = [r[0] for r in store._conn.execute(
        "SELECT entity_id FROM memory_entities WHERE memory_id = ? ORDER BY entity_id", (row["id"],)
    )]
    subject_key, value_key = value_keys(row["content"], row["subject"], linked)
    if subject_key is None:
        # No single labelled value: keep the subject, so an exact retype about another subject
        # is not refused.
        subject_key = json.dumps({"subject": (row["subject"] or "").strip().lower()}, sort_keys=True)
    key = receipts.new_key(f"rejection\x00{row['content_hash']}\x00{row['id']}")
    store._conn.execute(
        "INSERT INTO rejected_values (key, content_hash, subject_key, value_key, memory_id, reason, "
        "created_at, created_by, written_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (key, row["content_hash"], subject_key, value_key, row["id"], (reason or "")[:REASON_CHARS], now, by,
         client_id),
    )
    receipts.write_receipt(
        store, "value_rejected",
        "A value the owner said is wrong was retired. Bots cannot store it again.",
        memory_ids=[row["id"]], ref={"rejection_id": key, "memory_id": row["id"]},
        actor=client_id, now=now,
    )
    return key


def list_rejections(store: MemoryStore) -> list[dict[str, Any]]:
    """Every rejection (owner CLI). Keys and ids only; the memory text stays in the database.
    `id` is the number `recallkeeper rejected remove` takes; `key` is the rejection_id in receipts."""
    return [
        {
            "id": r["id"],
            "key": r["key"],
            "created_at": r["created_at"],
            "created_by": r["created_by"],
            "memory_id": r["memory_id"],
            "value_key": r["value_key"],
            "subject_key": r["subject_key"],
            "active": r["removed_at"] is None,
        }
        for r in store._conn.execute("SELECT * FROM rejected_values ORDER BY id")
    ]


def remove_rejection(store: MemoryStore, rejection_id: int, *, by: str, now: str) -> dict[str, Any]:
    """Lift one rejection (owner CLI), with a receipt. Inside the write transaction."""
    from recallkeeper_mcp.receipts import write_receipt

    row = store._conn.execute("SELECT * FROM rejected_values WHERE id = ?", (int(rejection_id),)).fetchone()
    if row is None:
        raise ValueError(f"No rejected value {rejection_id}")
    if row["removed_at"] is not None:
        raise ValueError(f"Rejected value {rejection_id} was already removed")
    store._conn.execute(
        "UPDATE rejected_values SET removed_at = ?, removed_by = ? WHERE id = ?", (now, by, row["id"])
    )
    rid = write_receipt(
        store, "rejection_removed", "The owner lifted a rejected value. Bots may store it again.",
        memory_ids=[row["memory_id"]] if row["memory_id"] else [],
        ref={"rejection_id": row["key"], "memory_id": row["memory_id"]}, actor=by, now=now,
    )
    return {"id": row["id"], "receipt_id": rid}


