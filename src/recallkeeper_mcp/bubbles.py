"""The BubbleV1 contract: one compact, budgeted bundle of project memory.

A bubble is the managed replacement for a brief when an agent resumes a
project: stable owner rules and decisions first (the core), then the
project evidence that matches the current task (the details). The store
selects and ranks the rows; this module holds the pure parts: the shape,
one item's rendering, when a shared rule applies to a project, and the
packing of whole items into the budget.

Nothing in an item identifies a memory: no id, no source reference and no
entity metadata is carried, only the text, its kind, who said it, its
provenance, when it was written, and its expiry when it has one.
"""

from __future__ import annotations

import json
from typing import Any, Literal, Mapping, NotRequired, TypedDict

BubbleStatus = Literal["ok", "partial", "empty", "unavailable"]


class BubbleItem(TypedDict):
    text: str
    kind: str
    source: str
    provenance: str | None
    when: str | None
    tags: list[str]
    unresolved: bool
    expires_at: NotRequired[str]


class BubbleV1(TypedDict):
    version: Literal[1]
    status: BubbleStatus
    core: list[BubbleItem]
    details: list[BubbleItem]
    follow_up: str | None


MIN_BUDGET = 512
MAX_BUDGET = 8192
DEFAULT_BUDGET = 4096

# Tags that mark a project row as recorded resumption evidence, in the
# order a resuming agent needs them.
PRIORITY_TAGS = ("goal", "blocker", "failed-attempt", "next-step")

_FOLLOW_TOPIC_CHARS = 48


def clamp_budget(budget: int) -> int:
    """The budget in characters, held to the BubbleV1 range."""
    try:
        value = int(budget)
    except (TypeError, ValueError):
        raise ValueError(f"budget must be a number of characters, got {budget!r}.") from None
    return max(MIN_BUDGET, min(MAX_BUDGET, value))


def compact_size(value: Any) -> int:
    """The size of `value` as compact JSON, in characters."""
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def empty_bubble(status: BubbleStatus, follow_up: str | None = None) -> BubbleV1:
    return {"version": 1, "status": status, "core": [], "details": [], "follow_up": follow_up}


def _get(row: Any, key: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(key)
    try:
        return row[key]
    except (KeyError, IndexError):
        return None


def item_from_row(row: Any) -> BubbleItem:
    """One output item from a memory row (a sqlite row or a recall item).

    The internal id, source reference, subject, scope and match metadata
    of the row never reach the item. Its expiry does, when it has one, so
    a native loader can tell when the item stops being current.
    """
    raw_tags = _get(row, "tags")
    if isinstance(raw_tags, str):
        try:
            raw_tags = json.loads(raw_tags)
        except ValueError:
            raw_tags = []
    tags = [str(t) for t in raw_tags] if isinstance(raw_tags, (list, tuple)) else []
    kind = str(_get(row, "kind") or "fact")
    if _get(row, "note"):
        kind = "note"
    item: BubbleItem = {
        "text": str(_get(row, "content") or ""),
        "kind": kind,
        "source": str(_get(row, "source_bot") or ""),
        "provenance": _get(row, "provenance"),
        "when": _get(row, "created_at"),
        "tags": tags,
        "unresolved": False,
    }
    expires = _get(row, "expires_at")
    if expires:
        item["expires_at"] = str(expires)
    return item


def _follow_up(
    status: BubbleStatus,
    project: str,
    topic: str,
    denied: frozenset[str],
    unresolved: bool,
    evidence_omitted: bool,
) -> str | None:
    """One bounded follow-up naming a tool the caller may still use.

    Control characters are dropped from the echoed topic, so the string
    stays printable and short however the topic was spelled. A partial
    bubble caused only by a denied tool says nothing about evidence
    fitting, so it gets no follow-up.
    """
    clean = " ".join("".join(c for c in topic if c.isprintable() or c == " ").split())
    shown = clean[:_FOLLOW_TOPIC_CHARS]
    about = f" on '{shown}'" if shown else ""
    if status == "partial":
        if evidence_omitted and "recall" not in denied:
            return f"Run recall{about} in project '{project}' for the evidence that did not fit."
        return None
    if unresolved and "recall" not in denied and "ask" not in denied:
        return f"Run ask{about} in project '{project}' to review the unresolved evidence."
    return None


def pack_bubble(
    core: list[tuple[str, BubbleItem]],
    details: list[tuple[str, BubbleItem]],
    budget: int,
    *,
    incomplete: bool,
    has_candidates: bool,
    unresolved_ids: frozenset[str] | set[str],
    project: str,
    topic: str,
    denied: frozenset[str],
    limited_by_denial: bool = False,
) -> BubbleV1:
    """Pack whole items, core first, while the compact JSON fits.

    Each candidate is its memory id beside its item; an item whose id is
    in `unresolved_ids` is packed already marked, so the flag's size is
    counted, and it stays marked even when the row it disagrees with was
    itself left out. Items are never cut in half: what does not fit makes
    the status partial and the follow-up name a focused lookup.
    """
    min_hint = "Run recall." if "recall" not in denied else None
    packed_core: list[BubbleItem] = []
    packed_details: list[BubbleItem] = []
    for is_core, group in ((True, core), (False, details)):
        for cid, item in group:
            item["unresolved"] = cid in unresolved_ids
            trial_core = [*packed_core, item] if is_core else packed_core
            trial_details = packed_details if is_core else [*packed_details, item]
            # Packing reserves the minimum hint's space, so the final
            # follow-up can never be the reason an item was left out.
            attempt: BubbleV1 = {
                "version": 1, "status": "partial" if incomplete else "ok",
                "core": trial_core, "details": trial_details, "follow_up": min_hint,
            }
            if compact_size(attempt) <= budget:
                (packed_core if is_core else packed_details).append(item)
            else:
                incomplete = True

    def status_now() -> BubbleStatus:
        if not packed_core and not packed_details:
            return "partial" if has_candidates or incomplete or limited_by_denial else "empty"
        return "partial" if incomplete or limited_by_denial else "ok"

    def render(follow_up: str | None) -> BubbleV1:
        return {
            "version": 1,
            "status": status_now(),
            "core": packed_core,
            "details": packed_details,
            "follow_up": follow_up,
        }

    while True:
        follow = _follow_up(status_now(), project, topic, denied, bool(unresolved_ids), incomplete)
        out = render(follow)
        if compact_size(out) <= budget:
            return out
        # Shrink the follow-up before touching any item: a fitting
        # critical rule is never evicted to keep a long hint. The
        # minimum hint is already reserved, so this fits unless the
        # items alone are over budget.
        short = min_hint if status_now() == "partial" else None
        if follow is not None and follow != short:
            out = render(short)
            if compact_size(out) <= budget:
                return out
        if out["follow_up"] is not None:
            out = render(None)
            if compact_size(out) <= budget:
                return out
        if not packed_core and not packed_details:
            return render(None)
        if packed_details:
            packed_details.pop()
        else:
            packed_core.pop()
        incomplete = True
