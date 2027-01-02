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

import hashlib
import json
import re
from typing import Any, Literal, Mapping, NotRequired, TypedDict

from recallkeeper_mcp.scopes import ScopeError, parse_project

BubbleStatus = Literal["ok", "partial", "empty", "unavailable"]
BubbleMode = Literal["full", "unchanged"]

CURSOR_HEX_LEN = 16
_CURSOR_PLACEHOLDER = "0" * CURSOR_HEX_LEN
_BRANCH_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]{0,63}$")


def split_project_branch(project: str) -> tuple[str, str | None]:
    """Split `<project>` or `<project>@<branch>` into `(base_project, branch_or_None)`."""
    if not isinstance(project, str):
        raise ScopeError(f"Invalid project {project!r}.")
    text = project.strip()
    if not text:
        raise ScopeError("bubble needs a project.")
    if "@" not in text:
        base = parse_project(text)
        if base is None:
            raise ScopeError("bubble needs a project.")
        return base, None
    base_raw, branch_raw = text.split("@", 1)
    if "@" in branch_raw:
        raise ScopeError(f"Invalid project/branch {project!r}: multiple '@' separators.")
    if not base_raw.strip():
        raise ScopeError(f"Invalid project/branch {project!r}: project name must not be empty.")
    if not branch_raw or not branch_raw.strip():
        raise ScopeError(f"Invalid project/branch {project!r}: branch name must not be empty.")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in branch_raw):
        raise ScopeError(f"Invalid branch {branch_raw!r}: must not contain whitespace or control chars.")
    base = parse_project(base_raw)
    if base is None:
        raise ScopeError(f"Invalid project/branch {project!r}: project name must not be empty.")
    branch = branch_raw.lower()
    if (
        branch.startswith("/")
        or branch.endswith("/")
        or "//" in branch
        or ".." in branch.split("/")
        or not _BRANCH_RE.fullmatch(branch)
    ):
        raise ScopeError(
            f"Invalid branch {branch_raw!r}: use lowercase letters, digits, '.', '-', '_', and '/', "
            "1 to 64 characters without '..' or empty path segments."
        )
    return base, branch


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
    mode: BubbleMode
    cursor: str


MIN_BUDGET = 512
MAX_BUDGET = 8192
DEFAULT_BUDGET = 4096

# Tags that mark a project row as recorded resumption evidence, in the
# order a resuming agent needs them.
PRIORITY_TAGS = ("goal", "blocker", "failed-attempt", "rejected-path", "next-step")
# Bubble details also treat a current-state note as resumption evidence, right
# after the goal. Kept separate from PRIORITY_TAGS so project brief is unchanged.
BUBBLE_PRIORITY_TAGS = ("goal", "current-state", "blocker", "failed-attempt", "rejected-path", "next-step")
_HIGHER_PRIORITY_TAGS = frozenset({"goal", "current-state", "blocker", "failed-attempt", "rejected-path"})
# Cap pure next-step breadcrumbs (unless part of an active conflict) so old
# unfinished steps cannot crowd out current project evidence.
MAX_ACTIVE_NEXT_STEPS = 3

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


def empty_bubble(status: BubbleStatus, follow_up: str | None = None, *, cursor: str = "") -> BubbleV1:
    return {
        "version": 1,
        "status": status,
        "core": [],
        "details": [],
        "follow_up": follow_up,
        "mode": "full",
        "cursor": cursor,
    }


def item_fingerprint(item: Mapping[str, Any]) -> str:
    """SHA-256 fingerprint covering every field rendered on a BubbleItem."""
    payload: dict[str, Any] = {
        "kind": str(item.get("kind") or ""),
        "provenance": item.get("provenance"),
        "source": str(item.get("source") or ""),
        "tags": [str(t) for t in (item.get("tags") or [])],
        "text": str(item.get("text") or ""),
        "unresolved": bool(item.get("unresolved", False)),
        "when": item.get("when"),
    }
    if "expires_at" in item and item.get("expires_at") is not None:
        payload["expires_at"] = str(item["expires_at"])
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def bubble_cursor(view: Mapping[str, Any], *, project: str, topic: str, client_id: str) -> str:
    """16-hex content cursor over the full rendered view, or '' when unavailable."""
    if view.get("status") == "unavailable":
        return ""
    payload = {
        "client_id": client_id,
        "compiler": "bubble-v2",
        "core": [item_fingerprint(i) for i in (view.get("core") or []) if isinstance(i, Mapping)],
        "details": [item_fingerprint(i) for i in (view.get("details") or []) if isinstance(i, Mapping)],
        "follow_up": view.get("follow_up"),
        "project": project,
        "status": view.get("status"),
        "topic": topic,
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:CURSOR_HEX_LEN]


def parse_since(since: str | None) -> str | None:
    """Validate a caller-supplied 16-hex bubble cursor; invalid values become None."""
    if since is None or not isinstance(since, str):
        return None
    text = since.strip().lower()
    if len(text) != CURSOR_HEX_LEN or any(c not in "0123456789abcdef" for c in text):
        return None
    return text


def unchanged_bubble(full: BubbleV1) -> BubbleV1:
    """Empty retention response matching the caller's prior cursor and status."""
    return {
        "version": 1,
        "status": full["status"],
        "core": [],
        "details": [],
        "follow_up": None,
        "mode": "unchanged",
        "cursor": full["cursor"],
    }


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


def prune_stale_next_steps(
    details: list[tuple[str, BubbleItem, str | None]],
    unresolved_ids: set[str] | frozenset[str],
    *,
    max_active: int = MAX_ACTIVE_NEXT_STEPS,
) -> list[tuple[str, BubbleItem, str | None]]:
    """Keep at most `max_active` pure next-step breadcrumbs unless unresolved.

    Rows carrying a higher-priority tag (goal, blocker, failed-attempt,
    rejected-path) or flagged unresolved are never pruned.
    """
    out: list[tuple[str, BubbleItem, str | None]] = []
    kept_steps = 0
    for entry in details:
        mid, item, _subject = entry
        tags = set(item["tags"])
        is_pure_next = "next-step" in tags and not (_HIGHER_PRIORITY_TAGS & tags)
        if is_pure_next and mid not in unresolved_ids:
            if kept_steps >= max_active:
                continue
            kept_steps += 1
        out.append(entry)
    return out


def _follow_up(
    status: BubbleStatus,
    project: str,
    topic: str,
    denied: frozenset[str],
    unresolved: bool,
    evidence_omitted: bool,
    has_review_card: bool = False,
) -> str | None:
    """One bounded follow-up naming a tool the caller may still use.

    Control characters are dropped from the echoed topic, so the string
    stays printable and short however the topic was spelled. A partial
    bubble caused only by a denied tool says nothing about evidence
    fitting, so it gets no follow-up unless an open review card is permitted.
    """
    clean = " ".join("".join(c for c in topic if c.isprintable() or c == " ").split())
    shown = clean[:_FOLLOW_TOPIC_CHARS]
    about = f" on '{shown}'" if shown else ""
    card_allowed = has_review_card and "review_cards" not in denied
    if status == "partial":
        if evidence_omitted and "recall" not in denied:
            if card_allowed:
                return (
                    f"Run recall{about} in project '{project}' for the evidence that did not fit, "
                    "and review_cards for open conflicts."
                )
            return f"Run recall{about} in project '{project}' for the evidence that did not fit."
        if card_allowed:
            return f"Run review_cards in project '{project}' to resolve the open conflict."
        if unresolved and "recall" not in denied and "ask" not in denied:
            return f"Run ask{about} in project '{project}' to review the unresolved evidence."
        return None
    if card_allowed:
        if "recall" not in denied and "ask" not in denied:
            return f"Run review_cards or ask{about} in project '{project}' to review the unresolved evidence."
        return f"Run review_cards in project '{project}' to resolve the open conflict."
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
    client_id: str = "",
    has_review_card: bool = False,
) -> BubbleV1:
    """Pack whole items, core shown first, while the compact JSON fits.

    Details are reserved about half the budget: details are offered up to
    half first, core then takes what they left, and details take anything
    core left unused. Either side may use space the other leaves empty.

    Each candidate is its memory id beside its item; an item whose id is
    in `unresolved_ids` is packed already marked, so the flag's size is
    counted, and it stays marked even when the row it disagrees with was
    itself left out. Items are never cut in half: what does not fit makes
    the status partial and the follow-up name a focused lookup. Space for
    `mode` and the 16-hex `cursor` is reserved during packing so stamping
    the final cursor never pushes the response past `budget`.
    """
    card_allowed = has_review_card and "review_cards" not in denied
    if card_allowed:
        min_hint: str | None = (
            "Run recall and review_cards." if "recall" not in denied else "Run review_cards."
        )
    else:
        min_hint = "Run recall." if "recall" not in denied else None
    packed_core: list[BubbleItem] = []
    packed_details: list[BubbleItem] = []

    def attempt(core_items: list[BubbleItem], detail_items: list[BubbleItem]) -> BubbleV1:
        return {
            "version": 1, "status": "partial",
            "core": core_items, "details": detail_items, "follow_up": min_hint,
            "mode": "full", "cursor": _CURSOR_PLACEHOLDER,
        }

    def fits(core_items: list[BubbleItem], detail_items: list[BubbleItem]) -> bool:
        return compact_size(attempt(core_items, detail_items)) <= budget

    # Details are promised about half the budget. The line is halfway between
    # the empty envelope and the budget, measured on the response that holds
    # only that side, so the shared envelope is not counted twice.
    half_line = (compact_size(attempt([], [])) + budget) / 2

    def greedy(
        group: list[tuple[str, BubbleItem]],
        packed: list[BubbleItem],
        other: list[BubbleItem],
        *,
        is_core: bool,
        cap_half: bool,
    ) -> list[BubbleItem]:
        # Whole items only; a later, smaller item may still fit after a
        # larger one was skipped, as before.
        for cid, item in group:
            if any(item is done for done in packed):
                continue
            item["unresolved"] = cid in unresolved_ids
            trial = [*packed, item]
            core_t, detail_t = (trial, other) if is_core else (other, trial)
            if not fits(core_t, detail_t):
                continue
            if cap_half and compact_size(attempt(trial, []) if is_core else attempt([], trial)) > half_line:
                continue
            packed = trial
        return packed

    # 1. Details take up to their half first, so a long core cannot crowd them out.
    packed_details = greedy(details, [], [], is_core=False, cap_half=bool(core))
    # 2. Core takes whatever details left, which is all of it when details are small.
    packed_core = greedy(core, [], packed_details, is_core=True, cap_half=False)
    # 3. Details take anything core left unused.
    packed_details = greedy(details, packed_details, packed_core, is_core=False, cap_half=False)
    if len(packed_core) < len(core) or len(packed_details) < len(details):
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
            "mode": "full",
            "cursor": _CURSOR_PLACEHOLDER,
        }

    def finalize(out: BubbleV1) -> BubbleV1:
        out["cursor"] = bubble_cursor(out, project=project, topic=topic, client_id=client_id)
        return out

    while True:
        follow = _follow_up(
            status_now(), project, topic, denied, bool(unresolved_ids), incomplete,
            has_review_card=has_review_card,
        )
        out = render(follow)
        if compact_size(out) <= budget:
            return finalize(out)
        # Shrink the follow-up before touching any item: a fitting
        # critical rule is never evicted to keep a long hint. The
        # minimum hint is already reserved, so this fits unless the
        # items alone are over budget.
        short = min_hint if status_now() == "partial" else None
        if follow is not None and follow != short:
            out = render(short)
            if compact_size(out) <= budget:
                return finalize(out)
        if out["follow_up"] is not None:
            out = render(None)
            if compact_size(out) <= budget:
                return finalize(out)
        if not packed_core and not packed_details:
            return finalize(render(None))
        if packed_details:
            packed_details.pop()
        else:
            packed_core.pop()
        incomplete = True
