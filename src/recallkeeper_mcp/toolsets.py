"""Which MCP tools a server registers, chosen with RECALLKEEPER_TOOLSETS.

Every connecting agent loads the name, description and schema of every registered tool into
its context on every connect, so a tool that an agent never calls still costs it tokens. The
server therefore registers a small core set by default, and the rest are opt-in groups:

  core     brief, ask, recall, remember, supersede, forget (always on)
  review   review cards, the review queue, the audit, feedback, receipts and undo
  browse   decisions, history, about, timeline, entities, bots
  admin    add_entity, update_entity, ingest, set_sensitivity, stats
  bubbles  bubble (project handoff; off unless named, and included in all)

RECALLKEEPER_TOOLSETS is `all` or a comma list of group names (`core,review`). Core is always
included. An unknown name is an error, never a silent fall back.

This chooses what is offered, not what is allowed: a token's policy (`tools_denied`, read-only)
still applies to every registered tool.
"""

from __future__ import annotations

from recallkeeper_mcp.client_policy import KNOWN_TOOLS

TOOLSETS_ENV = "TOOLSETS"

TOOLSETS: dict[str, frozenset[str]] = {
    "core": frozenset({"brief", "ask", "recall", "remember", "supersede", "forget"}),
    "review": frozenset(
        {
            "review_cards", "answer_card", "review_queue", "resolve_review", "run_audit",
            "feedback", "receipts", "undo",
        }
    ),
    "browse": frozenset({"decisions", "history", "about", "timeline", "entities", "bots"}),
    "admin": frozenset({"add_entity", "update_entity", "ingest", "set_sensitivity", "stats"}),
    "bubbles": frozenset({"bubble"}),
}

ALL_TOOLS: frozenset[str] = frozenset().union(*TOOLSETS.values())
CORE_TOOLS: frozenset[str] = TOOLSETS["core"]
DEFAULT_TOOLSETS = "core"

assert ALL_TOOLS == KNOWN_TOOLS, sorted(ALL_TOOLS ^ KNOWN_TOOLS)


class ToolsetError(ValueError):
    """RECALLKEEPER_TOOLSETS names a group that does not exist."""


def parse_toolsets(value: str | None) -> frozenset[str]:
    """The tool names to register for a RECALLKEEPER_TOOLSETS value (None or blank: core)."""
    text = (value or DEFAULT_TOOLSETS).strip().lower()
    names = [part.strip() for part in text.split(",") if part.strip()]
    if not names:
        names = [DEFAULT_TOOLSETS]
    tools = set(CORE_TOOLS)
    for name in names:
        if name == "all":
            return ALL_TOOLS
        if name not in TOOLSETS:
            raise ToolsetError(
                f"Unknown toolset {name!r} in RECALLKEEPER_TOOLSETS. "
                f"Use all, or a comma list of: {', '.join(TOOLSETS)}."
            )
        tools |= TOOLSETS[name]
    return frozenset(tools)


def toolsets_of(tools: frozenset[str]) -> list[str]:
    """The group names fully covered by `tools`, in the order of TOOLSETS (for display)."""
    return [name for name, members in TOOLSETS.items() if members <= tools]


# MCP tool annotations: (read_only, destructive, idempotent). A client may use them to let a
# read through without a prompt and to confirm a call that replaces or removes something.
# They are hints only; every call is still checked against the caller's token policy.
# destructive means the call can replace, hide or remove something an agent relied on, even
# when history keeps the old row (supersede, forget). Additive writes are not destructive.
TOOL_HINTS: dict[str, tuple[bool, bool, bool]] = {
    # reads
    "brief": (True, False, True),
    "ask": (True, False, True),
    "recall": (True, False, True),
    "bubble": (True, False, True),
    "decisions": (True, False, True),
    "history": (True, False, True),
    "about": (True, False, True),
    "timeline": (True, False, True),
    "entities": (True, False, True),
    "bots": (True, False, True),
    "stats": (True, False, True),
    "review_queue": (True, False, True),
    "review_cards": (True, False, True),
    "receipts": (True, False, True),
    # additive writes (an exact repeat of remember or ingest returns what is stored)
    "remember": (False, False, True),
    "ingest": (False, False, True),
    "add_entity": (False, False, False),
    "feedback": (False, False, False),
    "run_audit": (False, False, False),
    "resolve_review": (False, False, False),
    # writes that replace, hide or remove
    "supersede": (False, True, False),
    "forget": (False, True, False),
    "answer_card": (False, True, False),
    "update_entity": (False, True, False),
    "set_sensitivity": (False, True, False),
    "undo": (False, True, False),
}

assert set(TOOL_HINTS) == ALL_TOOLS, sorted(set(TOOL_HINTS) ^ ALL_TOOLS)
