"""Enforce per-client policy on MCP tool calls."""

from __future__ import annotations

import contextvars
import logging
from typing import Iterator
from contextlib import contextmanager

from mcp.server.auth.middleware.auth_context import get_access_token

from recallkeeper_mcp.bots import require_bot
from recallkeeper_mcp.provenance import default_provenance, normalize_provenance
from recallkeeper_mcp.client_policy import ClientPolicy, get_policy

logger = logging.getLogger(__name__)

_policy_override: contextvars.ContextVar[ClientPolicy | None] = contextvars.ContextVar(
    "policy_override", default=None
)

MUTATOR_TOOLS = frozenset(
    {
        "remember",
        "supersede",
        "forget",
        "add_entity",
        "update_entity",
        "ingest",
        "run_audit",
        "resolve_review",
        "answer_card",
        "set_sensitivity",
        "undo",
        "feedback",
    }
)


# The client a process-local transport acts as. Only the stdio server sets it: there the
# caller is whoever started this process on their own machine, so there is no bearer token to
# read a client id from. It stays None under HTTP, where every call must carry a token.
_local_client_id: str | None = None


def set_local_client(client_id: str | None) -> None:
    """Bind tool calls that carry no token to one installed client policy (stdio only)."""
    global _local_client_id
    _local_client_id = client_id


def try_current_policy() -> ClientPolicy | None:
    """Return the active caller's policy, or None when no authenticated client is bound."""
    override = _policy_override.get()
    if override is not None:
        return override
    token = get_access_token()
    if token is not None and token.client_id:
        try:
            return get_policy(token.client_id)
        except RuntimeError:
            return None
    if _local_client_id is not None:
        try:
            return get_policy(_local_client_id)
        except RuntimeError:
            return None
    return None


def effective_tools(registered: frozenset[str], policy: ClientPolicy | None) -> frozenset[str]:
    """The tools visible and callable for `policy` on a server offering `registered`."""
    if policy is None:
        return registered
    tools = registered
    allowed = policy.allowed_tools
    if allowed is not None:
        tools = tools & allowed
    return tools - policy.tools_denied


def get_current_policy() -> ClientPolicy:
    override = _policy_override.get()
    if override is not None:
        return override
    token = get_access_token()
    if token is not None and token.client_id:
        return get_policy(token.client_id)
    if _local_client_id is not None:
        return get_policy(_local_client_id)
    raise PermissionError("No authenticated client: tool call has no token context")


@contextmanager
def policy_test_override(policy: ClientPolicy) -> Iterator[None]:
    token = _policy_override.set(policy)
    try:
        yield
    finally:
        _policy_override.reset(token)


def log_tool_call(tool_name: str, client_id: str) -> None:
    logger.info("mcp tool=%s client_id=%s", tool_name, client_id)


def enforce_write(policy: ClientPolicy, tool_name: str) -> None:
    if tool_name in MUTATOR_TOOLS and not policy.write:
        raise ValueError(
            f"Token client {policy.client_id!r} is read-only; tool {tool_name!r} is not allowed."
        )


def enforce_tool_denied(policy: ClientPolicy, tool_name: str) -> None:
    allowed = policy.allowed_tools
    if tool_name in policy.tools_denied or (allowed is not None and tool_name not in allowed):
        raise ValueError(
            f"Token client {policy.client_id!r} may not call tool {tool_name!r}."
        )


def resolve_as_bot(policy: ClientPolicy, as_bot: str | None) -> str | None:
    if policy.client_id == "fleet":
        return as_bot if as_bot is None or not str(as_bot).strip() else require_bot(as_bot, "as_bot")
    if as_bot is not None and str(as_bot).strip():
        return require_bot(as_bot, "as_bot")
    if not policy.allowed_bots:
        return None
    return sorted(policy.allowed_bots)[0]


def enforce_allowed_bot(policy: ClientPolicy, bot: str | None, field: str) -> None:
    if bot is None or not str(bot).strip():
        return
    canon = require_bot(bot, field)
    if canon not in policy.allowed_bots:
        allowed = ", ".join(sorted(policy.allowed_bots))
        raise ValueError(
            f"Token client {policy.client_id!r} may not use {field}={bot!r}; "
            f"allowed bots: {allowed}."
        )


def strip_owner_words_if_needed(
    policy: ClientPolicy,
    provenance: str | None,
    source_bot: str | None = None,
    source_ref: str | None = None,
) -> str | None:
    """The provenance a write keeps under the token's policy. owner_words needs a token that
    may write the owner's words (owner_words, or role admin/approver with write), or one that
    may quote the owner (owner_quotes) together with a non-blank source_ref. Anything else is
    stored as bot_inferred."""
    may_owner = bool(policy.owner_words or (policy.write and policy.role in ("admin", "approver")))
    provenance = normalize_provenance(provenance)
    if provenance is None or not str(provenance).strip():
        if source_bot is not None:
            bot = require_bot(source_bot, "source_bot")
            if default_provenance(bot) == "owner_words" and not may_owner:
                return "bot_inferred"
        return None
    if provenance == "owner_words" and not may_owner:
        if policy.owner_quotes and isinstance(source_ref, str) and source_ref.strip():
            return provenance
        return "bot_inferred"
    return provenance


def begin_tool(tool_name: str, *, write: bool = False) -> ClientPolicy:
    policy = get_current_policy()
    log_tool_call(tool_name, policy.client_id)
    enforce_tool_denied(policy, tool_name)
    if write:
        enforce_write(policy, tool_name)
    return policy

def effective_teams(policy: ClientPolicy) -> frozenset[str] | None:
    """Teams a policy may access (None means unrestricted).

    Fleet keeps ``teams=None``. Any non-fleet policy that restricts ``projects`` while
    omitting ``teams`` fails closed (``frozenset()``) so pre-v0.5.0 project-scoped tokens
    cannot access ``team`` scopes unintentionally. Unscoped non-fleet tokens keep ``None``.
    """
    if policy.client_id == "fleet":
        return policy.teams
    if policy.teams is not None:
        return policy.teams
    if policy.projects is not None:
        return frozenset()
    return None


def enforce_team_access(policy: ClientPolicy, team: str | None) -> str | None:
    """Validate `team` slug and enforce `policy.teams` (fail-closed for project-scoped tokens)."""
    from recallkeeper_mcp.scopes import ScopeError, parse_team

    if team is None or not str(team).strip():
        return None
    raw = str(team).strip().lower()
    if raw.startswith("team:"):
        raw = raw[5:]
    if not raw:
        raise ScopeError("Team name must not be empty.")
    slug = parse_team(raw, "team")
    allowed_teams = effective_teams(policy)
    if slug is not None and allowed_teams is not None and slug not in allowed_teams:
        allowed = ", ".join(sorted(allowed_teams)) or "none"
        raise ValueError(
            f"Token client {policy.client_id!r} may not use team {slug!r}; "
            f"allowed teams: {allowed}."
        )
    return slug


def resolve_project(policy: ClientPolicy, project: str | None) -> str | None:
    """The project a call works in: the one it names, else the token's only project.

    Values starting with ``team:`` validate against ``policy.teams`` instead of
    ``policy.projects``. A token limited to projects (its policy's `projects`) may only
    name those. Fails before any read or write, so a refused project or team never shows
    whether it has memories.
    """
    from recallkeeper_mcp.scopes import parse_project

    if project is not None and str(project).strip().lower().startswith("team:"):
        slug = enforce_team_access(policy, project)
        return f"team:{slug}" if slug is not None else None
    name = parse_project(project) or policy.default_project
    if name is not None and policy.projects is not None and name not in policy.projects:
        allowed = ", ".join(sorted(policy.projects)) or "none"
        raise ValueError(
            f"Token client {policy.client_id!r} may not use project {name!r}; "
            f"allowed projects: {allowed}."
        )
    return name
