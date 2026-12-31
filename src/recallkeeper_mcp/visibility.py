"""Who may read which memories, expressed once.

The visibility rule was implemented three times in `store.py`: as a SQL fragment
(`_visible_clause`), as a per-row check (`_can_view`), and as a reporting variant
(`_report_clause`). Three copies of one rule is how the entity-metadata leak happened: the
count was scoped by one copy while the name and description went out unscoped.

The rule itself is small. A caller may read a memory when either

- its sensitivity is one of the classes the caller may read, or
- the caller wrote it (matched against every slug that author has had).

A second gate follows it: the memory's scope (shared, private, project or session), decided
by `scopes.ScopeRule`, which this module builds for the same caller (see scopes.py).

Everything else in this module exists to express that in the shape each caller needs. The
adapters in `store.py` render a `VisibilityScope` into SQL or apply it to a row; they no
longer decide anything themselves.

Two distinctions are load-bearing and must not be collapsed:

- **The token is the boundary, not `as_bot`.** `as_bot` is an honour system (the server cannot
  prove who is calling), so a restricted *client* is limited by its policy while the fleet
  token, which is the owner's own credential, is not.
- **Reports are not reads.** Fleet keeps full counts in reports (`/health` and `stats` depend
  on them), while every other client only counts rows it may read. A read path must never use
  the report rule.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from recallkeeper_mcp.bots import author_match_slugs
from recallkeeper_mcp.scopes import ScopeRule, current_call_scope
from recallkeeper_mcp.sensitivity import RESTRICTED, resolve_viewer
from recallkeeper_mcp.site_profile import current_profile

# A bot id, as stored and accepted in `as_bot`.
_BOT_RE = re.compile(r"[a-z0-9-]+")

FLEET_CLIENT_ID = "fleet"


def _checked_bot(viewer: str | None) -> str | None:
    """The viewer's canonical bot id, rejecting anything that is not a plausible slug."""
    bot = resolve_viewer(viewer).bot
    if bot is not None and not _BOT_RE.fullmatch(bot):
        raise ValueError("Invalid as_bot")
    return bot


@dataclass(frozen=True)
class VisibilityScope:
    """What one caller may read, as data rather than as SQL."""

    classes: tuple[str, ...]
    authors: tuple[str, ...] = ()
    restricted: bool = False
    reasons: tuple[str, ...] = field(default=(), compare=False)
    # The scope gate (None: no gate, for a fleet report). Applied after the sensitivity rule.
    rule: ScopeRule | None = None

    @property
    def sees_everything(self) -> bool:
        """No sensitivity class is hidden from this caller (the scope gate is separate)."""
        return not self.restricted and not self.classes and not self.authors

    def allows(self, sensitivity: str, source_bot: str | None) -> bool:
        """The rule, applied to one row. This is the only place it is decided."""
        if not self.restricted:
            return True
        if sensitivity in self.classes:
            return True
        return source_bot is not None and source_bot in self.authors

    def sql_fragment(self, alias: str = "m") -> tuple[str, list[object]]:
        """`(leading AND clause, params)` for a query whose memories table uses `alias`.

        Returns `("", [])` when nothing is hidden, so a privileged caller pays nothing.
        """
        if self.sees_everything:
            return "", []
        parts: list[str] = []
        params: list[object] = []
        if self.classes:
            marks = ",".join("?" * len(self.classes))
            parts.append(f"{alias}.sensitivity IN ({marks})")
            params.extend(self.classes)
        if self.authors:
            marks = ",".join("?" * len(self.authors))
            parts.append(f"{alias}.source_bot IN ({marks})")
            params.extend(self.authors)
        return f" AND ({' OR '.join(parts)})", params


def _projects_of(client_id: str) -> frozenset[str] | None:
    """The projects a token may read (None: any). Fleet without an installed policy: any."""
    from recallkeeper_mcp.client_policy import get_policy

    try:
        return get_policy(client_id).projects
    except RuntimeError:
        if client_id == FLEET_CLIENT_ID:
            return None
        raise


def _teams_of(client_id: str) -> frozenset[str] | None:
    """The teams a token may read (None: any). Fleet without an installed policy: any.

    A non-fleet policy narrowed to `projects` without explicit `teams` fails closed to
    `frozenset()` while unscoped non-fleet policies keep `None`.
    """
    from recallkeeper_mcp.client_policy import get_policy

    try:
        policy = get_policy(client_id)
    except RuntimeError:
        if client_id == FLEET_CLIENT_ID:
            return None
        raise
    teams = getattr(policy, "teams", None)
    if client_id != FLEET_CLIENT_ID and teams is None and policy.projects is not None:
        return frozenset()
    return teams


def _rule_for(bot: str | None, client_id: str) -> ScopeRule:
    readers = tuple(author_match_slugs(bot)) if bot is not None else ()
    return ScopeRule(
        readers=readers,
        owner=bot is not None and bot == current_profile().owner_id,
        projects=_projects_of(client_id),
        call=current_call_scope(),
        teams=_teams_of(client_id),
    )


def scope_for(viewer: str | None, client_id: str) -> VisibilityScope:
    """The scope for one caller.

    Fleet is privileged by `as_bot`: the privileged viewers (the owner, the server's own bot
    and each bot the site profile marks privileged) see every row.
    Any other `as_bot` on the fleet token sees normal rows plus its own. A non-fleet client is
    bound by its policy's `sensitivity_read` plus its own writes.
    """
    bot = _checked_bot(viewer)
    rule = _rule_for(bot, client_id)

    if client_id == FLEET_CLIENT_ID:
        if bot in current_profile().privileged_viewers():
            return VisibilityScope(classes=(), restricted=False, rule=rule)
        authors = tuple(author_match_slugs(bot)) if bot is not None else ()
        return VisibilityScope(classes=("normal",), authors=authors, restricted=True, rule=rule)

    from recallkeeper_mcp.client_policy import get_policy

    policy = get_policy(client_id)
    classes = ("normal", *sorted(policy.sensitivity_read))
    authors = tuple(author_match_slugs(bot)) if bot is not None else ()
    return VisibilityScope(classes=classes, authors=authors, restricted=True, rule=rule)


def report_scope_for(viewer: str | None, client_id: str) -> VisibilityScope:
    """The scope for a count or an entity listing.

    Fleet is deliberately unfiltered here: `/health` and the stats tool report whole-database
    figures for the owner, and a report is not a read (scopes included). Every other client only
    counts what it may read.
    """
    if client_id == FLEET_CLIENT_ID:
        return VisibilityScope(classes=(), restricted=False)
    return scope_for(viewer, client_id)


def restricted_classes() -> tuple[str, ...]:
    """The sensitivity classes that are hidden by default (used by tests and docs)."""
    return RESTRICTED
