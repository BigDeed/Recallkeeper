"""Memory scopes: who a memory is for, on top of who may read its sensitivity class.

Every memory has one scope:

  shared   every caller who may read its sensitivity class (all rows before scopes existed)
  private  the agent that wrote it, and the owner
  project  callers working in that project, on a token allowed that project
  session  the agent that wrote it (and the owner), in that session only; it expires

The scope is a second gate after the sensitivity rule in visibility.py, never a replacement:
a private medical row is still medical. Like that rule it is decided once, here, and the store
only renders it.

Two kinds of read are distinguished, on purpose:

- **Access** (who may ever read a row) applies everywhere, lookups by id included: a private
  or session row only to its writer and the owner, a project row only on a token allowed that
  project, and never after it expires.
- **Narrowing** (which rows a listing shows) applies to searches and lists only: a project row
  is listed only when the call names that project, and a session row only when the call names
  that session. A lookup by id (history, supersede, forget) skips narrowing, because the caller
  already found the row through a listing that showed it.

The call's project and session travel in a context variable (`call_scope`), set by the MCP tool
wrappers from their arguments, so the store's many read paths need no new parameters. Code
outside a tool call (the CLI, the nightly jobs) has no project or session, so it lists shared
and private rows only.

Identity comes from the token, not from what an agent claims: a per-agent token may only act
as the bots in its `allowed_bots`, so private and session rows written through one are really
that agent's. The primary (fleet) token may act as any bot unless its own policy narrows
`allowed_bots`, so on that token private scope is only as strong as the agents' honesty.
"""

from __future__ import annotations

import contextvars
import re
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Mapping

SCOPES = ("shared", "private", "project", "session")
SHARED = "shared"

# Session memory expires this many hours after it is written unless the write says otherwise
# (RECALLKEEPER_SESSION_TTL_HOURS for the server).
DEFAULT_SESSION_TTL_HOURS = 24.0
# The longest expiry a write may ask for (a year and a day).
MAX_TTL_HOURS = 24.0 * 366

_PROJECT_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_SESSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


class ScopeError(ValueError):
    """A scope, project, session or expiry argument that cannot be used."""


def parse_scope(value: str | None) -> str | None:
    if value is None or not str(value).strip():
        return None
    scope = str(value).strip().lower()
    if scope not in SCOPES:
        raise ScopeError(f"Unknown scope {value!r}. Use one of: {', '.join(SCOPES)}.")
    return scope


def parse_project(value: str | None, field: str = "project") -> str | None:
    """A project name: lowercase letters, digits, dot, dash and underscore, up to 64."""
    if value is None or not str(value).strip():
        return None
    name = str(value).strip().lower()
    if not _PROJECT_RE.fullmatch(name):
        raise ScopeError(
            f"Invalid {field} {value!r}: use lowercase letters, digits, '.', '-' and '_', "
            "1 to 64 characters, starting with a letter or digit."
        )
    return name


def parse_session(value: str | None) -> str | None:
    """A session id as the agent's runtime gives it (letters, digits, . _ : -), up to 128."""
    if value is None or not str(value).strip():
        return None
    sid = str(value).strip()
    if not _SESSION_RE.fullmatch(sid):
        raise ScopeError(
            f"Invalid session {value!r}: use letters, digits, '.', '_', ':' and '-', "
            "1 to 128 characters."
        )
    return sid


def parse_ttl_hours(value: float | int | str | None) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        hours = float(value)
    except (TypeError, ValueError):
        raise ScopeError(f"ttl_hours must be a number of hours, got {value!r}.") from None
    if not hours > 0 or hours > MAX_TTL_HOURS:
        raise ScopeError(f"ttl_hours must be more than 0 and at most {MAX_TTL_HOURS:g}.")
    return hours


def expiry_after(hours: float, now: datetime | None = None) -> str:
    """The expires_at value `hours` from now, in the store's timestamp format."""
    base = now or datetime.now(timezone.utc)
    return (base + timedelta(hours=hours)).replace(microsecond=0).isoformat()


def visibility_now() -> str:
    """The time reads compare expires_at with, cut to the minute.

    A whole minute keeps the store's per-query caches (keyed by the SQL parameters) useful;
    a row is hidden at most a minute after it expires.
    """
    return datetime.now(timezone.utc).replace(second=0, microsecond=0).isoformat()


@dataclass(frozen=True)
class WriteScope:
    """Where a new memory goes: its scope, the project or session it belongs to, and when it
    expires (None: never)."""

    scope: str = SHARED
    key: str | None = None
    expires_at: str | None = None

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise ScopeError(f"Unknown scope {self.scope!r}.")
        if self.scope in ("project", "session") and not self.key:
            raise ScopeError(f"scope {self.scope} needs a {self.scope} name.")
        if self.scope in (SHARED, "private") and self.key is not None:
            raise ScopeError(f"scope {self.scope} takes no project or session name.")

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> WriteScope:
        return cls(scope_of(row), row_get(row, "scope_key"), row_get(row, "expires_at"))


def resolve_write_scope(
    scope: str | None,
    *,
    project: str | None,
    session: str | None,
    ttl_hours: float | None,
    session_ttl_hours: float = DEFAULT_SESSION_TTL_HOURS,
    now: datetime | None = None,
) -> WriteScope:
    """The scope of a write from the tool's arguments.

    Without `scope` a write is shared, or project when it names a project. A session write
    expires after `ttl_hours` (default `session_ttl_hours`); any other write expires only when
    it asks to.
    """
    chosen = parse_scope(scope) or ("project" if project else SHARED)
    hours = parse_ttl_hours(ttl_hours)
    if chosen == "session" and hours is None:
        hours = session_ttl_hours
    key = {"project": project, "session": session}.get(chosen)
    if chosen in ("project", "session") and not key:
        raise ScopeError(f"scope {chosen} needs the {chosen} argument.")
    expires = expiry_after(hours, now) if hours is not None else None
    return WriteScope(chosen, key, expires)


# ------------------------------------------------------------------ the call's context


@dataclass(frozen=True)
class CallScope:
    """The project and session a tool call works in (None: not in one)."""

    project: str | None = None
    session: str | None = None


_call_scope: contextvars.ContextVar[CallScope] = contextvars.ContextVar(
    "call_scope", default=CallScope()
)


def current_call_scope() -> CallScope:
    return _call_scope.get()


@contextmanager
def call_scope(project: str | None = None, session: str | None = None) -> Iterator[CallScope]:
    """Run reads in a project and session. The MCP wrappers set it; tests may too."""
    value = CallScope(parse_project(project), parse_session(session))
    token = _call_scope.set(value)
    try:
        yield value
    finally:
        _call_scope.reset(token)


# ------------------------------------------------------------------ the rule


def row_get(row: Mapping[str, Any], key: str) -> Any:
    """row[key], or None when the row was read without that column."""
    try:
        return row[key]
    except (KeyError, IndexError):
        return None


def scope_of(row: Mapping[str, Any]) -> str:
    return row_get(row, "scope") or SHARED


@dataclass(frozen=True)
class ScopeRule:
    """Which scoped rows one caller may read, as data rather than as SQL.

    `readers` are the stored source_bot slugs that mean the caller (its private and session
    rows). `owner` is True for the owner, who reads every private and session row. `projects`
    is the set of projects the caller's token may read (None: any). `call` is the project and
    session the call works in (narrowing for listings).
    """

    readers: tuple[str, ...] = ()
    owner: bool = False
    projects: frozenset[str] | None = None
    call: CallScope = CallScope()

    def _project_allowed(self, key: str | None) -> bool:
        return key is not None and (self.projects is None or key in self.projects)

    def allows(self, row: Mapping[str, Any], now: str) -> bool:
        """Access for one row (lookups by id). Narrowing is for listings only."""
        expires = row_get(row, "expires_at")
        if expires is not None and str(expires) <= now:
            return False
        scope = scope_of(row)
        if scope == SHARED:
            return True
        author = row_get(row, "source_bot")
        mine = self.owner or (author is not None and author in self.readers)
        if scope in ("private", "session"):
            return mine
        if scope == "project":
            return self._project_allowed(row_get(row, "scope_key"))
        return False  # an unknown scope fails closed

    def sql_fragment(self, alias: str, now: str) -> tuple[str, list[object]]:
        """`(leading AND clause, params)`: access plus narrowing, for searches and lists."""
        a = alias
        parts = [f"{a}.scope = 'shared'"]
        params: list[object] = []
        if self.owner:
            parts.append(f"{a}.scope = 'private'")
        elif self.readers:
            marks = ",".join("?" * len(self.readers))
            parts.append(f"({a}.scope = 'private' AND {a}.source_bot IN ({marks}))")
            params.extend(self.readers)
        project = self.call.project
        if project is not None and self._project_allowed(project):
            parts.append(f"({a}.scope = 'project' AND {a}.scope_key = ?)")
            params.append(project)
        session = self.call.session
        if session is not None and (self.owner or self.readers):
            if self.owner:
                parts.append(f"({a}.scope = 'session' AND {a}.scope_key = ?)")
                params.append(session)
            else:
                marks = ",".join("?" * len(self.readers))
                parts.append(
                    f"({a}.scope = 'session' AND {a}.scope_key = ? AND {a}.source_bot IN ({marks}))"
                )
                params.extend([session, *self.readers])
        clause = (
            f" AND ({a}.expires_at IS NULL OR {a}.expires_at > ?)"
            f" AND ({' OR '.join(parts)})"
        )
        return clause, [now, *params]


def shared_only_sql(alias: str = "m") -> str:
    """A leading AND clause for jobs that write things every caller sees (summaries, the audit,
    entity learning, ingest's duplicate check): they read shared rows that never expire."""
    return f" AND {alias}.scope = 'shared' AND {alias}.expires_at IS NULL"
