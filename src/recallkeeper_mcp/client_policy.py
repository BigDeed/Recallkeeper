"""Per-token client identity and capability policy."""

from __future__ import annotations

import contextvars
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recallkeeper_mcp.bots import REGISTRY, require_bot, valid_ids
from recallkeeper_mcp.sensitivity import RESTRICTED, parse_sensitivity
from recallkeeper_mcp.site_profile import current_profile

_POLICY_KEYS = frozenset(
    {
        "allowed_bots", "owner_words", "owner_quotes", "quotes_replace_rules",
        "sensitivity_read", "write", "tools_denied", "projects", "toolsets",
        "principal", "teams", "role",
    }
)

VALID_ROLES = ("admin", "approver", "member", "service")

FLEET_CLIENT_ID = "fleet"
OIDC_CLIENT_PREFIX = "oidc:"


def is_reserved_oidc_client_id(name: str) -> bool:
    """True for client IDs reserved exclusively for ephemeral OIDC JWT identities."""
    return name.lower().startswith(OIDC_CLIENT_PREFIX)

# The MCP tools registered in server.py. tools_denied entries must come from this set.
KNOWN_TOOLS = frozenset(
    {
        "remember", "recall", "decisions", "supersede", "forget", "history", "about",
        "entities", "add_entity", "update_entity", "timeline", "ingest", "run_audit",
        "review_queue", "resolve_review", "set_sensitivity", "bots", "stats",
        "review_cards", "answer_card", "ask", "brief", "bubble", "receipts", "undo", "feedback",
    }
)

_REGISTRY: dict[str, ClientPolicy] = {}
_pinned_policy: contextvars.ContextVar[ClientPolicy | None] = contextvars.ContextVar(
    "pinned_policy", default=None
)


@dataclass(frozen=True)
class ClientPolicy:
    client_id: str
    allowed_bots: frozenset[str]
    owner_words: bool
    sensitivity_read: frozenset[str]
    write: bool
    tools_denied: frozenset[str]
    # The projects this token may read and write project memories in. None (the key absent)
    # means any project; an empty list means none. See scopes.py.
    projects: frozenset[str] | None = None
    # The token may store text the owner typed in its own chat as owner_words, but only with a
    # source_ref that says where (chat or message id). Narrower than owner_words: it does not
    # make the token act at the owner's level (owner_level), so it cannot undo, reject values or
    # see who wrote a row. Without a source_ref the write is stored as bot_inferred.
    owner_quotes: bool = False
    # Quoted owner words from this token may also replace an older rule, decision or
    # preference on their own (owner_updates.py). Off by default: without it a quoted change
    # of mind raises a review card, because a bot that was misled (a forwarded email, a web
    # page) could otherwise loosen one of the owner's rules with nothing to show for it but a
    # receipt. Only meaningful with owner_quotes.
    quotes_replace_rules: bool = False
    # Toolset groups this token may see and call. None (key absent) inherits whatever the
    # server registered. A token can only narrow the server's registered tools, never expand them.
    toolsets: frozenset[str] | None = None
    # Optional enterprise tenancy metadata: acting principal, allowed teams, and role.
    principal: str | None = None
    teams: frozenset[str] | None = None
    role: str | None = None
    # True only for in-memory OIDC policies (never parsed from disk JSON sidecars).
    ephemeral: bool = False

    @property
    def allowed_tools(self) -> frozenset[str] | None:
        """The tool names allowed by `toolsets`, or None when unset (inherit server)."""
        if self.toolsets is None:
            return None
        from recallkeeper_mcp.toolsets import parse_toolsets

        return parse_toolsets(",".join(sorted(self.toolsets)))

    @property
    def default_project(self) -> str | None:
        """A token limited to exactly one project works in it unless a call names another."""
        if self.projects is not None and len(self.projects) == 1:
            return next(iter(self.projects))
        return None


FLEET_DEFAULT = ClientPolicy(
    client_id="fleet",
    allowed_bots=frozenset(valid_ids()),
    owner_words=True,
    sensitivity_read=frozenset(RESTRICTED),
    write=True,
    tools_denied=frozenset(),
)


def install_policies(policies: dict[str, ClientPolicy]) -> None:
    # Replace the reference (never clear and refill): a concurrent get_policy sees the old
    # registry or the new one, never an empty one.
    global _REGISTRY
    _REGISTRY = dict(policies)


@contextmanager
def pin_policy(policy: ClientPolicy) -> Iterator[None]:
    """Pin a resolved policy snapshot for the current task and worker threads spawned inside."""
    token = _pinned_policy.set(policy)
    try:
        yield
    finally:
        _pinned_policy.reset(token)


def current_pinned_policy() -> ClientPolicy | None:
    return _pinned_policy.get()


def get_policy(client_id: str) -> ClientPolicy:
    pinned = _pinned_policy.get()
    if pinned is not None and pinned.client_id == client_id:
        return pinned
    try:
        return _REGISTRY[client_id]
    except KeyError as exc:
        raise RuntimeError(f"No policy installed for client_id={client_id!r}") from exc


def owner_level(client_id: str) -> bool:
    """Whether a token client acts at the owner's level (R3-b): it may write the owner's own
    words (owner_words) and may write at all. One test for every owner-only path: written_by in
    history, the undo tool, and creating a rejected value. The fleet token falls back to
    FLEET_DEFAULT when no policies are installed (store-only use, such as the CLI)."""
    try:
        policy = get_policy(client_id)
    except RuntimeError:
        if client_id != FLEET_CLIENT_ID:
            return False
        policy = FLEET_DEFAULT
    return bool(policy.write and (policy.owner_words or policy.role in ("admin", "approver")))


def may_replace_owner_rules(client_id: str | None) -> bool:
    """Whether owner's words written through this token client may retire an older rule,
    decision or preference on their own (owner_updates.py). True for an owner-level token, and
    for a quoting token whose policy also has quotes_replace_rules. False for a row with no
    recorded writer (rows from before written_by, or imported) and for a client with no policy
    installed in this process, other than the primary (fleet) client."""
    if not client_id:
        return False
    if owner_level(client_id):
        return True
    try:
        policy = get_policy(client_id)
    except RuntimeError:
        return False
    return bool(policy.owner_quotes and policy.quotes_replace_rules and policy.write)


def _str_list(field: str, value: Any) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"Policy field {field!r} must be a list of strings, got {value!r}")
    return value


def _bool(field: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Policy field {field!r} must be a JSON boolean (true or false), got {value!r}")
    return value


def _parse_policy_body(
    client_id: str, data: dict[str, Any], base: ClientPolicy | None = None
) -> ClientPolicy:
    """Strictly parse a policy sidecar. Fields missing from data come from base (if given)."""
    if not isinstance(data, dict):
        raise ValueError("Policy must be a JSON object")
    # A policy file written before the provenance value was renamed uses the old spelling as
    # its key. This install's profile says what that spelling was ([compat]); none is built in.
    for alias in current_profile().owner_words_aliases:
        if alias in data and "owner_words" not in data:
            data = {**{k: v for k, v in data.items() if k != alias}, "owner_words": data[alias]}
    unknown = set(data) - _POLICY_KEYS
    if unknown:
        raise ValueError(f"Unknown policy fields: {sorted(unknown)}")

    if "allowed_bots" in data:
        allowed_bots = frozenset(
            require_bot(b, "allowed_bots") for b in _str_list("allowed_bots", data["allowed_bots"])
        )
    elif base is not None:
        allowed_bots = base.allowed_bots
    else:
        allowed_bots = frozenset()
    if not allowed_bots:
        raise ValueError("allowed_bots must be a non-empty list of bot ids")

    if "sensitivity_read" in data:
        sens_read = frozenset(
            parse_sensitivity(s) for s in _str_list("sensitivity_read", data["sensitivity_read"])
        )
    else:
        sens_read = base.sensitivity_read if base is not None else frozenset()
    if base is not None and base.client_id == FLEET_CLIENT_ID and not base.sensitivity_read <= sens_read:
        raise ValueError(
            "A fleet policy may not narrow sensitivity_read (the fleet code path cannot enforce it). "
            "Issue a separate token with its own policy instead."
        )

    if "tools_denied" in data:
        tools_denied = frozenset(_str_list("tools_denied", data["tools_denied"]))
        bad = sorted(tools_denied - KNOWN_TOOLS)
        if bad:
            raise ValueError(f"Unknown tools in tools_denied: {bad}")
    else:
        tools_denied = base.tools_denied if base is not None else frozenset()

    owner_words = (
        _bool("owner_words", data["owner_words"])
        if "owner_words" in data
        else (base.owner_words if base is not None else False)
    )
    owner_quotes = (
        _bool("owner_quotes", data["owner_quotes"])
        if "owner_quotes" in data
        else (base.owner_quotes if base is not None else False)
    )
    quotes_replace_rules = (
        _bool("quotes_replace_rules", data["quotes_replace_rules"])
        if "quotes_replace_rules" in data
        else (base.quotes_replace_rules if base is not None else False)
    )
    if quotes_replace_rules and not owner_quotes:
        raise ValueError("Policy field 'quotes_replace_rules' needs 'owner_quotes': true")
    write = (
        _bool("write", data["write"])
        if "write" in data
        else (base.write if base is not None else True)
    )
    if "projects" in data:
        from recallkeeper_mcp.scopes import ScopeError, parse_project

        names = _str_list("projects", data["projects"])
        try:
            parsed = frozenset(parse_project(n, "projects entry") or "" for n in names)
        except ScopeError as exc:
            raise ValueError(str(exc)) from None
        if "" in parsed:
            raise ValueError("projects entries must not be blank")
        projects: frozenset[str] | None = parsed
    else:
        projects = base.projects if base is not None else None
    if "toolsets" in data:
        from recallkeeper_mcp.toolsets import ToolsetError, parse_toolsets, toolsets_of

        entries = _str_list("toolsets", data["toolsets"])
        if not entries or any(not e.strip() for e in entries):
            raise ValueError("toolsets must be a non-empty list of toolset names")
        try:
            resolved = parse_toolsets(",".join(entries))
        except ToolsetError as exc:
            raise ValueError(str(exc)) from None
        toolsets: frozenset[str] | None = frozenset(toolsets_of(resolved))
    else:
        toolsets = base.toolsets if base is not None else None
    if "principal" in data:
        raw_principal = data["principal"]
        if not isinstance(raw_principal, str) or not raw_principal.strip() or any(ord(c) < 32 or ord(c) == 127 for c in raw_principal):
            raise ValueError(f"Policy field 'principal' must be a non-empty string, got {raw_principal!r}")
        principal: str | None = raw_principal.strip()
    else:
        principal = base.principal if base is not None else None
    if "teams" in data:
        from recallkeeper_mcp.scopes import ScopeError, parse_team

        team_names = _str_list("teams", data["teams"])
        try:
            parsed_teams = frozenset(parse_team(n, "teams entry") or "" for n in team_names)
        except ScopeError as exc:
            raise ValueError(str(exc)) from None
        if "" in parsed_teams:
            raise ValueError("teams entries must not be blank")
        teams: frozenset[str] | None = parsed_teams
    else:
        teams = base.teams if base is not None else None
    if "role" in data:
        raw_role = data["role"]
        if not isinstance(raw_role, str) or raw_role.strip().lower() not in VALID_ROLES:
            raise ValueError(
                f"Policy field 'role' must be one of {', '.join(VALID_ROLES)}, got {raw_role!r}"
            )
        role: str | None = raw_role.strip().lower()
    else:
        role = base.role if base is not None else None
    return ClientPolicy(
        client_id=client_id,
        allowed_bots=allowed_bots,
        owner_words=owner_words,
        sensitivity_read=sens_read,
        write=write,
        tools_denied=tools_denied,
        projects=projects,
        owner_quotes=owner_quotes,
        quotes_replace_rules=quotes_replace_rules,
        toolsets=toolsets,
        principal=principal,
        teams=teams,
        role=role,
    )


def _read_json(path: Path) -> Any:
    """json.loads that only ever raises ValueError (deep nesting and huge input included)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in policy file {path}: {exc}") from exc
    except (RecursionError, MemoryError) as exc:
        raise ValueError(f"Policy file too deeply nested or too large: {path}") from exc


def load_policy_json(path: Path, client_id: str) -> ClientPolicy:
    if not path.is_file():
        raise ValueError(f"Policy file not found: {path}")
    try:
        data = _read_json(path)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in policy file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Policy file must be a JSON object: {path}")
    return _parse_policy_body(client_id, data)


def fleet_sidecar_path(primary: Path) -> Path:
    """The policy sidecar that belongs beside the primary token file."""
    return primary.parent / f"{primary.name}.policy.json"


def fleet_policy_marker_path(primary: Path) -> Path:
    """A marker recording that a fleet policy sidecar has existed.

    Without it, a *deleted* sidecar is indistinguishable from an install that never had one, so
    removing the file would silently restore the full fleet default. The marker makes removal
    fail closed once a policy has been configured.
    """
    return primary.parent / ".fleet-policy.seen"


def mark_fleet_policy_seen(primary: Path) -> None:
    """Record that the fleet sidecar exists. Best effort: a failure only weakens the guard."""
    marker = fleet_policy_marker_path(primary)
    if marker.exists():
        return
    try:
        marker.write_text("1\n", encoding="utf-8")
        try:
            marker.chmod(0o600)
        except OSError:  # Windows: the profile ACL governs access
            pass
    except OSError:
        pass


def _merge_fleet_policy(base: ClientPolicy, path: Path | None) -> ClientPolicy:
    if path is None or not path.is_file():
        return base
    try:
        data = _read_json(path)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in policy file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Policy file must be a JSON object: {path}")
    return _parse_policy_body(base.client_id, data, base=base)


def default_policy_for_token_name(name: str, *, token_file_is_primary: bool) -> ClientPolicy:
    if token_file_is_primary:
        return FLEET_DEFAULT
    if name == FLEET_CLIENT_ID:
        raise ValueError(f"Client id {FLEET_CLIENT_ID!r} is reserved for the primary token")
    if is_reserved_oidc_client_id(name):
        raise ValueError(f"Client id {name!r} uses reserved prefix {OIDC_CLIENT_PREFIX!r}")
    if name in REGISTRY:
        return ClientPolicy(
            client_id=name,
            allowed_bots=frozenset({name}),
            owner_words=False,
            sensitivity_read=frozenset(),
            write=True,
            tools_denied=frozenset(),
        )
    raise ValueError(
        f"Token name {name!r} is not a registered bot id; "
        f"create {name}.policy.json next to the token file"
    )


def policy_for_token_file(
    path: Path,
    primary: Path,
    tokens_dir: Path | None,
) -> ClientPolicy:
    if path.resolve() == primary.resolve():
        sidecar = fleet_sidecar_path(primary)
        if sidecar.is_file():
            mark_fleet_policy_seen(primary)
            return _merge_fleet_policy(FLEET_DEFAULT, sidecar)
        if fleet_policy_marker_path(primary).exists():
            # A policy was configured here before and the file is gone. Falling back to the
            # full fleet default would hand out more access than the policy that was removed.
            raise ValueError(
                f"The fleet policy file {sidecar} is missing, but a fleet policy was configured "
                "before. Restore it, or delete "
                f"{fleet_policy_marker_path(primary)} to accept the full fleet default."
            )
        return FLEET_DEFAULT  # a fresh install that never had a sidecar
    client_id = path.name
    if client_id == FLEET_CLIENT_ID:
        raise ValueError(
            f"Client id {FLEET_CLIENT_ID!r} is reserved for the primary token; "
            f"rename or remove {path}"
        )
    if is_reserved_oidc_client_id(client_id):
        raise ValueError(
            f"Client id {client_id!r} uses reserved prefix {OIDC_CLIENT_PREFIX!r}; "
            f"rename or remove {path}"
        )
    sidecar = path.parent / f"{path.name}.policy.json"
    if client_id in REGISTRY:
        base = default_policy_for_token_name(client_id, token_file_is_primary=False)
        if sidecar.is_file():
            overlay = load_policy_json(sidecar, client_id)
            return ClientPolicy(
                client_id=client_id,
                allowed_bots=overlay.allowed_bots,
                owner_words=overlay.owner_words,
                sensitivity_read=overlay.sensitivity_read,
                write=overlay.write,
                tools_denied=overlay.tools_denied,
                projects=overlay.projects,
                owner_quotes=overlay.owner_quotes,
                quotes_replace_rules=overlay.quotes_replace_rules,
                toolsets=overlay.toolsets,
                principal=overlay.principal,
                teams=overlay.teams,
                role=overlay.role,
            )
        return base
    if not sidecar.is_file():
        raise ValueError(
            f"Missing policy for token client {client_id!r}: expected {sidecar}"
        )
    return load_policy_json(sidecar, client_id)


def try_policy_for_extra_token(
    path: Path,
    token_file: Path,
    tokens_dir: Path | None,
) -> ClientPolicy:
    """Load policy for a tokens/ client file. Raises ValueError on invalid policy."""
    return policy_for_token_file(path, token_file, tokens_dir)