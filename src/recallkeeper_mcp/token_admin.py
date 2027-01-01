"""Issue and revoke per-client tokens, in Python so every platform can do it.

`scripts/issue-token.sh` and `scripts/revoke-token.sh` were the only way to manage client
tokens, and they are bash: they cannot run on Windows. The logic underneath was already
Python (the scripts shelled out to validate the policy), so this module holds it properly and
the scripts become thin wrappers for people who already use them.

Both commands are careful about state, because a half-written token is worse than none:

- the policy is built and strictly validated *before* anything is installed, so an invalid
  policy writes nothing
- the policy is installed before the token, so the server never sees a token with no policy
- an existing token or policy is never overwritten
- a revoke moves files aside into tokens/.revoked/ rather than deleting, so it can be undone
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from recallkeeper_mcp.bots import REGISTRY, valid_ids
from recallkeeper_mcp.client_policy import FLEET_CLIENT_ID, VALID_ROLES, load_policy_json
from recallkeeper_mcp.oauth_store import PostgresOAuthStore, is_postgres_url, revoke_bot_if_present
from recallkeeper_mcp.sensitivity import RESTRICTED

log = logging.getLogger(__name__)

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
RESERVED = {FLEET_CLIENT_ID, "token"}
SENSITIVITIES = tuple(RESTRICTED)


class TokenError(ValueError):
    """A request that must be refused: bad name, existing file, unknown bot."""


def _chmod(path: Path, mode: int) -> None:
    try:
        path.chmod(mode)
    except OSError:  # Windows: the profile ACL governs access
        pass


def _check_name(name: str) -> None:
    if name in RESERVED:
        raise TokenError(f"Refusing the name {name!r}: it is reserved.")
    if name.endswith(".policy.json"):
        raise TokenError("Token names must not end in .policy.json.")
    if not NAME_RE.match(name):
        raise TokenError(
            f"Invalid name {name!r}: use lowercase letters, digits and '-', 1 to 40 characters, "
            "starting with a letter or digit."
        )


def issue_token(
    name: str,
    *,
    tokens_dir: Path,
    bots: list[str] | None = None,
    read_only: bool = False,
    sensitivity_read: list[str] | None = None,
    owner_words: bool = False,
    projects: list[str] | None = None,
    owner_quotes: bool = False,
    quotes_replace_rules: bool = False,
    toolsets: list[str] | None = None,
    principal: str | None = None,
    teams: list[str] | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    """Create NAME and NAME.policy.json under `tokens_dir`.

    `projects` limits the token's project memories to those projects (None: any project; the
    policy then has no `projects` key). Returns a summary with the paths, never the token value.
    """
    _check_name(name)
    if quotes_replace_rules and not owner_quotes:
        raise TokenError("--quotes-replace-rules needs --owner-quotes.")
    for cls in sensitivity_read or []:
        if cls not in SENSITIVITIES:
            raise TokenError(
                f"Invalid sensitivity {cls!r}: use one of {', '.join(SENSITIVITIES)}."
            )

    allowed = list(bots or [])
    for bot in allowed:
        if bot not in REGISTRY:
            raise TokenError(
                f"{bot!r} is not a registered bot id. Valid ids: {', '.join(valid_ids())}"
            )
    if not allowed:
        if name not in REGISTRY:
            raise TokenError(
                f"{name!r} is not a registered bot id: pass at least one bot explicitly."
            )
        allowed = [name]

    policy = {
        "allowed_bots": allowed,
        "owner_words": bool(owner_words),
        "sensitivity_read": list(sensitivity_read or []),
        "write": not read_only,
        "tools_denied": [],
    }
    if owner_quotes:
        # Only written when set, so a policy file without it still loads on an older server.
        policy["owner_quotes"] = True
    if quotes_replace_rules:
        policy["quotes_replace_rules"] = True
    if projects is not None:
        from recallkeeper_mcp.scopes import ScopeError, parse_project

        try:
            policy["projects"] = sorted({parse_project(p) or "" for p in projects} - {""})
        except ScopeError as exc:
            raise TokenError(str(exc)) from None
        if not policy["projects"]:
            raise TokenError("--project needs a project name.")
    if toolsets is not None:
        from recallkeeper_mcp.toolsets import ToolsetError, parse_toolsets, toolsets_of

        if not toolsets or any(not t.strip() for t in toolsets):
            raise TokenError("--toolset needs a toolset name.")
        try:
            resolved = parse_toolsets(",".join(toolsets))
        except ToolsetError as exc:
            raise TokenError(str(exc)) from None
        policy["toolsets"] = toolsets_of(resolved)
    if principal is not None:
        cleaned_principal = principal.strip()
        if not cleaned_principal or any(ord(c) < 32 or ord(c) == 127 for c in cleaned_principal):
            raise TokenError("--principal needs a non-empty principal id.")
        policy["principal"] = cleaned_principal
    if teams is not None:
        from recallkeeper_mcp.scopes import ScopeError, parse_team

        if not teams or any(not t.strip() for t in teams):
            raise TokenError("--team needs a team name.")
        try:
            policy["teams"] = sorted({parse_team(t, "team") or "" for t in teams} - {""})
        except ScopeError as exc:
            raise TokenError(str(exc)) from None
        if not policy["teams"]:
            raise TokenError("--team needs a team name.")
    if role is not None:
        cleaned_role = role.strip().lower()
        if cleaned_role not in VALID_ROLES:
            raise TokenError(
                f"Invalid role {role!r}: use one of {', '.join(VALID_ROLES)}."
            )
        policy["role"] = cleaned_role

    # Everything above validates without touching the filesystem, so a bad request leaves the
    # tokens directory exactly as it was.
    tokens_dir.mkdir(parents=True, exist_ok=True)
    _chmod(tokens_dir, 0o700)

    token_path = tokens_dir / name
    policy_path = tokens_dir / f"{name}.policy.json"
    for path, what in ((token_path, "token"), (policy_path, "policy")):
        if path.exists() or path.is_symlink():
            raise TokenError(f"Refusing to overwrite existing {what}: {path}")

    # Validate the policy on a temporary file first, so a bad one writes nothing at all.
    nonce = secrets.token_hex(4)
    staging = tokens_dir / f".{name}.policy.json.tmp.{os.getpid()}.{nonce}"
    token_staging = tokens_dir / f".{name}.tmp.{os.getpid()}.{nonce}"
    try:
        fd_pol = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd_pol, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(policy, indent=2) + "\n")
        _chmod(staging, 0o600)
        try:
            load_policy_json(staging, name)
        except ValueError as exc:
            raise TokenError(f"Invalid policy: {exc}") from None

        fd_tok = os.open(token_staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd_tok, "w", encoding="utf-8") as handle:
            handle.write(secrets.token_urlsafe(32) + "\n")
        _chmod(token_staging, 0o600)
        # Policy first: the server must never see a token that has no policy.
        os.replace(staging, policy_path)
        os.replace(token_staging, token_path)
    finally:
        staging.unlink(missing_ok=True)
        token_staging.unlink(missing_ok=True)

    _chmod(policy_path, 0o600)
    _chmod(token_path, 0o600)
    return {"client": name, "token_file": token_path, "policy_file": policy_path}


def revoke_token(
    name: str,
    *,
    tokens_dir: Path,
    data_dir: Path | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Move NAME and its policy into tokens/.revoked/<name>-<stamp>/ (never deletes)."""
    if name in RESERVED:
        raise TokenError(f"Refusing to revoke {name!r}: it is reserved.")
    if not NAME_RE.match(name):
        raise TokenError(f"Invalid name {name!r}.")

    token_path = tokens_dir / name
    policy_path = tokens_dir / f"{name}.policy.json"
    if not token_path.exists() and not policy_path.exists():
        raise TokenError(f"No token or policy named {name!r} in {tokens_dir}.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    revoked_root = tokens_dir / ".revoked"
    revoked_root.mkdir(parents=True, exist_ok=True)
    _chmod(revoked_root, 0o700)
    dest = revoked_root / f"{name}-{stamp}"
    suffix = 1
    while True:
        try:
            dest.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            dest = revoked_root / f"{name}-{stamp}-{suffix}"
            suffix += 1
    _chmod(dest, 0o700)

    moved: list[Path] = []
    # Token first, so access stops before the policy goes.
    for path in (token_path, policy_path):
        if path.exists():
            shutil.move(str(path), str(dest / path.name))
            moved.append(dest / path.name)
    # An OAuth grant bound to this client must die with the token. Missing OAuth state
    # is left untouched, including the directory, so a server that never enabled OAuth
    # does not gain an oauth folder from a revoke.
    roots = [tokens_dir.parent]
    if data_dir is not None and data_dir not in roots:
        roots.insert(0, data_dir)
    for root in roots:
        revoke_bot_if_present(root, name)
    if database_url is not None and is_postgres_url(database_url):
        pg_oauth = PostgresOAuthStore(str(database_url).strip())
        try:
            pg_oauth.revoke_bot(name)
        finally:
            pg_oauth.close()
    return {"client": name, "moved_to": dest, "files": moved}
