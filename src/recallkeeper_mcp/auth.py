from __future__ import annotations

import functools
import hmac
import logging
import os
import secrets
import stat
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio.to_thread
from mcp.server.auth.provider import AccessToken

if TYPE_CHECKING:
    from recallkeeper_mcp.oidc_auth import OidcVerifier

from recallkeeper_mcp.client_policy import (
    ClientPolicy,
    FLEET_CLIENT_ID,
    fleet_policy_marker_path,
    fleet_sidecar_path,
    install_policies,
    is_reserved_oidc_client_id,
    policy_for_token_file,
    try_policy_for_extra_token,
)

logger = logging.getLogger(__name__)

# POSIX permission bits are meaningful on Linux and macOS. Windows has no mode 600; access is
# governed by ACLs on the user's profile directory, so the bit checks are skipped there and
# only the regular-file check applies.
ENFORCE_PRIVATE_MODES = os.name != "nt"


def read_token_file(path: Path) -> str:
    """Read one token. Opens once and checks the mode on the same file descriptor, so a file
    swapped between check and read cannot slip through. Only regular files are accepted."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        raise ValueError(f"Token file not found: {path}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Token file not found: {path} (not a regular file)")
        mode = st.st_mode & 0o777
        if ENFORCE_PRIVATE_MODES and mode & 0o077:
            raise ValueError(
                f"Token file must be mode 600 (not group/world readable): {path} (mode {oct(mode)})"
            )
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(65536).decode("utf-8").strip()
    finally:
        os.close(fd)
    if not raw:
        raise ValueError(f"Token file is empty: {path}")
    return raw


def _require_private_dir(path: Path) -> None:
    if not ENFORCE_PRIVATE_MODES:
        return
    mode = path.stat().st_mode & 0o777
    if mode & 0o077:
        raise ValueError(
            f"Tokens dir must be mode 700 (not group/world accessible): {path} (mode {oct(mode)})"
        )


def token_file_paths(token_file: Path, tokens_dir: Path | None = None) -> list[Path]:
    """Primary token file plus any extra client tokens in tokens_dir."""
    paths = [token_file]
    if tokens_dir is None or not tokens_dir.exists():
        return paths
    if not tokens_dir.is_dir():
        raise ValueError(f"Tokens dir is not a directory: {tokens_dir}")
    _require_private_dir(tokens_dir)
    extras = sorted(
        p
        for p in tokens_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".policy.json")
    )
    paths.extend(extras)
    return paths


def read_tokens(token_file: Path, tokens_dir: Path | None = None) -> tuple[str, ...]:
    seen: list[str] = []
    found: set[str] = set()
    for path in token_file_paths(token_file, tokens_dir):
        token = read_token_file(path)
        if token not in found:
            found.add(token)
            seen.append(token)
    if not seen:
        raise ValueError("No tokens found")
    return tuple(seen)


def tokens_equal(expected: str, provided: str) -> bool:
    return hmac.compare_digest(expected.encode("utf-8"), provided.encode("utf-8"))


def generate_token() -> str:
    return secrets.token_urlsafe(32)


RELOAD_INTERVAL_SECONDS = 5.0

_StatSig = tuple[int, int, int, int, int, int] | None


def _now() -> float:
    """Monotonic clock for the reload throttle (tests replace this)."""
    return time.monotonic()


def _stat_sig(path: Path) -> _StatSig:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_mode, st.st_ino, st.st_dev)


@dataclass(frozen=True)
class _AuthState:
    """One immutable snapshot of everything token verification needs."""

    token_to_client: dict[str, str]
    denied: frozenset[str]
    policies: dict[str, ClientPolicy]
    signature: tuple
    healthy: bool


class FileTokenVerifier:
    """Verify static bearer tokens loaded from a file and an optional tokens directory.

    The primary token file (mode 600) maps to client_id ``fleet``. If tokens_dir exists,
    each regular non-hidden file in it (also mode 600) maps to client_id ``<filename>``.
    client_id is separate from any bot (``allowed_bots`` lives in policy files).

    Loading never raises. A bad extra token or policy disables only that client. A tokens/
    dir that is group/other accessible disables ALL extra tokens (the fleet token keeps
    working). A primary token that is unreadable (missing, empty, mode wider than 600) or
    whose sidecar is invalid disables the fleet token and sets ``healthy`` to False.

    Files are re-checked at most every RELOAD_INTERVAL_SECONDS (on verify_token, and on
    SIGHUP via request_reload). A new state replaces the old one in one reference
    assignment, so a request sees either the old or the new state, never a mix.
    """

    def __init__(
        self,
        token_file: Path,
        tokens_dir: Path | None = None,
        *,
        oidc_verifier: OidcVerifier | None = None,
    ) -> None:
        self.token_file = token_file
        self.tokens_dir = tokens_dir
        self._oidc_verifier = oidc_verifier
        self._oauth_store: Any = None
        self._oidc_lock = threading.Lock()
        self._oidc_policies: dict[str, tuple[ClientPolicy, float, float]] = {}
        self._force = False
        self._state = self._load()
        self._next_check = _now() + RELOAD_INTERVAL_SECONDS

    def attach_oauth_store(self, oauth_store: Any) -> None:
        """Attach a shared OAuthStore/PostgresOAuthStore for cross-replica OIDC iat checks."""
        self._oauth_store = oauth_store

    # ---- state building -------------------------------------------------------------

    def _sidecar(self) -> Path:
        return fleet_sidecar_path(self.token_file)

    def _signature(self) -> tuple:
        entries: list[tuple[str, _StatSig]] = [
            (str(self.token_file), _stat_sig(self.token_file)),
            (str(self._sidecar()), _stat_sig(self._sidecar())),
            (str(fleet_policy_marker_path(self.token_file)),
             _stat_sig(fleet_policy_marker_path(self.token_file))),
        ]
        if self.tokens_dir is not None:
            entries.append((str(self.tokens_dir), _stat_sig(self.tokens_dir)))
            try:
                names = sorted(os.listdir(self.tokens_dir))
            except OSError:
                names = []
            for name in names:
                entries.append((name, _stat_sig(self.tokens_dir / name)))
        return tuple(entries)

    def _extra_paths(self) -> list[Path]:
        if self.tokens_dir is None or not self.tokens_dir.exists():
            return []
        try:
            if not self.tokens_dir.is_dir():
                raise ValueError(f"Tokens dir is not a directory: {self.tokens_dir}")
            _require_private_dir(self.tokens_dir)
            extras: list[Path] = []
            for p in sorted(self.tokens_dir.iterdir()):
                if not p.is_file() or p.name.startswith(".") or p.name.endswith(".policy.json"):
                    continue
                if is_reserved_oidc_client_id(p.name):
                    logger.error(
                        "Ignoring token file %s: prefix 'oidc:' is reserved for OIDC identities",
                        p,
                    )
                    continue
                extras.append(p)
            return extras
        except Exception as exc:  # noqa: BLE001
            logger.error("Ignoring ALL extra tokens: %s", exc)
            return []

    def _load(self, previous: _AuthState | None = None) -> _AuthState:
        """Build a state from disk. Never raises. On an unexpected error it keeps the
        previous state (so valid tokens keep working), marks it unhealthy and keeps the
        previous signature so the next check retries."""
        signature: tuple = ()
        try:
            signature = self._signature()
            return self._build(signature)
        except Exception:  # noqa: BLE001 - loading must never take the server down
            logger.exception("Unexpected error while loading tokens; keeping the previous tokens")
            if previous is not None:
                return replace(previous, healthy=False)
            return _AuthState({}, frozenset(), {}, signature, False)

    def _build(self, signature: tuple) -> _AuthState:
        token_file = self.token_file
        tokens_dir = self.tokens_dir
        token_to_client: dict[str, str] = {}
        denied: set[str] = set()
        policies: dict[str, ClientPolicy] = {}
        healthy = True

        claimed: set[str] = set()  # every value seen so far (mapped or denied)
        try:
            primary_token: str | None = read_token_file(token_file)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Primary token file %s is unusable; the fleet token is DISABLED until it is fixed: %s",
                token_file,
                exc,
            )
            primary_token = None
            healthy = False
        if primary_token is not None:
            claimed.add(primary_token)
            try:
                fleet_policy: ClientPolicy | None = policy_for_token_file(
                    token_file, token_file, tokens_dir
                )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Invalid fleet policy file %s; the primary token is DENIED until it is fixed: %s",
                    self._sidecar(),
                    exc,
                )
                fleet_policy = None
                healthy = False
            if fleet_policy is None:
                denied.add(primary_token)
            else:
                policies[FLEET_CLIENT_ID] = fleet_policy
                token_to_client[primary_token] = FLEET_CLIENT_ID

        try:
            primary_resolved = token_file.resolve()
        except Exception:  # noqa: BLE001
            primary_resolved = token_file
        for path in self._extra_paths():
            try:
                if path.resolve() == primary_resolved:
                    continue
            except Exception:  # noqa: BLE001
                continue
            if path.name == FLEET_CLIENT_ID:
                logger.error(
                    "Ignoring token file %s: client id %r is reserved for the primary token",
                    path,
                    FLEET_CLIENT_ID,
                )
                continue
            if is_reserved_oidc_client_id(path.name):
                logger.error(
                    "Ignoring token file %s: prefix 'oidc:' is reserved for OIDC identities",
                    path,
                )
                continue
            try:
                token = read_token_file(path)
            except Exception as exc:  # noqa: BLE001
                logger.error("Invalid token file %s: %s", path, exc)
                continue
            if token in claimed:
                logger.error(
                    "Ignoring token file %s: its value is already used by an earlier token file",
                    path,
                )
                continue
            claimed.add(token)
            try:
                policy = try_policy_for_extra_token(path, token_file, tokens_dir)
            except Exception as exc:  # noqa: BLE001
                logger.error("Invalid policy for token file %s: %s", path, exc)
                denied.add(token)
                continue
            policies[policy.client_id] = policy
            token_to_client[token] = policy.client_id

        return _AuthState(token_to_client, frozenset(denied), policies, signature, healthy)

    # ---- reloading ------------------------------------------------------------------

    def request_reload(self) -> None:
        """Ask for a reload at the next check, ignoring the 5 s throttle (SIGHUP uses this).
        Only sets a flag, so it is safe to call from a signal handler."""
        self._force = True

    def refresh(self, force: bool = False) -> bool:
        """Reload if forced, or if the throttle window passed and a file changed.
        Returns True when a new state was installed."""
        forced = force or self._force
        self._force = False  # consumed before the work, so a SIGHUP during it is not lost
        now = _now()
        if not forced and now < self._next_check:
            return False
        self._next_check = now + RELOAD_INTERVAL_SECONDS
        try:
            signature = self._signature()
        except Exception:  # noqa: BLE001
            logger.exception("Could not stat token files; keeping the current tokens")
            return False
        if not forced and signature == self._state.signature:
            return False
        new_state = self._load(self._state)
        # Invariant: hold _oidc_lock across _state swap and install_policies so concurrent
        # OIDC logins cannot overwrite _REGISTRY with a stale static policy snapshot.
        with self._oidc_lock:
            self._state = new_state
            install_policies(self._merged_policies_locked(new_state.policies))
        logger.info(
            "Token files reloaded: %d client(s), healthy=%s", len(new_state.policies), new_state.healthy
        )
        return True

    def _merged_policies_locked(self, static_policies: dict[str, ClientPolicy]) -> dict[str, ClientPolicy]:
        now = time.time()
        expired = [cid for cid, (_pol, exp, _iat) in self._oidc_policies.items() if exp <= now]
        for cid in expired:
            del self._oidc_policies[cid]
        if not self._oidc_policies:
            return static_policies
        merged = dict(static_policies)
        for cid, (pol, _exp, _iat) in self._oidc_policies.items():
            if cid not in merged:
                merged[cid] = pol
        return merged

    def _merged_policies(self, static_policies: dict[str, ClientPolicy]) -> dict[str, ClientPolicy]:
        with self._oidc_lock:
            return self._merged_policies_locked(static_policies)

    def _remember_oidc_policy(
        self,
        policy: ClientPolicy,
        expires_at: int | None,
        *,
        issued_at: int | float | None = None,
    ) -> bool:
        ephemeral_policy = replace(policy, ephemeral=True)
        exp = float(expires_at) if expires_at is not None else time.time() + 300.0
        now = time.time()
        if exp <= now:
            return False
        new_iat = (
            float(issued_at)
            if isinstance(issued_at, (int, float)) and not isinstance(issued_at, bool)
            else None
        )
        with self._oidc_lock:
            expired = [cid for cid, (_pol, ts, _iat) in self._oidc_policies.items() if ts <= now]
            for cid in expired:
                del self._oidc_policies[cid]
            existing = self._oidc_policies.get(ephemeral_policy.client_id)
            if existing is not None:
                _old_pol, _old_exp, old_iat = existing
                if old_iat > 0.0 and (new_iat is None or new_iat < old_iat):
                    return False
            elif len(self._oidc_policies) >= 1024:
                logger.warning("OIDC policy cache full (1024 active sessions); rejecting new login")
                return False
            self._oidc_policies[ephemeral_policy.client_id] = (
                ephemeral_policy,
                exp,
                new_iat if new_iat is not None else 0.0,
            )
            install_policies(self._merged_policies_locked(self._state.policies))
        return True

    @property
    def healthy(self) -> bool:
        """False when the primary token cannot be used (auth is degraded)."""
        self.refresh()
        return self._state.healthy

    @property
    def policies(self) -> dict[str, ClientPolicy]:
        return dict(self._state.policies)

    def match_client(self, provided: str) -> str | None:
        """The client id whose static token equals `provided`, or None.

        Every stored token is compared, and a value that matches nothing still does one compare,
        so the result does not depend on which client matched. A denied token matches nothing.
        """
        if not provided:
            return None
        self.refresh()
        state = self._state
        found: str | None = None
        compared = False
        for expected, client_id in state.token_to_client.items():
            compared = True
            if tokens_equal(expected, provided) and found is None:
                found = client_id
        for denied in state.denied:
            compared = True
            if tokens_equal(denied, provided):
                found = None
        if not compared:
            tokens_equal("x" * max(len(provided), 1), provided)
        return found

    def client_has_policy(self, client_id: str) -> bool:
        """Whether this client still has a usable installed policy."""
        if not client_id:
            return False
        self.refresh()
        return client_id in self._state.policies

    async def verify_token(self, token: str) -> AccessToken | None:
        if not token:
            return None
        self.refresh()
        state = self._state  # one snapshot for the whole check
        if any(tokens_equal(denied, token) for denied in state.denied):
            return None
        for expected, client_id in state.token_to_client.items():
            if tokens_equal(expected, token):
                return AccessToken(
                    token=token,
                    client_id=client_id,
                    scopes=[],
                )
        if self._oidc_verifier is not None:
            from recallkeeper_mcp.oidc_auth import looks_like_jwt

            if looks_like_jwt(token):
                verified = await anyio.to_thread.run_sync(
                    self._oidc_verifier.verify_jwt_with_claims, token
                )
                if verified is not None:
                    access, policy, claims = verified
                    raw_iat = claims.get("iat")
                    norm_iat = (
                        int(raw_iat)
                        if isinstance(raw_iat, (int, float)) and not isinstance(raw_iat, bool)
                        else None
                    )
                    if self._oauth_store is not None:
                        try:
                            allowed = await anyio.to_thread.run_sync(
                                functools.partial(
                                    self._oauth_store.check_and_update_oidc_iat,
                                    policy.client_id,
                                    iat=norm_iat,
                                    exp=int(access.expires_at or 0),
                                )
                            )
                        except ValueError:
                            logger.error("Shared OIDC state check failed; rejecting JWT")
                            return None
                        if not allowed:
                            return None
                    if not self._remember_oidc_policy(
                        policy, access.expires_at, issued_at=raw_iat
                    ):
                        return None
                    return access
        return None


def ensure_token_verifier(
    token_file: Path, tokens_dir: Path | None = None
) -> FileTokenVerifier:
    return FileTokenVerifier(token_file, tokens_dir)