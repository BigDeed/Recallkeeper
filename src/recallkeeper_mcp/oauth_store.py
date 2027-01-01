"""OAuth clients, consent transactions, grants, codes and tokens on disk.

Only hashes of codes and tokens are stored. The directory is mode 0700 and the state file
is mode 0600. Writes replace the file atomically. A file lock keeps a running server and
`recallkeeper oauth-revoke` from clobbering each other.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable

from recallkeeper_mcp import dblock

logger = logging.getLogger(__name__)

MAX_CLIENTS = 200
MAX_GRANTS = 500
MAX_TRANSACTIONS = 100
_EMPTY_KEYS = ("clients", "transactions", "grants", "codes", "tokens", "oidc_txns", "oidc_iat")


def is_postgres_url(raw_url: str | None) -> bool:
    """Return True when raw_url uses the postgresql:// or postgres:// scheme."""
    text = (raw_url or "").strip()
    if not text:
        return False
    return urllib.parse.urlsplit(text).scheme.lower() in ("postgresql", "postgres")


def _empty_state() -> dict[str, Any]:
    return {key: {} for key in _EMPTY_KEYS}


def _parse_state(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = raw.decode("utf-8")
        except UnicodeError:
            return None
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return None
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        return None
    if not isinstance(data, dict):
        return None
    for key in _EMPTY_KEYS:
        if key in data and not isinstance(data[key], dict):
            return None
        data.setdefault(key, {})
    return data


def _extract_first_col(row: Any) -> Any:
    if row is None:
        return None
    if isinstance(row, dict):
        return next(iter(row.values()), None)
    return row[0]


def _now() -> float:
    return time.time()


def token_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _norm_resource(value: str) -> str:
    return value.rstrip("/")


def _chmod(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _pkce_ok(verifier: str, challenge: str) -> bool:
    if not verifier or not 43 <= len(verifier) <= 128:
        return False
    if any(char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~" for char in verifier):
        return False
    digest = hashlib.sha256(verifier.encode("utf-8")).digest()
    computed = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    if len(computed) != len(challenge):
        return False
    return hmac.compare_digest(computed, challenge)


class OAuthLimit(Exception):
    """A cap on stored clients, grants or consent transactions was reached."""


class _BaseOAuthStore:
    """Shared OAuth 2.1 validation, PKCE, rotation, replay-detection, and pruning logic."""

    def __init__(
        self,
        *,
        access_ttl: int = 3600,
        code_ttl: int = 60,
        refresh_ttl: int = 30 * 24 * 3600,
    ) -> None:
        self.access_ttl = access_ttl
        self.code_ttl = code_ttl
        self.refresh_ttl = refresh_ttl

    def _has_backing(self) -> bool:
        return True

    def _read_locked(self, fn: Callable[[dict[str, Any]], Any]) -> Any:
        raise NotImplementedError

    def _mutate(self, fn: Callable[[dict[str, Any]], Any]) -> Any:
        raise NotImplementedError

    def close(self) -> None:
        return None

    def _purge(self, data: dict[str, Any]) -> None:
        """Drop expired rows, but keep reuse tombstones while the grant still has live tokens.

        A used authorization code and a rotated refresh token are the signal that a second
        presentation must revoke the grant. They stay until `tokens_valid_until`, which moves
        forward each time a refresh token is rotated, so a later replay still kills the grant.
        """
        now = _now()
        data["transactions"] = {
            key: value
            for key, value in data["transactions"].items()
            if float(value.get("expires_at", 0)) > now
        }
        live = {
            grant.get("id")
            for grant in data["grants"].values()
            if isinstance(grant, dict)
            and not grant.get("revoked")
            and float(grant.get("tokens_valid_until") or 0) > now
        }

        def _keep_code(value: dict[str, Any]) -> bool:
            if value.get("used"):
                return value.get("grant_id") in live
            return float(value.get("expires_at", 0)) > now

        def _keep_token(value: dict[str, Any]) -> bool:
            if value.get("rotated"):
                return value.get("grant_id") in live
            return value.get("grant_id") in live and float(value.get("expires_at", 0)) > now

        data["codes"] = {
            key: value for key, value in data["codes"].items() if isinstance(value, dict) and _keep_code(value)
        }
        data["tokens"] = {
            key: value for key, value in data["tokens"].items() if isinstance(value, dict) and _keep_token(value)
        }
        referenced = {
            value.get("grant_id")
            for bucket in (data["codes"], data["tokens"])
            for value in bucket.values()
            if isinstance(value, dict) and value.get("grant_id") is not None
        }

        def _keep_grant(key: str, grant: dict[str, Any]) -> bool:
            gid = grant.get("id")
            if gid in referenced or key in referenced:
                return True
            if grant.get("revoked"):
                revoked_at = grant.get("revoked_at")
                stamp = float(revoked_at if revoked_at is not None else (grant.get("created_at") or 0))
                return stamp + self.refresh_ttl > now
            raw_until = grant.get("tokens_valid_until")
            if raw_until is not None:
                return float(raw_until) > now
            return float(grant.get("created_at") or 0) + self.code_ttl > now

        data["grants"] = {
            key: grant
            for key, grant in data["grants"].items()
            if isinstance(grant, dict) and _keep_grant(key, grant)
        }
        data["oidc_txns"] = {
            key: value
            for key, value in data["oidc_txns"].items()
            if isinstance(value, dict)
            and float(value.get("expires_at", float(value.get("created_at", 0)) + 600.0)) > now
        }
        data["oidc_iat"] = {
            key: value
            for key, value in data["oidc_iat"].items()
            if isinstance(value, dict) and float(value.get("exp", 0)) >= now
        }

    def save_oidc_txn(
        self,
        state_key: str,
        txn: dict[str, Any],
        *,
        ttl_s: float = 600.0,
        max_pending: int = 256,
    ) -> None:
        """Persist a pending OIDC authorization transaction across replicas."""

        def apply(data: dict[str, Any]) -> None:
            now = _now()
            txns = {
                k: v
                for k, v in data["oidc_txns"].items()
                if isinstance(v, dict)
                and float(v.get("created_at", 0.0)) >= now - ttl_s
                and float(v.get("expires_at", float(v.get("created_at", 0.0)) + ttl_s)) > now
            }
            data["oidc_txns"] = txns
            if state_key not in txns and len(txns) >= max_pending:
                raise OAuthLimit("too many pending sign-ins")
            entry = dict(txn)
            created_at = float(entry.get("created_at", now))
            entry["created_at"] = created_at
            entry["expires_at"] = min(float(entry.get("expires_at", created_at + ttl_s)), now + ttl_s)
            txns[state_key] = entry

        self._mutate(apply)

    def pop_oidc_txn(self, state_key: str, *, ttl_s: float = 600.0) -> dict[str, Any] | None:
        """Atomically consume a pending OIDC transaction if it exists and is unexpired."""
        found: dict[str, Any] | None = None

        def apply(data: dict[str, Any]) -> None:
            nonlocal found
            entry = data["oidc_txns"].pop(state_key, None)
            if not isinstance(entry, dict):
                return
            now = _now()
            created_at = float(entry.get("created_at", 0.0))
            expires_at = float(entry.get("expires_at", created_at + ttl_s))
            if created_at < now - ttl_s or expires_at <= now:
                return
            found = dict(entry)

        self._mutate(apply)
        return found

    def check_and_update_oidc_iat(
        self,
        client_id: str,
        *,
        iat: int | None,
        exp: int,
    ) -> bool:
        """Check and advance the highest seen JWT iat for client_id across replicas.

        Uses a read-only fast path when the stored iat already matches and exp covers
        the presented token, avoiding unnecessary writes on repeat requests.
        """
        norm_iat = int(iat) if iat is not None else None
        norm_exp = int(exp)

        def _evaluate(entry: Any, now: float) -> bool | None:
            if not isinstance(entry, dict):
                return None
            raw_exp = entry.get("exp")
            raw_iat = entry.get("iat")
            if not isinstance(raw_exp, (int, float)) or isinstance(raw_exp, bool):
                return None
            if float(raw_exp) < now:
                return None
            if not isinstance(raw_iat, (int, float)) or isinstance(raw_iat, bool):
                return None
            stored_iat = int(raw_iat)
            stored_exp = int(raw_exp)
            if stored_iat > 0 and (norm_iat is None or norm_iat < stored_iat):
                return False
            if norm_iat is not None and norm_iat == stored_iat and stored_exp >= norm_exp:
                return True
            if norm_iat is None and stored_iat == 0 and stored_exp >= norm_exp:
                return True
            return None

        fast_result: bool | None = None

        def read_check(data: dict[str, Any]) -> None:
            nonlocal fast_result
            fast_result = _evaluate(data["oidc_iat"].get(client_id), _now())

        self._read_locked(read_check)
        if fast_result is not None:
            return fast_result

        def apply(data: dict[str, Any]) -> bool:
            now = _now()
            iat_map = {
                cid: val
                for cid, val in data["oidc_iat"].items()
                if isinstance(val, dict) and float(val.get("exp", 0)) >= now
            }
            data["oidc_iat"] = iat_map
            existing = iat_map.get(client_id)
            decided = _evaluate(existing, now)
            if decided is not None:
                return decided
            new_iat = norm_iat if norm_iat is not None else 0
            new_exp = norm_exp
            if (
                isinstance(existing, dict)
                and int(existing.get("iat", -1)) == new_iat
            ):
                new_exp = max(new_exp, int(existing.get("exp", 0)))
            iat_map[client_id] = {"iat": new_iat, "exp": new_exp}
            return True

        return bool(self._mutate(apply))

    def register_client(self, record: dict[str, Any]) -> dict[str, Any]:
        def apply(data: dict[str, Any]) -> dict[str, Any]:
            if len(data["clients"]) >= MAX_CLIENTS:
                raise OAuthLimit("too many registered clients")
            client_id = str(uuid.uuid4())
            stored = {
                "client_id": client_id,
                "redirect_uris": list(record["redirect_uris"]),
                "grant_types": list(record["grant_types"]),
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
                "client_name": record.get("client_name"),
                "client_id_issued_at": int(_now()),
            }
            data["clients"][client_id] = stored
            return stored

        return self._mutate(apply)

    def get_client(self, client_id: str) -> dict[str, Any] | None:
        found: dict[str, Any] | None = None

        def apply(data: dict[str, Any]) -> None:
            nonlocal found
            client = data["clients"].get(client_id)
            found = dict(client) if isinstance(client, dict) else None

        self._read_locked(apply)
        return found

    def create_transaction(self, record: dict[str, Any]) -> dict[str, Any]:
        def apply(data: dict[str, Any]) -> dict[str, Any]:
            pending = data["transactions"]
            if len(pending) >= MAX_TRANSACTIONS:
                raise OAuthLimit("too many pending transactions")
            txn_id = secrets.token_urlsafe(32)
            csrf = secrets.token_urlsafe(32)
            stored = {
                "id": txn_id,
                "csrf": csrf,
                "client_id": record["client_id"],
                "client_name": record.get("client_name"),
                "redirect_uri": record["redirect_uri"],
                "code_challenge": record["code_challenge"],
                "state": record.get("state"),
                "resource": record["resource"],
                "expires_at": _now() + 600,
            }
            pending[txn_id] = stored
            return dict(stored)

        return self._mutate(apply)

    def get_transaction(self, txn_id: str) -> dict[str, Any] | None:
        found: dict[str, Any] | None = None

        def apply(data: dict[str, Any]) -> None:
            nonlocal found
            txn = data["transactions"].get(txn_id)
            if isinstance(txn, dict) and float(txn.get("expires_at", 0)) > _now():
                found = dict(txn)

        self._read_locked(apply)
        return found

    def rotate_csrf(self, txn_id: str) -> str | None:
        fresh: str | None = None

        def apply(data: dict[str, Any]) -> None:
            nonlocal fresh
            txn = data["transactions"].get(txn_id)
            if not isinstance(txn, dict) or float(txn.get("expires_at", 0)) <= _now():
                return
            fresh = secrets.token_urlsafe(32)
            txn["csrf"] = fresh

        self._mutate(apply)
        return fresh

    def issue_code(self, txn_id: str, bot_client_id: str) -> str | None:
        """Consume a consent transaction and return a raw authorization code, or None."""
        raw_code: str | None = None

        def apply(data: dict[str, Any]) -> None:
            nonlocal raw_code
            txn = data["transactions"].get(txn_id)
            if not isinstance(txn, dict) or float(txn.get("expires_at", 0)) <= _now():
                return
            active = [g for g in data["grants"].values() if not g.get("revoked")]
            if len(active) >= MAX_GRANTS:
                raise OAuthLimit("too many grants")
            grant_id = uuid.uuid4().hex
            code = secrets.token_urlsafe(32)
            data["grants"][grant_id] = {
                "id": grant_id,
                "oauth_client_id": txn["client_id"],
                "bot_client_id": bot_client_id,
                "redirect_uri": txn["redirect_uri"],
                "resource": txn["resource"],
                "created_at": int(_now()),
                "revoked": False,
            }
            data["codes"][token_hash(code)] = {
                "grant_id": grant_id,
                "client_id": txn["client_id"],
                "code_challenge": txn["code_challenge"],
                "redirect_uri": txn["redirect_uri"],
                "resource": txn["resource"],
                "expires_at": _now() + self.code_ttl,
                "used": False,
            }
            data["transactions"].pop(txn_id, None)
            raw_code = code

        self._mutate(apply)
        return raw_code

    def exchange_code(
        self,
        *,
        client_id: str,
        code: str,
        redirect_uri: str,
        code_verifier: str,
        resource: str,
        expected_resource: str,
    ) -> dict[str, Any]:
        def apply(data: dict[str, Any]) -> dict[str, Any]:
            digest = token_hash(code)
            rec = data["codes"].get(digest)
            if not isinstance(rec, dict) or rec.get("client_id") != client_id:
                return _err("invalid_grant", "authorization code is not valid")
            grant = data["grants"].get(rec.get("grant_id"))
            if not isinstance(grant, dict) or grant.get("revoked"):
                return _err("invalid_grant", "authorization code is not valid")
            if rec.get("used"):
                grant["revoked"] = True
                grant["revoked_at"] = int(_now())
                return _err("invalid_grant", "authorization code has already been used")
            if float(rec.get("expires_at", 0)) <= _now():
                data["codes"].pop(digest, None)
                return _err("invalid_grant", "authorization code is not valid")
            rec["used"] = True
            if redirect_uri != rec.get("redirect_uri"):
                return _err("invalid_grant", "redirect_uri does not match")
            if not _resource_ok(resource, expected_resource, str(rec.get("resource") or "")):
                return _err("invalid_target", "resource is not this server")
            if not _pkce_ok(code_verifier, str(rec.get("code_challenge") or "")):
                return _err("invalid_grant", "code_verifier is not valid")
            access, refresh, expires_in = self._issue_tokens(data, grant)
            return _ok(access, refresh, expires_in)

        return self._mutate(apply)

    def exchange_refresh(
        self,
        *,
        client_id: str,
        refresh_token: str,
        resource: str,
        expected_resource: str,
        client_allowed: Callable[[str], bool] | None = None,
    ) -> dict[str, Any]:
        def apply(data: dict[str, Any]) -> dict[str, Any]:
            digest = token_hash(refresh_token)
            rec = data["tokens"].get(digest)
            if not isinstance(rec, dict) or rec.get("kind") != "refresh" or rec.get("client_id") != client_id:
                return _err("invalid_grant", "refresh token is not valid")
            grant = data["grants"].get(rec.get("grant_id"))
            if not isinstance(grant, dict) or grant.get("revoked"):
                return _err("invalid_grant", "refresh token is not valid")
            if rec.get("rotated"):
                grant["revoked"] = True
                grant["revoked_at"] = int(_now())
                return _err("invalid_grant", "refresh token has already been used")
            if float(rec.get("expires_at", 0)) <= _now():
                return _err("invalid_grant", "refresh token is not valid")
            if not _resource_ok(resource, expected_resource, str(rec.get("resource") or "")):
                return _err("invalid_target", "resource is not this server")
            if client_allowed is not None:
                bot = grant.get("bot_client_id")
                if not isinstance(bot, str) or not bot or not client_allowed(bot):
                    grant["revoked"] = True
                    grant["revoked_at"] = int(_now())
                    return _err("invalid_grant", "refresh token is not valid")
            rec["rotated"] = True
            access, refresh, expires_in = self._issue_tokens(data, grant)
            return _ok(access, refresh, expires_in)

        return self._mutate(apply)

    def _issue_tokens(self, data: dict[str, Any], grant: dict[str, Any]) -> tuple[str, str, int]:
        access = secrets.token_urlsafe(32)
        refresh = secrets.token_urlsafe(32)
        now = int(_now())
        # Reuse tombstones are kept until this instant, and rotation moves it forward.
        grant["tokens_valid_until"] = now + self.refresh_ttl
        resource = grant["resource"]
        client_id = grant["oauth_client_id"]
        data["tokens"][token_hash(access)] = {
            "kind": "access",
            "grant_id": grant["id"],
            "client_id": client_id,
            "resource": resource,
            "expires_at": now + self.access_ttl,
            "rotated": False,
        }
        data["tokens"][token_hash(refresh)] = {
            "kind": "refresh",
            "grant_id": grant["id"],
            "client_id": client_id,
            "resource": resource,
            "expires_at": now + self.refresh_ttl,
            "rotated": False,
        }
        return access, refresh, self.access_ttl

    def verify_access(self, raw: str) -> tuple[str, int, str] | None:
        """Return `(bot client id, expires_at, resource)` for a live access token."""
        found: tuple[str, int, str] | None = None

        def apply(data: dict[str, Any]) -> None:
            nonlocal found
            rec = data["tokens"].get(token_hash(raw))
            if not isinstance(rec, dict) or rec.get("kind") != "access":
                return
            if float(rec.get("expires_at", 0)) <= _now():
                return
            grant = data["grants"].get(rec.get("grant_id"))
            if not isinstance(grant, dict) or grant.get("revoked"):
                return
            bot = grant.get("bot_client_id")
            if not isinstance(bot, str) or not bot:
                return
            found = (bot, int(rec["expires_at"]), str(rec.get("resource") or ""))

        self._read_locked(apply)
        return found

    def list_grants(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []

        def apply(data: dict[str, Any]) -> None:
            for grant in data["grants"].values():
                if isinstance(grant, dict):
                    rows.append(
                        {
                            "id": grant.get("id"),
                            "bot_client_id": grant.get("bot_client_id"),
                            "oauth_client_id": grant.get("oauth_client_id"),
                            "redirect_uri": grant.get("redirect_uri"),
                            "created_at": grant.get("created_at"),
                            "revoked": bool(grant.get("revoked")),
                        }
                    )

        if not self._has_backing():
            return []
        self._read_locked(apply)
        rows.sort(key=lambda row: (bool(row["revoked"]), str(row["created_at"])))
        return rows

    def revoke(self, target: str) -> int:
        """Revoke one grant id, or every active grant bound to a bot client id."""
        count = 0

        def apply(data: dict[str, Any]) -> None:
            nonlocal count
            grants = [g for g in data["grants"].values() if isinstance(g, dict)]
            by_id = [g for g in grants if g.get("id") == target]
            chosen = by_id or [g for g in grants if g.get("bot_client_id") == target]
            for grant in chosen:
                if not grant.get("revoked"):
                    grant["revoked"] = True
                    grant["revoked_at"] = int(_now())
                    count += 1

        if not self._has_backing():
            return 0
        self._mutate(apply)
        return count

    def revoke_bot(self, bot_client_id: str) -> int:
        return self.revoke(bot_client_id)


class OAuthStore(_BaseOAuthStore):
    """The `oauth/state.json` file inside a data directory."""

    def __init__(
        self,
        data_dir: Path,
        *,
        create: bool = True,
        access_ttl: int = 3600,
        code_ttl: int = 60,
        refresh_ttl: int = 30 * 24 * 3600,
    ) -> None:
        super().__init__(access_ttl=access_ttl, code_ttl=code_ttl, refresh_ttl=refresh_ttl)
        self.data_dir = data_dir
        self.directory = data_dir / "oauth"
        self.path = self.directory / "state.json"
        self._thread = threading.Lock()
        self._ready = True
        if create:
            self._ensure_dir()
        elif not self.path.is_file() or self.path.is_symlink():
            self._ready = False

    def _has_backing(self) -> bool:
        return self._ready or self.path.is_file()

    def _ensure_dir(self) -> None:
        if self.directory.is_symlink():
            raise ValueError("OAuth data directory must not be a symlink")
        self.directory.mkdir(parents=True, exist_ok=True)
        _chmod(self.directory, 0o700)

    def _acquire_lock(self, *, exclusive: bool) -> int | None:
        if not self.directory.is_dir():
            return None
        lock_file = self.directory / ".lock"
        if not exclusive and not lock_file.exists():
            return None
        if lock_file.is_symlink():
            raise ValueError("OAuth lock file must not be a symlink")
        mode = dblock._EXCLUSIVE if exclusive else dblock._SHARED
        try:
            fd = dblock._lock(lock_file, mode, timeout_s=10.0, poll_s=0.02)
        except PermissionError:
            if not exclusive:
                return None
            raise
        if fd is None:
            raise ValueError("OAuth state file is busy")
        if exclusive:
            _chmod(lock_file, 0o600)
        return fd

    def _read(self) -> dict[str, Any] | None:
        """The state object, an empty one when the file is absent, or None when it is unusable.

        None means the caller must not replace the file. A corrupt or symlinked state file
        fails closed instead of being overwritten with an empty store.
        """
        if not self.path.exists():
            return _empty_state()
        if self.path.is_symlink() or not self.path.is_file():
            return None
        try:
            raw = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return None
        return _parse_state(raw)

    def _write(self, data: dict[str, Any]) -> None:
        self._ensure_dir()
        if self.path.is_symlink():
            raise ValueError("OAuth state file must not be a symlink")
        text = json.dumps(data, separators=(",", ":"), sort_keys=True)
        tmp_name = f".state.json.tmp.{os.getpid()}"
        tmp = self.directory / tmp_name
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(tmp, flags, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        _chmod(tmp, 0o600)
        os.replace(tmp, self.path)
        _chmod(self.path, 0o600)

    def _read_locked(self, fn: Callable[[dict[str, Any]], Any]) -> Any:
        if not self._has_backing():
            return fn(_empty_state())
        with self._thread:
            fd = self._acquire_lock(exclusive=False)
            try:
                data = self._read()
                if data is None:
                    raise ValueError("OAuth state file is unreadable")
                return fn(data)
            finally:
                if fd is not None:
                    dblock.release(fd)

    def _mutate(self, fn: Callable[[dict[str, Any]], Any]) -> Any:
        if not self._has_backing():
            return fn(_empty_state())
        with self._thread:
            fd = self._acquire_lock(exclusive=True)
            try:
                data = self._read()
                if data is None:
                    raise ValueError("OAuth state file is unreadable")
                self._purge(data)
                result = fn(data)
                self._write(data)
                return result
            finally:
                if fd is not None:
                    dblock.release(fd)


class PostgresOAuthStore(_BaseOAuthStore):
    """Shared multi-replica OAuth 2.1 state stored in Postgres `oauth_state`."""

    def __init__(
        self,
        dsn: str,
        *,
        connect_fn: Callable[[str], Any] | None = None,
        access_ttl: int = 3600,
        code_ttl: int = 60,
        refresh_ttl: int = 30 * 24 * 3600,
    ) -> None:
        cleaned = (dsn or "").strip()
        if not cleaned or not is_postgres_url(cleaned):
            raise ValueError("PostgresOAuthStore requires a postgresql:// or postgres:// URL")
        super().__init__(access_ttl=access_ttl, code_ttl=code_ttl, refresh_ttl=refresh_ttl)
        self._dsn = cleaned
        self._connect_fn = connect_fn
        self._lock = threading.Lock()
        self._conn: Any = None
        self._schema_ready = False

    def __repr__(self) -> str:
        return (
            f"PostgresOAuthStore(access_ttl={self.access_ttl}, "
            f"code_ttl={self.code_ttl}, refresh_ttl={self.refresh_ttl})"
        )

    def _open_conn(self) -> Any:
        if self._conn is not None:
            return self._conn
        try:
            if self._connect_fn is not None:
                conn = self._connect_fn(self._dsn)
            else:
                import psycopg

                conn = psycopg.connect(self._dsn, connect_timeout=5)
        except Exception:
            logger.error("Could not connect to Postgres OAuth state backend")
            raise ValueError("OAuth state store is unavailable") from None
        self._conn = conn
        return conn

    def _drop_conn(self) -> None:
        self._schema_ready = False
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _ensure_schema(self, conn: Any) -> None:
        if self._schema_ready:
            return
        cur = conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS oauth_state ("
            "id INTEGER PRIMARY KEY, "
            "state_json JSONB NOT NULL, "
            "updated_at DOUBLE PRECISION NOT NULL"
            ")"
        )
        cur.execute(
            "INSERT INTO oauth_state (id, state_json, updated_at) "
            "VALUES (1, %s::jsonb, %s) ON CONFLICT (id) DO NOTHING",
            (json.dumps(_empty_state(), separators=(",", ":"), sort_keys=True), _now()),
        )
        conn.commit()
        self._schema_ready = True

    def _read_locked(self, fn: Callable[[dict[str, Any]], Any]) -> Any:
        with self._lock:
            raw: Any = None
            reseeded = False
            for attempt in range(2):
                was_cached = self._conn is not None
                try:
                    conn = self._open_conn()
                    self._ensure_schema(conn)
                    cur = conn.cursor()
                    cur.execute("SELECT state_json FROM oauth_state WHERE id = 1")
                    raw = _extract_first_col(cur.fetchone())
                    if raw is None:
                        cur.execute(
                            "INSERT INTO oauth_state (id, state_json, updated_at) "
                            "VALUES (1, %s::jsonb, %s) ON CONFLICT (id) DO NOTHING",
                            (json.dumps(_empty_state(), separators=(",", ":"), sort_keys=True), _now()),
                        )
                        reseeded = True
                    conn.commit()
                    break
                except ValueError:
                    self._drop_conn()
                    raise
                except Exception:
                    try:
                        if self._conn is not None:
                            self._conn.rollback()
                    except Exception:
                        pass
                    self._drop_conn()
                    if attempt == 0 and was_cached:
                        continue
                    logger.error("Failed reading Postgres OAuth state")
                    raise ValueError("OAuth state store is unreadable") from None
            data = _empty_state() if reseeded and raw is None else _parse_state(raw)
            if data is None:
                raise ValueError("OAuth state store is unreadable")
            return fn(data)

    def _mutate(self, fn: Callable[[dict[str, Any]], Any]) -> Any:
        with self._lock:
            for attempt in range(2):
                was_cached = self._conn is not None
                try:
                    conn = self._open_conn()
                    self._ensure_schema(conn)
                    cur = conn.cursor()
                    cur.execute("SELECT state_json FROM oauth_state WHERE id = 1 FOR UPDATE")
                    raw = _extract_first_col(cur.fetchone())
                    if raw is None:
                        cur.execute(
                            "INSERT INTO oauth_state (id, state_json, updated_at) "
                            "VALUES (1, %s::jsonb, %s) ON CONFLICT (id) DO NOTHING",
                            (json.dumps(_empty_state(), separators=(",", ":"), sort_keys=True), _now()),
                        )
                        cur.execute("SELECT state_json FROM oauth_state WHERE id = 1 FOR UPDATE")
                        raw = _extract_first_col(cur.fetchone())
                    data = _parse_state(raw)
                    if data is None:
                        conn.rollback()
                        raise ValueError("OAuth state store is unreadable")
                    self._purge(data)
                    result = fn(data)
                    text = json.dumps(data, separators=(",", ":"), sort_keys=True)
                    cur.execute(
                        "UPDATE oauth_state SET state_json = %s::jsonb, updated_at = %s WHERE id = 1",
                        (text, _now()),
                    )
                    conn.commit()
                    return result
                except (OAuthLimit, ValueError):
                    try:
                        if self._conn is not None:
                            self._conn.rollback()
                    except Exception:
                        self._drop_conn()
                    raise
                except Exception:
                    try:
                        if self._conn is not None:
                            self._conn.rollback()
                    except Exception:
                        pass
                    self._drop_conn()
                    if attempt == 0 and was_cached:
                        continue
                    logger.error("Failed updating Postgres OAuth state")
                    raise ValueError("OAuth state store is unreadable") from None
            raise ValueError("OAuth state store is unreadable")

    def close(self) -> None:
        with self._lock:
            self._drop_conn()


def revoke_bot_if_present(data_dir: Path, bot_client_id: str) -> int:
    """Revoke grants for a bot when OAuth state exists. Does not create the directory."""
    state = data_dir / "oauth" / "state.json"
    if not state.is_file() or state.is_symlink():
        return 0
    return OAuthStore(data_dir, create=False).revoke_bot(bot_client_id)


def _resource_ok(presented: str, expected: str, stored: str) -> bool:
    if not presented:
        return False
    got = _norm_resource(presented)
    return got == _norm_resource(expected) and got == _norm_resource(stored)


def _err(error: str, description: str) -> dict[str, Any]:
    return {"ok": False, "error": error, "error_description": description}


def _ok(access: str, refresh: str, expires_in: int) -> dict[str, Any]:
    return {
        "ok": True,
        "access_token": access,
        "refresh_token": refresh,
        "expires_in": expires_in,
        "token_type": "Bearer",
        "scope": "mcp",
    }

