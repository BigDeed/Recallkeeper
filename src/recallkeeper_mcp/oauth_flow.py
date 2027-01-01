"""Optional OAuth 2.1 endpoints for remote MCP clients that require a sign-in.

Off unless the server is built with OAuth enabled. Static bearer tokens keep working:
the verifier tries them first, then OAuth access tokens. An access token is accepted
only when the bot client it was bound to still has its policy installed, and that
client id is what tool checks already use.

Threat model, in short. The public client is untrusted. It can register only redirect
URIs on the allowlist, must use PKCE S256, and must send this server's resource.
The authorization code is delivered only to that exact redirect. The owner proves
control by typing an existing bot token or the configured owner passphrase, which
binds the grant to that one bot client. The consent form carries a cookie and a
matching hidden field so another site cannot submit it. The page cannot be framed.
Consent failures are rate limited and compared in constant time. Codes and tokens
are stored only as hashes. An authorization code or refresh token that is presented
twice revokes the grant. The issuer URL is configuration, never the request Host.
"""

from __future__ import annotations

import anyio.to_thread
import functools
import hashlib
import hmac
import html
import json
import logging
import re
import secrets
import time
from typing import Any
from urllib.parse import urlencode, urlsplit

import jwt
from mcp.server.auth.provider import AccessToken
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from recallkeeper_mcp.auth import FileTokenVerifier, read_token_file
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.oauth_config import (
    OAuthConfigError,
    discovery_paths,
    endpoint_paths,
    mount_prefixes,
    normalize_base_path,
    normalize_public_url,
    redirect_allowed,
    redirect_patterns,
)
from recallkeeper_mcp.oauth_store import (
    OAuthLimit,
    OAuthStore,
    PostgresOAuthStore,
    is_postgres_url,
)
from recallkeeper_mcp.oidc_auth import (
    OidcVerifier,
    _validate_endpoint_url,
    build_oidc_login_url,
    exchange_oidc_code,
    generate_pkce_pair,
    validate_oidc_callback,
)
from recallkeeper_mcp.rate_limit import _trusted_client_ip

logger = logging.getLogger(__name__)

_CHALLENGE_RE = re.compile(r"^[A-Za-z0-9_-]{43,128}$")
_COOKIE = "rk_oauth_csrf"
_OIDC_COOKIE = "rk_oidc_state"
_MAX_OIDC_TXNS = 256
_SECURE_HEADERS = {
    "Cache-Control": "no-store",
    "Pragma": "no-cache",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": (
        "frame-ancestors 'none'; default-src 'none'; style-src 'unsafe-inline'; "
        "base-uri 'none'; form-action 'self'"
    ),
}
_CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type, Authorization, MCP-Protocol-Version",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
}
_REJECTED = "Those credentials were not accepted."
_LIMITED = "Too many attempts. Wait and try again."
_EXPIRED = "This sign-in has expired. Close this page and start again from the client."


class AttemptLimiter:
    """A fixed window of failures, keyed by client address."""

    def __init__(
        self,
        limit: int,
        window: float = 600.0,
        *,
        max_keys: int = 4096,
        sweep_interval: float = 30.0,
    ) -> None:
        self.limit = max(1, limit)
        self.window = window
        self.max_keys = max(1, max_keys)
        self.sweep_interval = min(sweep_interval, max(window, 0.0))
        self._hits: dict[str, list[float]] = {}
        self._next_sweep = time.monotonic() + self.sweep_interval

    def reached(self, key: str) -> bool:
        now = time.monotonic()
        self._prune(key, now)
        if now >= self._next_sweep:
            self._sweep(now)
        if key not in self._hits and len(self._hits) >= self.max_keys:
            self._sweep(now)
            if len(self._hits) >= self.max_keys:
                return True
        return len(self._hits.get(key, ())) >= self.limit

    def add(self, key: str) -> None:
        now = time.monotonic()
        self._prune(key, now)
        if now >= self._next_sweep or (key not in self._hits and len(self._hits) >= self.max_keys):
            self._sweep(now)
        if key not in self._hits and len(self._hits) >= self.max_keys:
            return
        self._hits.setdefault(key, []).append(now)

    def _prune(self, key: str, now: float | None = None) -> None:
        stamp_now = time.monotonic() if now is None else now
        existing = self._hits.get(key)
        if existing is None:
            return
        kept = [stamp for stamp in existing if stamp_now - stamp < self.window]
        if kept:
            self._hits[key] = kept
        else:
            del self._hits[key]

    def _sweep(self, now: float) -> None:
        for key in list(self._hits.keys()):
            self._prune(key, now)
        self._next_sweep = now + self.sweep_interval


class ResourceMetadataMiddleware:
    """Add RFC 9728 resource_metadata to the /mcp 401, and leave every other response alone."""

    def __init__(self, app: Any, metadata_url: str, mcp_path: str = "/mcp") -> None:
        self.app = app
        self.metadata_url = metadata_url
        self.mcp_path = mcp_path

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("path") != self.mcp_path:
            await self.app(scope, receive, send)
            return

        async def send_with_metadata(message: dict) -> None:
            if message.get("type") == "http.response.start" and message.get("status") == 401:
                extra = f', resource_metadata="{self.metadata_url}"'
                headers: list[tuple[bytes, bytes]] = []
                replaced = False
                for key, value in message.get("headers", []):
                    if key.lower() == b"www-authenticate":
                        text = value.decode("latin-1")
                        if "resource_metadata" not in text.lower():
                            text = text + extra
                        headers.append((key, text.encode("latin-1")))
                        replaced = True
                    else:
                        headers.append((key, value))
                if not replaced:
                    headers.append((b"www-authenticate", f'Bearer error="invalid_token"{extra}'.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_metadata)


class DualTokenVerifier:
    """Static bearer tokens first, then OAuth access tokens bound to the same policies."""

    def __init__(self, static: FileTokenVerifier, service: OAuthService) -> None:
        self._static = static
        self._service = service

    async def verify_token(self, token: str) -> AccessToken | None:
        if not token:
            return None
        found = await self._static.verify_token(token)
        if found is not None:
            return found
        try:
            verified = await anyio.to_thread.run_sync(self._service.store.verify_access, token)
        except ValueError:
            logger.error("OAuth state file is unreadable; rejecting the bearer token")
            return None
        if verified is None:
            return None
        bot, expires_at, resource = verified
        if resource.rstrip("/") != self._service.resource.rstrip("/"):
            return None
        # Keep FileTokenVerifier.refresh() on the event loop thread; offload revoke disk I/O.
        if not self._service.static.client_has_policy(bot):
            try:
                await anyio.to_thread.run_sync(self._service.store.revoke_bot, bot)
            except ValueError:
                logger.error("OAuth state file is unreadable; could not revoke client %s", bot)
            else:
                logger.info("OAuth grant revoked because client %s no longer has a policy", bot)
            return None
        return AccessToken(
            token=token,
            client_id=bot,
            scopes=["mcp"],
            expires_at=expires_at,
            resource=resource,
        )

    @property
    def healthy(self) -> bool:
        return self._static.healthy

    def request_reload(self) -> None:
        self._static.request_reload()

    @property
    def policies(self) -> dict:
        return self._static.policies


class OAuthService:
    """Discovery, dynamic registration, consent and token issuance."""

    def __init__(
        self,
        *,
        static: FileTokenVerifier,
        store: OAuthStore | PostgresOAuthStore,
        issuer: str,
        resource: str,
        patterns: tuple[str, ...],
        prefixes: list[str],
        passphrase: str | None,
        failure_limit: int,
        trust_proxy: bool = False,
        oidc_verifier: OidcVerifier | None = None,
        oidc_client_id: str | None = None,
        oidc_client_secret: str | None = None,
        oidc_authorize_url: str | None = None,
        oidc_token_url: str | None = None,
        oidc_redirect_uri: str | None = None,
    ) -> None:
        self.static = static
        self.store = store
        self.issuer = issuer
        self.resource = resource
        self.patterns = patterns
        self.discovery_paths = discovery_paths(prefixes)
        self.endpoint_paths = endpoint_paths(prefixes)
        self.passphrase = passphrase or None
        self.trust_proxy = bool(trust_proxy)
        self.oidc_verifier = oidc_verifier
        self.oidc_client_id = oidc_client_id
        self.oidc_client_secret = oidc_client_secret
        self.oidc_authorize_url = oidc_authorize_url
        self.oidc_token_url = oidc_token_url
        self.oidc_redirect_uri = oidc_redirect_uri or f"{issuer}/oauth/oidc/callback"
        self.failures = AttemptLimiter(failure_limit)
        self.transactions = AttemptLimiter(30)
        self.oidc_logins = AttemptLimiter(20, window=600.0)

    @property
    def resource_metadata_url(self) -> str:
        return f"{self.issuer}/.well-known/oauth-protected-resource"

    def protected_metadata(self) -> dict[str, Any]:
        return {
            "resource": self.resource,
            "authorization_servers": [self.issuer],
            "bearer_methods_supported": ["header"],
            "scopes_supported": ["mcp"],
            "resource_name": "Recallkeeper",
        }

    def authorization_metadata(self) -> dict[str, Any]:
        return {
            "issuer": self.issuer,
            "authorization_endpoint": f"{self.issuer}/authorize",
            "token_endpoint": f"{self.issuer}/token",
            "registration_endpoint": f"{self.issuer}/register",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["none"],
            "scopes_supported": ["mcp"],
        }

    def verify_access_token(self, raw: str) -> AccessToken | None:
        found = self.store.verify_access(raw)
        if found is None:
            return None
        bot, expires_at, resource = found
        if resource.rstrip("/") != self.resource.rstrip("/"):
            return None
        if not self.static.client_has_policy(bot):
            self.store.revoke_bot(bot)
            logger.info("OAuth grant revoked because client %s no longer has a policy", bot)
            return None
        return AccessToken(
            token=raw,
            client_id=bot,
            scopes=["mcp"],
            expires_at=expires_at,
            resource=resource,
        )

    async def discovery(self, request: Request) -> Response:
        if request.method == "OPTIONS":
            return self._empty(204, cors=True)
        document = (
            self.protected_metadata()
            if "oauth-protected-resource" in request.url.path
            else self.authorization_metadata()
        )
        return JSONResponse(document, headers=self._headers(cors=True))

    async def register(self, request: Request) -> Response:
        if request.method == "OPTIONS":
            return self._empty(204, cors=True)
        raw_body = await _read_bounded_body(request)
        if raw_body is None:
            return self._error(413, "invalid_client_metadata", "request is too large", cors=True)
        try:
            body = json.loads(raw_body)
        except (json.JSONDecodeError, UnicodeError):
            return self._error(400, "invalid_client_metadata", "body must be a JSON object", cors=True)
        if not isinstance(body, dict):
            return self._error(400, "invalid_client_metadata", "body must be a JSON object", cors=True)
        uris = body.get("redirect_uris")
        if (
            not isinstance(uris, list)
            or not uris
            or len(uris) > 8
            or not all(isinstance(item, str) for item in uris)
        ):
            return self._error(400, "invalid_client_metadata", "redirect_uris are not allowed", cors=True)
        if any(not redirect_allowed(item, self.patterns) for item in uris):
            return self._error(400, "invalid_client_metadata", "redirect_uri is not allowed", cors=True)
        method = body.get("token_endpoint_auth_method") or "none"
        if method != "none":
            return self._error(400, "invalid_client_metadata", "only public clients are accepted", cors=True)
        grants = body.get("grant_types") or ["authorization_code", "refresh_token"]
        if (
            not isinstance(grants, list)
            or not all(isinstance(item, str) for item in grants)
            or set(grants) != {"authorization_code", "refresh_token"}
        ):
            return self._error(
                400,
                "invalid_client_metadata",
                "grant_types must be authorization_code and refresh_token",
                cors=True,
            )
        responses = body.get("response_types") or ["code"]
        if (
            not isinstance(responses, list)
            or not all(isinstance(item, str) for item in responses)
            or set(responses) != {"code"}
        ):
            return self._error(400, "invalid_client_metadata", "response_types must be code", cors=True)
        try:
            name = _client_name(body.get("client_name"))
        except ValueError:
            return self._error(400, "invalid_client_metadata", "client_name is not valid", cors=True)
        try:
            stored = self.store.register_client(
                {"redirect_uris": uris, "grant_types": grants, "client_name": name}
            )
        except OAuthLimit:
            return self._error(400, "invalid_client_metadata", "too many registered clients", cors=True)
        except ValueError:
            logger.error("OAuth state file is unreadable")
            return self._error(500, "server_error", "registration is unavailable", cors=True)
        logger.info("OAuth client registered id=%s", stored["client_id"])
        public = {
            "client_id": stored["client_id"],
            "client_id_issued_at": stored["client_id_issued_at"],
            "redirect_uris": stored["redirect_uris"],
            "grant_types": stored["grant_types"],
            "response_types": stored["response_types"],
            "token_endpoint_auth_method": "none",
        }
        if stored.get("client_name"):
            public["client_name"] = stored["client_name"]
        return JSONResponse(public, status_code=201, headers=self._headers(cors=True))

    async def authorize(self, request: Request) -> Response:
        if request.method == "POST":
            return await self._authorize_post(request)
        return await self._authorize_get(request)

    async def token(self, request: Request) -> Response:
        if request.method == "OPTIONS":
            return self._empty(204, cors=True)
        raw_body = await _read_bounded_body(request)
        if raw_body is None:
            return self._error(413, "invalid_request", "request is too large", cors=True)
        form = await _replay_request(request, raw_body).form()
        grant_type = _form_str(form, "grant_type")
        client_id = _form_str(form, "client_id")
        try:
            client = self.store.get_client(client_id) if client_id else None
        except ValueError:
            logger.error("OAuth state file is unreadable")
            return self._error(500, "server_error", "token endpoint is unavailable", cors=True)
        if client is None:
            return self._error(401, "invalid_client", "unknown client", cors=True)
        resource = _form_str(form, "resource")
        try:
            if grant_type == "authorization_code":
                result = self.store.exchange_code(
                    client_id=client_id,
                    code=_form_str(form, "code"),
                    redirect_uri=_form_str(form, "redirect_uri"),
                    code_verifier=_form_str(form, "code_verifier"),
                    resource=resource,
                    expected_resource=self.resource,
                )
            elif grant_type == "refresh_token":
                result = self.store.exchange_refresh(
                    client_id=client_id,
                    refresh_token=_form_str(form, "refresh_token"),
                    resource=resource,
                    expected_resource=self.resource,
                    client_allowed=self.static.client_has_policy,
                )
            elif not grant_type:
                return self._error(400, "invalid_request", "grant_type is required", cors=True)
            else:
                return self._error(400, "unsupported_grant_type", "grant_type is not supported", cors=True)
        except ValueError:
            logger.error("OAuth state file is unreadable")
            return self._error(500, "server_error", "token endpoint is unavailable", cors=True)
        if not result.get("ok"):
            status = 400 if result["error"] != "invalid_client" else 401
            return self._error(status, result["error"], result["error_description"], cors=True)
        body = {
            "access_token": result["access_token"],
            "token_type": "Bearer",
            "expires_in": result["expires_in"],
            "refresh_token": result["refresh_token"],
            "scope": "mcp",
        }
        return JSONResponse(body, headers=self._headers(cors=True))

    async def _authorize_get(self, request: Request) -> Response:
        query = request.query_params
        client_id = query.get("client_id") or ""
        redirect_uri = query.get("redirect_uri") or ""
        state = query.get("state")
        try:
            client = self.store.get_client(client_id) if client_id else None
        except ValueError:
            logger.error("OAuth state file is unreadable")
            return self._error(500, "server_error", "sign-in is unavailable")
        registered = bool(
            client
            and redirect_uri in client.get("redirect_uris", [])
            and redirect_allowed(redirect_uri, self.patterns)
        )
        # A state with a newline must not be copied into a Location header.
        can_redirect = registered and not _state_unsafe(state)

        def fail(error: str, description: str) -> Response:
            if can_redirect:
                params = {"error": error, "error_description": description}
                if state is not None:
                    params["state"] = state
                return RedirectResponse(
                    _with_query(redirect_uri, params),
                    status_code=302,
                    headers=self._headers(),
                )
            return self._error(400, error, description)

        if client is None:
            return fail("invalid_request", "unknown client")
        if _state_unsafe(state):
            return fail("invalid_request", "state is not valid")
        if not registered:
            return fail("invalid_request", "redirect_uri is not registered")
        if query.get("response_type") != "code":
            return fail("unsupported_response_type", "response_type must be code")
        challenge = query.get("code_challenge") or ""
        if query.get("code_challenge_method") != "S256" or not _CHALLENGE_RE.fullmatch(challenge):
            return fail("invalid_request", "PKCE S256 code_challenge is required")
        resource = query.get("resource") or ""
        if resource.rstrip("/") != self.resource.rstrip("/"):
            return fail("invalid_target", "resource is not this server")
        scope = query.get("scope")
        if scope is not None and scope != "" and set(scope.split()) != {"mcp"}:
            return fail("invalid_scope", "scope must be mcp")
        peer = _trusted_client_ip(request, trust_proxy=self.trust_proxy)
        if self.transactions.reached(peer):
            return self._error(429, "temporarily_unavailable", "too many sign-in attempts")
        self.transactions.add(peer)
        try:
            txn = self.store.create_transaction(
                {
                    "client_id": client_id,
                    "client_name": client.get("client_name"),
                    "redirect_uri": redirect_uri,
                    "code_challenge": challenge,
                    "state": state,
                    "resource": self.resource,
                }
            )
        except (OAuthLimit, ValueError):
            logger.error("Could not store an OAuth consent transaction")
            return self._error(500, "server_error", "sign-in is unavailable")
        return self._consent(txn, action=request.url.path, message=None, status=200)

    async def _authorize_post(self, request: Request) -> Response:
        raw_body = await _read_bounded_body(request)
        if raw_body is None:
            return self._error(413, "invalid_request", "request is too large")
        form = await _replay_request(request, raw_body).form()
        txn_id = _form_str(form, "txn")
        csrf = _form_str(form, "csrf")
        bot_name = _form_str(form, "bot")
        proof = _form_str(form, "proof")
        peer = _trusted_client_ip(request, trust_proxy=self.trust_proxy)
        try:
            txn = self.store.get_transaction(txn_id) if txn_id else None
        except ValueError:
            logger.error("OAuth state file is unreadable")
            return self._text(_EXPIRED, 400)
        if txn is None:
            return self._text(_EXPIRED, 400)
        cookie = request.cookies.get(_COOKIE, "")
        if not _same(csrf, cookie) or not _same(csrf, str(txn.get("csrf") or "")):
            logger.info("OAuth consent rejected: csrf mismatch")
            return await self._reject(txn, peer, request.url.path, csrf_failed=True)
        if self.failures.reached(peer):
            _bind_client(self.static, bot_name, "x" * 43, self.passphrase)
            return self._text(_LIMITED, 429)
        bound = _bind_client(self.static, bot_name, proof, self.passphrase)
        if bound is None:
            logger.info("OAuth consent rejected for oauth client %s", txn.get("client_id"))
            return await self._reject(txn, peer, request.url.path, csrf_failed=False)
        try:
            code = self.store.issue_code(txn_id, bound)
        except (OAuthLimit, ValueError):
            logger.error("Could not issue an OAuth authorization code")
            return self._text(_EXPIRED, 500)
        if not code:
            return self._text(_EXPIRED, 400)
        logger.info("OAuth grant issued for client %s", bound)
        params = {"code": code}
        if txn.get("state") is not None:
            params["state"] = txn["state"]
        response = RedirectResponse(_with_query(str(txn["redirect_uri"]), params), status_code=302, headers=self._headers())
        response.delete_cookie(_COOKIE, path="/")
        return response

    async def _reject(self, txn: dict[str, Any], peer: str, action: str, *, csrf_failed: bool) -> Response:
        self.failures.add(peer)
        limited = self.failures.reached(peer)
        message = _LIMITED if limited else _REJECTED
        status = 429 if limited else 403
        if csrf_failed and not limited:
            message = _REJECTED
        try:
            fresh = self.store.rotate_csrf(str(txn["id"]))
        except ValueError:
            return self._text(_EXPIRED, 400)
        if not fresh:
            return self._text(_EXPIRED, 400)
        txn = dict(txn)
        txn["csrf"] = fresh
        return self._consent(txn, action=action, message=message, status=status)

    def _consent(self, txn: dict[str, Any], *, action: str, message: str | None, status: int) -> HTMLResponse:
        page = _render_page(txn, action=action, message=message)
        response = HTMLResponse(page, status_code=status, headers=self._headers())
        response.set_cookie(
            _COOKIE,
            str(txn["csrf"]),
            max_age=600,
            httponly=True,
            samesite="lax",
            secure=urlsplit(self.issuer).scheme == "https",
            path="/",
        )
        return response

    def _headers(self, *, cors: bool = False) -> dict[str, str]:
        headers = dict(_SECURE_HEADERS)
        if cors:
            headers.update(_CORS)
        return headers

    def _empty(self, status: int, *, cors: bool) -> Response:
        return Response(status_code=status, headers=self._headers(cors=cors))

    def _error(self, status: int, error: str, description: str, *, cors: bool = False) -> JSONResponse:
        return JSONResponse(
            {"error": error, "error_description": description},
            status_code=status,
            headers=self._headers(cors=cors),
        )

    def _text(self, message: str, status: int) -> HTMLResponse:
        page = (
            "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<title>Recallkeeper sign-in</title></head><body><p>"
            f"{html.escape(message)}</p></body></html>"
        )
        return HTMLResponse(page, status_code=status, headers=self._headers())

    @staticmethod
    def _oidc_cookie_name(state: str) -> str:
        tag = hashlib.sha256(state.encode("utf-8")).hexdigest()[:12]
        return f"{_OIDC_COOKIE}_{tag}"

    async def oidc_login(self, request: Request) -> Response:
        if self.oidc_verifier is None or not self.oidc_client_id:
            return self._error(404, "not_found", "OIDC login is not enabled")
        peer = _trusted_client_ip(request, trust_proxy=self.trust_proxy)
        if self.oidc_logins.reached(peer):
            return self._error(429, "temporarily_unavailable", "too many sign-in attempts")
        self.oidc_logins.add(peer)
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)
        verifier, challenge = generate_pkce_pair()
        auth_url = self.oidc_authorize_url or f"{self.oidc_verifier.issuer.rstrip('/')}/authorize"
        try:
            target = build_oidc_login_url(
                authorization_endpoint=auth_url,
                client_id=self.oidc_client_id,
                redirect_uri=self.oidc_redirect_uri,
                state=state,
                nonce=nonce,
                code_challenge=challenge,
            )
        except ValueError:
            return self._error(500, "server_error", "OIDC login is misconfigured")
        try:
            await anyio.to_thread.run_sync(
                functools.partial(
                    self.store.save_oidc_txn,
                    state,
                    {"nonce": nonce, "code_verifier": verifier, "created_at": time.time()},
                    ttl_s=600.0,
                    max_pending=_MAX_OIDC_TXNS,
                )
            )
        except OAuthLimit:
            return self._error(429, "temporarily_unavailable", "too many pending sign-ins")
        except ValueError:
            return self._error(500, "server_error", "OIDC login is unavailable")
        response = RedirectResponse(target, status_code=302, headers=self._headers())
        response.set_cookie(
            self._oidc_cookie_name(state),
            state,
            max_age=600,
            httponly=True,
            samesite="lax",
            secure=urlsplit(self.issuer).scheme == "https",
            path="/oauth/oidc",
        )
        return response

    async def oidc_callback(self, request: Request) -> Response:
        if self.oidc_verifier is None or not self.oidc_client_id:
            return self._error(404, "not_found", "OIDC login is not enabled")
        query = request.query_params
        state = query.get("state") or ""
        code = query.get("code") or ""
        cookie_name = self._oidc_cookie_name(state) if state else _OIDC_COOKIE
        if cookie_name in request.cookies:
            cookie_state = request.cookies.get(cookie_name, "")
            used_cookie = cookie_name
        else:
            cookie_state = request.cookies.get(_OIDC_COOKIE, "")
            used_cookie = _OIDC_COOKIE
        # Never clear pending cookies on state mismatch (prevents cross-site logout DoS).
        if not state or not _same(state, cookie_state):
            return self._error(400, "invalid_request", "OIDC state mismatch")
        try:
            pending = await anyio.to_thread.run_sync(
                functools.partial(self.store.pop_oidc_txn, state, ttl_s=600.0)
            )
        except ValueError:
            return self._error(500, "server_error", "OIDC sign-in is unavailable")
        if pending is None:
            resp = self._error(400, "invalid_request", "OIDC sign-in session expired or invalid")
            resp.delete_cookie(used_cookie, path="/oauth/oidc")
            return resp
        try:
            valid_code = validate_oidc_callback(
                returned_state=state, expected_state=cookie_state, code=code
            )
        except ValueError:
            resp = self._error(400, "invalid_request", "OIDC state mismatch")
            resp.delete_cookie(used_cookie, path="/oauth/oidc")
            return resp
        nonce = str(pending.get("nonce") or "")
        code_verifier = str(pending.get("code_verifier") or "")
        token_url = self.oidc_token_url or f"{self.oidc_verifier.issuer.rstrip('/')}/token"
        oidc_verifier = self.oidc_verifier
        try:
            access, policy = await anyio.to_thread.run_sync(
                lambda: exchange_oidc_code(
                    token_endpoint=token_url,
                    client_id=self.oidc_client_id or "",
                    client_secret=self.oidc_client_secret,
                    code=valid_code,
                    redirect_uri=self.oidc_redirect_uri,
                    code_verifier=code_verifier,
                    verifier=oidc_verifier,
                    expected_nonce=nonce,
                )
            )
        except Exception:
            resp = self._error(403, "access_denied", "OIDC sign-in was rejected")
            resp.delete_cookie(used_cookie, path="/oauth/oidc")
            return resp
        issued_at: int | float | None = None
        if isinstance(access.token, str) and access.token.count(".") == 2:
            try:
                unverified = jwt.decode(access.token, options={"verify_signature": False})
                raw_iat = unverified.get("iat")
                if isinstance(raw_iat, (int, float)) and not isinstance(raw_iat, bool):
                    issued_at = raw_iat
            except jwt.PyJWTError:
                issued_at = None
        norm_iat = int(issued_at) if issued_at is not None else None
        try:
            iat_allowed = await anyio.to_thread.run_sync(
                functools.partial(
                    self.store.check_and_update_oidc_iat,
                    policy.client_id,
                    iat=norm_iat,
                    exp=int(access.expires_at or 0),
                )
            )
        except ValueError:
            resp = self._error(
                503,
                "temporarily_unavailable",
                "OIDC session could not be registered",
            )
            resp.delete_cookie(used_cookie, path="/oauth/oidc")
            return resp
        if not iat_allowed or not self.static._remember_oidc_policy(
            policy, access.expires_at, issued_at=issued_at
        ):
            resp = self._error(
                503,
                "temporarily_unavailable",
                "OIDC session could not be registered",
            )
            resp.delete_cookie(used_cookie, path="/oauth/oidc")
            return resp
        resp_ok = JSONResponse(
            {
                "ok": True,
                "token_type": "Bearer",
                "access_token": access.token,
                "expires_at": access.expires_at,
                "client_id": access.client_id,
                "principal": policy.principal,
                "role": policy.role,
                "teams": sorted(policy.teams) if policy.teams is not None else None,
            },
            headers=self._headers(),
        )
        resp_ok.delete_cookie(used_cookie, path="/oauth/oidc")
        return resp_ok


def build_oauth_service(
    settings: Settings,
    static: FileTokenVerifier,
    *,
    oidc_verifier: OidcVerifier | None = None,
    oauth_store: OAuthStore | PostgresOAuthStore | None = None,
) -> OAuthService:
    """Validate public URLs and open the on-disk store. Raises OAuthConfigError when misconfigured."""
    if not (settings.oauth_issuer or "").strip():
        raise OAuthConfigError(
            "RECALLKEEPER_OAUTH=1 requires RECALLKEEPER_OAUTH_ISSUER, the public https URL of this server"
        )
    issuer = normalize_public_url(settings.oauth_issuer or "", what="RECALLKEEPER_OAUTH_ISSUER")
    resource = normalize_public_url(
        settings.oauth_resource or issuer, what="RECALLKEEPER_OAUTH_RESOURCE"
    )
    base_path = normalize_base_path(settings.oauth_base_path)
    for label, value in (
        ("access token lifetime", settings.oauth_access_ttl),
        ("authorization code lifetime", settings.oauth_code_ttl),
        ("refresh token lifetime", settings.oauth_refresh_ttl),
        ("consent failure limit", settings.oauth_failure_limit),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise OAuthConfigError(f"OAuth {label} must be a positive integer")
    resolved_oidc = oidc_verifier if oidc_verifier is not None else getattr(static, "_oidc_verifier", None)
    oidc_client_id = (settings.oidc_client_id or "").strip() or None
    oidc_client_secret: str | None = None
    oidc_redirect_uri = (settings.oidc_redirect_uri or "").strip() or None
    if resolved_oidc is not None and oidc_client_id:
        if settings.oidc_client_secret_file is not None:
            try:
                oidc_client_secret = read_token_file(settings.oidc_client_secret_file)
            except ValueError as exc:
                raise OAuthConfigError(f"Invalid RECALLKEEPER_OIDC_CLIENT_SECRET_FILE: {exc}") from None
        if oidc_redirect_uri is not None:
            try:
                oidc_redirect_uri = _validate_endpoint_url(
                    oidc_redirect_uri, what="RECALLKEEPER_OIDC_REDIRECT_URI"
                )
            except ValueError as exc:
                raise OAuthConfigError(str(exc)) from None
    else:
        resolved_oidc = None
        oidc_client_id = None
        oidc_redirect_uri = None
    prefixes = mount_prefixes(issuer, base_path)
    store: OAuthStore | PostgresOAuthStore
    if oauth_store is not None:
        store = oauth_store
    elif is_postgres_url(settings.database_url):
        store = PostgresOAuthStore(
            str(settings.database_url).strip(),
            access_ttl=settings.oauth_access_ttl,
            code_ttl=settings.oauth_code_ttl,
            refresh_ttl=settings.oauth_refresh_ttl,
        )
    else:
        store = OAuthStore(
            settings.data_dir,
            access_ttl=settings.oauth_access_ttl,
            code_ttl=settings.oauth_code_ttl,
            refresh_ttl=settings.oauth_refresh_ttl,
        )
    logger.info("OAuth sign-in enabled, issuer=%s", issuer)
    return OAuthService(
        static=static,
        store=store,
        issuer=issuer,
        resource=resource,
        patterns=redirect_patterns(settings),
        prefixes=prefixes,
        passphrase=settings.oauth_owner_passphrase,
        failure_limit=settings.oauth_failure_limit,
        trust_proxy=settings.trust_proxy,
        oidc_verifier=resolved_oidc,
        oidc_client_id=oidc_client_id,
        oidc_client_secret=oidc_client_secret,
        oidc_redirect_uri=oidc_redirect_uri,
    )


def register_oauth_routes(mcp: Any, service: OAuthService) -> None:
    """Mount discovery and protocol endpoints. Call before the ASGI app is built."""
    for path in service.discovery_paths:
        _mount(mcp, path, ["GET", "OPTIONS"], service.discovery)
    for path, kind in service.endpoint_paths:
        handler = {
            "authorize": service.authorize,
            "token": service.token,
            "register": service.register,
        }[kind]
        methods = ["GET", "POST"] if kind == "authorize" else ["POST", "OPTIONS"]
        _mount(mcp, path, methods, handler)
    if service.oidc_verifier is not None and service.oidc_client_id:
        _mount(mcp, "/oauth/oidc/login", ["GET"], service.oidc_login)
        _mount(mcp, "/oauth/oidc/callback", ["GET"], service.oidc_callback)


def install_resource_metadata(mcp: Any, service: OAuthService) -> None:
    """Wrap the streamable HTTP app so a 401 on /mcp points at protected-resource metadata."""
    original = mcp.streamable_http_app

    def streamable_http_app() -> Any:
        app = original()
        app.add_middleware(
            ResourceMetadataMiddleware,
            metadata_url=service.resource_metadata_url,
            mcp_path="/mcp",
        )
        return app

    mcp.streamable_http_app = streamable_http_app


def _mount(mcp: Any, path: str, methods: list[str], handler: Any) -> None:
    mcp.custom_route(path, methods=methods, include_in_schema=False)(handler)


def _bind_client(
    static: FileTokenVerifier, bot_name: str, proof: str, passphrase: str | None
) -> str | None:
    """The bot client id the proof unlocks, or None. Always compares tokens and the passphrase."""
    if not bot_name or len(bot_name) > 80 or any(ord(char) < 32 for char in bot_name):
        static.match_client("x" * 43)
        _passphrase_ok("x", passphrase)
        return None
    candidate = proof if len(proof) <= 512 else "x"
    if len(proof) > 512:
        static.match_client("x" * 43)
    matched = static.match_client(candidate) if len(proof) <= 512 else None
    passphrase_match = _passphrase_ok(candidate, passphrase)
    if len(proof) > 512:
        return None
    if matched is not None and matched == bot_name and static.client_has_policy(matched):
        return matched
    if passphrase_match and static.client_has_policy(bot_name):
        return bot_name
    return None


def _passphrase_ok(provided: str, expected: str | None) -> bool:
    given = hashlib.sha256(provided.encode("utf-8")).digest()
    dummy = hashlib.sha256(b"recallkeeper-oauth-unset").digest()
    want = hashlib.sha256(expected.encode("utf-8")).digest() if expected else dummy
    same = hmac.compare_digest(given, want)
    return bool(expected) and same


def _client_name(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > 80 or any(ord(char) < 32 for char in value):
        raise ValueError("invalid client_name")
    stripped = value.strip()
    return stripped or None


def _form_str(form: Any, key: str) -> str:
    value = form.get(key)
    return value if isinstance(value, str) else ""


def _same(left: str, right: str) -> bool:
    if not left or not right or len(left) != len(right):
        return False
    return hmac.compare_digest(left, right)


def _state_unsafe(state: str | None) -> bool:
    if state is None:
        return False
    if len(state) > 512:
        return True
    return any(char in state for char in "\r\n\x00")


_MAX_OAUTH_BODY_BYTES = 16384


async def _read_bounded_body(request: Request, limit: int = _MAX_OAUTH_BODY_BYTES) -> bytes | None:
    raw = request.headers.get("content-length") or ""
    if raw.isdigit() and int(raw) > limit:
        return None
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _replay_request(request: Request, body: bytes) -> Request:
    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    return Request(request.scope, receive)


def _with_query(url: str, params: dict[str, str]) -> str:
    query = urlencode(list(params.items()))
    separator = "&" if urlsplit(url).query else "?"
    return url + separator + query


def _render_page(txn: dict[str, Any], *, action: str, message: str | None) -> str:
    name = str(txn.get("client_name") or "An MCP client")
    redirect = str(txn.get("redirect_uri") or "")
    error = f'<p class="error">{html.escape(message)}</p>' if message else ""
    return (
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>Recallkeeper sign-in</title>"
        "<meta name=\"referrer\" content=\"no-referrer\">"
        "<style>body{font-family:sans-serif;max-width:34rem;margin:2rem auto;padding:0 1rem}"
        "label{display:block;margin:1rem 0 .25rem}input{width:100%;box-sizing:border-box}"
        ".error{color:#8a1f11}</style></head><body>"
        "<h1>Allow access to Recallkeeper</h1>"
        f"<p><strong>{html.escape(name)}</strong> is asking to connect.</p>"
        "<p>If you approve, it receives the same access as one existing bot client. "
        "Approve only a sign-in you just started.</p>"
        f"<p>Redirect: {html.escape(redirect)}</p>{error}"
        f'<form method="post" action="{html.escape(action, quote=True)}">'
        f'<input type="hidden" name="txn" value="{html.escape(str(txn.get("id") or ""), quote=True)}">'
        f'<input type="hidden" name="csrf" value="{html.escape(str(txn.get("csrf") or ""), quote=True)}">'
        '<label for="bot">Bot client id</label>'
        '<input id="bot" name="bot" autocomplete="off" required maxlength="80">'
        '<label for="proof">Bot token or owner passphrase</label>'
        '<input id="proof" name="proof" type="password" autocomplete="off" required maxlength="512">'
        '<button type="submit">Allow access</button></form></body></html>'
    )
