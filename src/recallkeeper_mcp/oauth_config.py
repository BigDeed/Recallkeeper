"""Public URL and redirect rules for the optional OAuth authorization server.

Nothing here is read from a request Host header. The issuer and resource are the URLs an
operator configures. Redirect URIs are allowlisted: https callbacks for known MCP clients,
and http only for localhost during development.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from recallkeeper_mcp.config import Settings

# Exact callbacks used by Claude custom connectors, plus localhost for development.
# RECALLKEEPER_OAUTH_REDIRECT_ALLOW replaces this list when it is set.
DEFAULT_REDIRECT_ALLOW: tuple[str, ...] = (
    "https://claude.ai/api/mcp/auth_callback",
    "https://claude.com/api/mcp/auth_callback",
    "http://localhost:*",
    "http://127.0.0.1:*",
)

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1"})


class OAuthConfigError(ValueError):
    """OAuth is enabled but its public URL settings are not usable."""


def normalize_public_url(value: str, *, what: str) -> str:
    """An absolute https URL, or http on localhost, with no query, fragment or userinfo."""
    raw = (value or "").strip()
    if not raw or any(char in raw for char in " \t\r\n\\"):
        raise OAuthConfigError(f"{what} must be an absolute https URL")
    parts = urlsplit(raw)
    host = (parts.hostname or "").lower()
    local_http = parts.scheme == "http" and host in _LOCAL_HOSTS
    if parts.scheme != "https" and not local_http:
        raise OAuthConfigError(f"{what} must be https (http is only allowed for localhost)")
    if parts.fragment or parts.query or parts.username or parts.password:
        raise OAuthConfigError(f"{what} must not include a query, fragment or userinfo")
    if not host:
        raise OAuthConfigError(f"{what} must include a host")
    path = parts.path.rstrip("/")
    try:
        port_num = parts.port
    except ValueError as exc:
        raise OAuthConfigError(f"{what} has an invalid port: {exc}") from None
    port = f":{port_num}" if port_num else ""
    bracketed = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{bracketed}{port}{path}"


def normalize_base_path(value: str) -> str:
    """A single URL path such as `/mcp`. `/` means the site root."""
    raw = (value or "").strip() or "/mcp"
    if not raw.startswith("/") or any(char in raw for char in " \t\r\n?#\\"):
        raise OAuthConfigError("RECALLKEEPER_OAUTH_BASE_PATH must be an absolute path such as /mcp")
    if ".." in raw.split("/"):
        raise OAuthConfigError("RECALLKEEPER_OAUTH_BASE_PATH must not contain '..'")
    trimmed = "/" + raw.strip("/")
    return "/" if trimmed == "/" else trimmed


def mount_prefixes(issuer: str, base_path: str) -> list[str]:
    """Local path prefixes that serve the OAuth endpoints. Empty string means the site root."""
    found: list[str] = []
    issuer_path = urlsplit(issuer).path
    issuer_prefix = "" if issuer_path in ("", "/") else "/" + issuer_path.strip("/")
    base_prefix = "" if base_path == "/" else base_path.rstrip("/")
    for prefix in (issuer_prefix, base_prefix):
        if prefix not in found:
            found.append(prefix)
    return found


def discovery_paths(prefixes: list[str]) -> list[str]:
    """Protected-resource and authorization-server documents, at the root and under each prefix."""
    paths = [
        "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-authorization-server",
        "/.well-known/openid-configuration",
    ]
    for prefix in prefixes:
        suffix = prefix.strip("/")
        if suffix:
            paths.append(f"/.well-known/oauth-protected-resource/{suffix}")
            paths.append(f"/.well-known/oauth-authorization-server/{suffix}")
        if prefix:
            paths.append(f"{prefix}/.well-known/oauth-protected-resource")
            paths.append(f"{prefix}/.well-known/oauth-authorization-server")
            paths.append(f"{prefix}/.well-known/openid-configuration")
    unique: list[str] = []
    for path in paths:
        if path not in unique:
            unique.append(path)
    return unique


def endpoint_paths(prefixes: list[str]) -> list[tuple[str, str]]:
    """`(path, kind)` for authorize, token and register under each mount prefix."""
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for prefix in prefixes:
        base = prefix.rstrip("/")
        for kind in ("authorize", "token", "register"):
            path = f"{base}/{kind}" if base else f"/{kind}"
            if path not in seen:
                seen.add(path)
                pairs.append((path, kind))
    return pairs


def redirect_patterns(settings: Settings) -> tuple[str, ...]:
    if settings.oauth_redirect_allow:
        return settings.oauth_redirect_allow
    return DEFAULT_REDIRECT_ALLOW


def redirect_allowed(uri: str, patterns: tuple[str, ...]) -> bool:
    """True when `uri` is an exact allowlist entry, or an http localhost wildcard match.

    A pattern that ends in `:*` matches that scheme and host with any port and path.
    It is only accepted for http://localhost and http://127.0.0.1. Every other entry
    is an exact string match. Fragments, userinfo and non-https public URIs fail.
    """
    if not uri or len(uri) > 500 or not isinstance(uri, str):
        return False
    lowered = uri.lower()
    if (
        any(ord(char) <= 0x1F or ord(char) == 0x7F or char in " \\@" for char in uri)
        or "%0d" in lowered
        or "%0a" in lowered
        or "%00" in lowered
    ):
        return False
    parts = urlsplit(uri)
    try:
        _ = parts.port
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    if parts.scheme not in ("https", "http") or not host:
        return False
    if parts.fragment or parts.username or parts.password:
        return False
    if parts.scheme == "http" and host not in _LOCAL_HOSTS:
        return False
    for pattern in patterns:
        if pattern.endswith(":*"):
            base = urlsplit(pattern[:-2])
            base_host = (base.hostname or "").lower()
            if base.scheme != "http" or base_host not in _LOCAL_HOSTS:
                continue
            if parts.scheme == base.scheme and host == base_host:
                return True
        elif uri == pattern:
            return True
    return False
