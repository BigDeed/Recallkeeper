"""Outbound review-card webhooks for Slack, Microsoft Teams, and generic JSON endpoints."""

from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import socket
import ssl
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

from recallkeeper_mcp.config import env

log = logging.getLogger(__name__)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_BLOCKED_HOSTNAMES = frozenset({"metadata.google.internal", "metadata.goog"})
_KNOWN_SEVERITIES = ("high", "medium", "low", "info")
_VALID_FORMATS = frozenset({"auto", "slack", "teams", "generic"})


def _parse_noncanonical_ipv4(host: str) -> str | None:
    """Parse decimal/hex/octal/shorthand IPv4 literals via inet_aton into dotted-quad."""
    trimmed = host.rstrip(".")
    if not trimmed:
        return None
    labels = trimmed.split(".")
    if len(labels) > 4:
        return None
    for label in labels:
        if not label:
            return None
        low = label.lower()
        if low.startswith("0x"):
            if len(low) <= 2 or not all(ch in "0123456789abcdef" for ch in low[2:]):
                return None
        elif not all("0" <= ch <= "9" for ch in low):
            return None
    try:
        return socket.inet_ntoa(socket.inet_aton(trimmed))
    except OSError:
        return None


def _allow_private_webhooks() -> bool:
    return (env("WEBHOOK_ALLOW_PRIVATE") or "").strip() == "1"


def _is_blocked_ip(ip_str: str) -> bool:
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(ip_str)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return bool(
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_unspecified
        or addr.is_reserved
        or not addr.is_global
    )


def _is_blocked_hostname(host: str) -> bool:
    normalized = host.rstrip(".").lower()
    if normalized in _LOOPBACK_HOSTS or normalized.endswith(".localhost"):
        return True
    return normalized in _BLOCKED_HOSTNAMES


def _resolve_webhook_targets(host: str, port: int, *, allow_private: bool) -> list[tuple[int, str]]:
    """Resolve `host:port` and reject any non-global address unless `allow_private` is True."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    targets: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()
    for family, _socktype, _proto, _canonname, sockaddr in infos:
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue
        ip_str = str(sockaddr[0])
        if "%" in ip_str:
            if not allow_private:
                raise ValueError("Webhook URL resolves to a scoped/link-local IP address")
        else:
            if not allow_private and _is_blocked_ip(ip_str):
                raise ValueError("Webhook URL resolves to a blocked IP address")
        key = (int(family), ip_str)
        if key not in seen:
            seen.add(key)
            targets.append(key)
    if not targets:
        raise OSError("No usable IP addresses resolved for webhook host")
    return targets


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so validated webhook targets cannot bounce elsewhere."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


def validate_webhook_url(
    url: str,
    *,
    allow_private: bool | None = None,
    resolve_dns: bool = False,
) -> str:
    """Validate an outbound webhook URL (HTTPS required, no userinfo, SSRF-safe IPs)."""
    if not isinstance(url, str):
        raise ValueError("Webhook URL must be a string")
    if any(ch.isspace() for ch in url):
        raise ValueError("Webhook URL must not contain whitespace")
    cleaned = url
    if not cleaned:
        raise ValueError("Webhook URL must not be empty")
    if any(ord(ch) <= 0x1F or ord(ch) == 0x7F for ch in cleaned):
        raise ValueError("Webhook URL contains control characters")
    parts = urllib.parse.urlsplit(cleaned)
    scheme = parts.scheme.lower()
    if scheme not in ("https", "http"):
        raise ValueError("Webhook URL must use https:// (or http:// on loopback)")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError("Webhook URL must not include userinfo")
    if parts.fragment:
        raise ValueError("Webhook URL must not include a fragment")
    try:
        port = parts.port
    except ValueError:
        raise ValueError("Webhook URL has an invalid port") from None
    host = (parts.hostname or "").lower()
    if not host:
        raise ValueError("Webhook URL must include a host")
    allow_priv = _allow_private_webhooks() if allow_private is None else allow_private
    if scheme == "http":
        if host not in _LOOPBACK_HOSTS:
            raise ValueError("Webhook URL must use https:// for non-loopback hosts")
        if not allow_priv:
            raise ValueError(
                "Webhook URL must use https:// unless RECALLKEEPER_WEBHOOK_ALLOW_PRIVATE=1"
            )
    if "%" in host and not allow_priv:
        raise ValueError("Webhook URL must not include an IPv6 zone identifier")
    host_for_ip = host.split("%", 1)[0]
    canonical_ip: str | None = None
    try:
        ipaddress.ip_address(host_for_ip)
        canonical_ip = host_for_ip
    except ValueError:
        canonical_ip = _parse_noncanonical_ipv4(host_for_ip)
    if canonical_ip is not None:
        if not allow_priv and _is_blocked_ip(canonical_ip):
            raise ValueError("Webhook URL targets a blocked IP address")
    elif not allow_priv and _is_blocked_hostname(host):
        raise ValueError("Webhook URL targets a blocked host")
    if resolve_dns:
        resolved_port = port if port is not None else (443 if scheme == "https" else 80)
        _resolve_webhook_targets(host, resolved_port, allow_private=allow_priv)
    return cleaned


def detect_webhook_format(url: str, fmt: str = "auto") -> str:
    """Select webhook payload format from explicit `fmt` or target hostname."""
    chosen = (fmt or "auto").strip().lower()
    if chosen not in _VALID_FORMATS:
        raise ValueError(f"Unsupported webhook format {fmt!r}")
    if chosen != "auto":
        return chosen
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host == "hooks.slack.com" or host.endswith(".slack.com"):
        return "slack"
    if (
        host == "webhook.office.com"
        or host.endswith(".webhook.office.com")
        or host.endswith(".logic.azure.com")
    ):
        return "teams"
    return "generic"


def format_webhook_payload(
    pending_count: int,
    *,
    fmt: str = "generic",
    console_url: str | None = None,
    severities: dict[str, int] | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Build a privacy-preserving webhook payload containing counts and links only."""
    count = max(0, int(pending_count))
    stamp = timestamp or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    safe_console: str | None = None
    if console_url and isinstance(console_url, str) and console_url.strip():
        safe_console = validate_webhook_url(console_url)
    clean_sev: dict[str, int] = {}
    if severities:
        for key in _KNOWN_SEVERITIES:
            val = severities.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                clean_sev[key] = val
    noun = "question" if count == 1 else "questions"
    summary = f"Recallkeeper has {count} pending review {noun}."
    if clean_sev:
        parts = ", ".join(f"{k}: {v}" for k, v in clean_sev.items())
        summary += f" Severity: {parts}."
    if safe_console:
        summary += f" Review: {safe_console}"
    if fmt == "slack":
        return {"text": summary}
    if fmt == "teams":
        return {
            "@type": "MessageCard",
            "@context": "https://schema.org/extensions",
            "summary": f"Recallkeeper pending review ({count})",
            "title": "Recallkeeper review queue",
            "text": summary,
        }
    body: dict[str, Any] = {
        "event": "pending_review_cards",
        "pending_cards": count,
        "timestamp": stamp,
    }
    if clean_sev:
        body["severities"] = clean_sev
    if safe_console:
        body["console_url"] = safe_console
    return body


def _send_pinned_post(
    validated_url: str,
    data: bytes,
    *,
    allow_private: bool,
    timeout_s: float,
) -> int:
    """POST `data` to `validated_url` using a DNS-resolved, pinned IP (no redirects)."""
    parts = urllib.parse.urlsplit(validated_url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port if parts.port is not None else (443 if scheme == "https" else 80)
    targets = _resolve_webhook_targets(host, port, allow_private=allow_private)
    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    host_header = parts.netloc
    headers = {
        "Host": host_header,
        "Content-Type": "application/json",
        "User-Agent": "recallkeeper-webhook",
        "Content-Length": str(len(data)),
        "Connection": "close",
    }
    last_err: OSError | None = None
    for family, ip_str in targets:
        raw_sock: socket.socket | None = None
        conn: http.client.HTTPConnection | None = None
        try:
            raw_sock = socket.socket(family, socket.SOCK_STREAM)
            raw_sock.settimeout(float(timeout_s))
            raw_sock.connect((ip_str, port))
            if scheme == "https":
                ctx = ssl.create_default_context()
                sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
            else:
                sock = raw_sock
            raw_sock = None
            conn = http.client.HTTPConnection(host, port, timeout=float(timeout_s))
            conn.sock = sock
            conn.putrequest("POST", path, skip_host=True, skip_accept_encoding=False)
            for k, v in headers.items():
                conn.putheader(k, v)
            conn.endheaders(data)
            resp = conn.getresponse()
            resp.read(1024)
            return int(resp.status)
        except OSError as exc:
            last_err = exc
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            if raw_sock is not None:
                try:
                    raw_sock.close()
                except OSError:
                    pass
    assert last_err is not None
    raise last_err


def send_review_card_webhook(
    url: str,
    pending_count: int,
    *,
    console_url: str | None = None,
    fmt: str = "auto",
    severities: dict[str, int] | None = None,
    timeout_s: float = 10.0,
) -> bool:
    """POST a counts-only review-card notification to a validated webhook URL.

    Raises `ValueError` on invalid URL, blocked SSRF target, or unsupported format. Returns
    `False` (without logging the URL or secret path/query) on HTTP/redirect/network failures.
    """
    allow_priv = _allow_private_webhooks()
    validated = validate_webhook_url(url, allow_private=allow_priv)
    resolved_fmt = detect_webhook_format(validated, fmt)
    payload = format_webhook_payload(
        pending_count,
        fmt=resolved_fmt,
        console_url=console_url,
        severities=severities,
    )
    data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    try:
        status = _send_pinned_post(
            validated, data, allow_private=allow_priv, timeout_s=float(timeout_s)
        )
    except ValueError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        log.warning("Review webhook delivery failed (%s)", type(exc).__name__)
        return False
    if 200 <= status < 300:
        return True
    log.warning("Review webhook returned HTTP %s", status)
    return False
