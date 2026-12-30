"""Outbound review-card webhooks for Slack, Microsoft Teams, and generic JSON endpoints."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

log = logging.getLogger(__name__)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_KNOWN_SEVERITIES = ("high", "medium", "low", "info")
_VALID_FORMATS = frozenset({"auto", "slack", "teams", "generic"})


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


def validate_webhook_url(url: str) -> str:
    """Validate an outbound webhook URL (HTTPS required except loopback HTTP, no userinfo)."""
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
        _ = parts.port
    except ValueError:
        raise ValueError("Webhook URL has an invalid port") from None
    host = (parts.hostname or "").lower()
    if not host:
        raise ValueError("Webhook URL must include a host")
    if scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise ValueError("Webhook URL must use https:// for non-loopback hosts")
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

    Raises `ValueError` on invalid URL/format configuration. Returns `False` (without
    logging the URL or secret path/query) on HTTP/redirect/network failures.
    """
    validated = validate_webhook_url(url)
    resolved_fmt = detect_webhook_format(validated, fmt)
    payload = format_webhook_payload(
        pending_count,
        fmt=resolved_fmt,
        console_url=console_url,
        severities=severities,
    )
    data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    req = urllib.request.Request(
        validated,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "recallkeeper-webhook"},
        method="POST",
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=float(timeout_s)) as resp:
            status = int(getattr(resp, "status", resp.getcode()))
            return 200 <= status < 300
    except urllib.error.HTTPError as exc:
        log.warning("Review webhook returned HTTP %s", exc.code)
        return False
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        log.warning("Review webhook delivery failed (%s)", type(exc).__name__)
        return False
