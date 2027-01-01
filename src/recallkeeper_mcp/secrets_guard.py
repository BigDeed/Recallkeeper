"""Reject writes that contain secrets.

Memories never store passwords, PINs, API keys, tokens, private keys, card numbers or
full SSNs. The error names the kind of secret and never repeats it. This is a pattern
check, so it can miss unusual secrets and can flag a harmless lookalike; the writer should
then describe where the secret is kept instead of the secret itself.
"""

from __future__ import annotations

import re


class SecretFound(ValueError):
    """Content looks like it holds a secret."""


_TOKEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})")),
    ("Slack token", re.compile(r"\b(?:xox[abepors]-[A-Za-z0-9-]{10,}|xapp-[A-Za-z0-9-]{10,})")),
    (
        "API key",
        re.compile(
            r"\b(?:(?:sk|pk|rk|xai)-[A-Za-z0-9_\-]{20,}"
            r"|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9_\-]{20,}"
            r"|glpat-[A-Za-z0-9_\-]{20,}"
            r"|hf_[A-Za-z0-9]{20,})"
        ),
    ),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("bearer token", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}")),
    ("URL with embedded credentials", re.compile(r"://[^\s/:@]*:[^\s/@]{4,}@")),
    ("SSN", re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")),
    ("SSN", re.compile(r"(?<![\d.\-])\d{3}([ .])\d{2}\1\d{4}(?![\d.\-])")),
    ("SSN", re.compile(r"\bssn\b[^\d\n]{0,16}\d{9}\b", re.IGNORECASE)),
]

_KEYWORD = re.compile(
    r"\b(?=(?P<key>passwords?|passwd|pwd|pw|passphrase|passcode|pin|secret|api[ _-]?key|"
    r"access[ _-]?token|auth[ _-]?token|client[ _-]?secret|token)\b"
    r"(?:['\"`]?[ \t]*[:=][ \t\r\n]*|[ \t]+is[ \t\r\n]+)"
    r"['\"`]?(?P<val>[^\s'\"`,;}]+))",
    re.IGNORECASE,
)
_QUOTED_KEYWORD = re.compile(
    r"\b(?:passwords?|passwd|pwd|pw|passphrase|passcode|secret|api[ _-]?key|"
    r"access[ _-]?token|auth[ _-]?token|client[ _-]?secret|token)\b"
    r"['\"`]?[ \t]*(?:[:=][ \t\r\n]*|[ \t]+is[ \t\r\n]+)"
    r"(?:'(?P<sq>[^'\r\n]{6,})'|\"(?P<dq>[^\"\r\n]{6,})\")",
    re.IGNORECASE,
)
_QUOTED_PROSE_PREFIX = re.compile(
    r"^(?:see|check|ask|stored|kept|saved|in|none|n/a|tbd|redacted|unknown|forgotten|not\s+set|rotated)\b",
    re.IGNORECASE,
)
_HAS_SECRET_CHARS = re.compile(r"[\d_!@#$%^&*+=<>?~`|\\/]")
_QUOTED_PLACEHOLDERS = frozenset(
    {"redacted", "placeholder", "unknown", "forgotten", "unchanged", "disabled"}
)
_DLP_WINDOW_CHARS = 16384
_DLP_OVERLAP_CHARS = 1024
_CARD = re.compile(r"(?<![\d.\-])\d(?:[ \-.]?\d){12,18}(?![\d.\-])")
_CARD_BRAND = re.compile(r"\b(?:visa|mastercard|mc|amex|discover|card)\b[\s:#-]*$", re.IGNORECASE)


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def _keyword_value_is_secret(key: str, val: str) -> bool:
    val = val.rstrip(".!?)")
    k = key.lower()
    if k in ("pin", "passcode"):
        return bool(re.fullmatch(r"\d{3,8}", val))
    if len(val) < 6:
        return False
    if "token" in k or "key" in k or "secret" in k:
        return len(val) >= 16 and bool(re.search(r"\d", val)) and bool(re.search(r"[A-Za-z]", val))
    return bool(re.search(r"[\d\W_]", val)) or len(val) >= 16


def _match_dlp(pattern: re.Pattern[str], text: str) -> bool:
    """Scan text against an operator-supplied DLP pattern in bounded overlapping windows.

    Patterns are validated at profile load time (trusted operator config boundary); windowing
    bounds each single regex search while preserving matches across window edges.
    """
    if len(text) <= _DLP_WINDOW_CHARS:
        return pattern.search(text) is not None
    step = _DLP_WINDOW_CHARS - _DLP_OVERLAP_CHARS
    for start in range(0, len(text), step):
        if pattern.search(text[start : start + _DLP_WINDOW_CHARS]) is not None:
            return True
    return False


def find_secret(text: str, *, cards: bool = True) -> str | None:
    """The kind of secret the text appears to hold, or None.

    cards=False skips bare unseparated 13-to-19-digit sequences (chat and message ids are
    often 13 to 19 digits long, and about one in ten passes Luhn). Separated or brand-labeled
    card numbers are still rejected.
    """
    for label, pattern in _TOKEN_PATTERNS:
        if pattern.search(text):
            return label
    from recallkeeper_mcp.site_profile import current_profile

    for label, pattern in current_profile().dlp_patterns:
        if _match_dlp(pattern, text):
            return label
    for m in _KEYWORD.finditer(text):
        if _keyword_value_is_secret(m["key"], m["val"]):
            return "password, PIN or token"
    for m in _QUOTED_KEYWORD.finditer(text):
        val = (m["sq"] if m["sq"] is not None else m["dq"]).strip()
        if len(val) >= 6 and any(ch.isspace() for ch in val):
            if _QUOTED_PROSE_PREFIX.match(val) and not _HAS_SECRET_CHARS.search(val):
                continue
            return "password, PIN or token"
        if (
            len(val) >= 8
            and val.isalpha()
            and val.lower() not in _QUOTED_PLACEHOLDERS
        ):
            return "password, PIN or token"
    for m in _CARD.finditer(text):
        raw = m[0]
        digits = re.sub(r"\D", "", raw)
        if not (13 <= len(digits) <= 19 and _luhn(digits)):
            continue
        if not cards and raw.isdigit() and not _CARD_BRAND.search(text[: m.start()]):
            continue
        return "card number"
    return None


def check_no_secrets(*texts: str | None, cards: bool = True) -> None:
    for text in texts:
        if not text:
            continue
        kind = find_secret(text, cards=cards)
        if kind:
            raise SecretFound(
                f"Rejected: the text looks like it contains a secret ({kind}). Memories never "
                "store passwords, PINs, keys, tokens, card numbers or full SSNs. Say where it is "
                "kept instead, for example 'the Wi-Fi password is in the password manager'."
            )
