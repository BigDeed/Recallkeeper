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
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("API key", re.compile(r"\b(?:sk|pk|rk|xai)-[A-Za-z0-9_\-]{20,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("bearer token", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}")),
    ("URL with embedded credentials", re.compile(r"://[^\s/:@]+:[^\s/@]+@")),
    ("SSN", re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")),
    ("SSN", re.compile(r"\bssn\b[^\d\n]{0,16}\d{9}\b", re.IGNORECASE)),
]

_KEYWORD = re.compile(
    r"\b(?P<key>passwords?|passwd|pwd|passcode|pin|secret|api[ _-]?key|access[ _-]?token|"
    r"auth[ _-]?token|client[ _-]?secret|token)\b[ \t]*(?:is|=|:)[ \t]*['\"`]?(?P<val>[^\s'\"`,;]+)",
    re.IGNORECASE,
)
_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){13,19}(?![\d-])")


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
    return bool(re.search(r"[\d\W_]", val))


def find_secret(text: str, *, cards: bool = True) -> str | None:
    """The kind of secret the text appears to hold, or None.

    cards=False skips the card number check. Use it for source_ref: chat and message ids
    are often 13 to 19 digits long, and about one in ten of them passes the Luhn check.
    """
    for label, pattern in _TOKEN_PATTERNS:
        if pattern.search(text):
            return label
    for m in _KEYWORD.finditer(text):
        if _keyword_value_is_secret(m["key"], m["val"]):
            return "password, PIN or token"
    if cards:
        for m in _CARD.finditer(text):
            digits = re.sub(r"\D", "", m[0])
            if 13 <= len(digits) <= 19 and _luhn(digits):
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
