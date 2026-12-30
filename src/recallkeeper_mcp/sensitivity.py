"""Sensitivity classes and who may read them.

normal   everyone
medical  health information
id       identity documents and identifiers

medical and id rows are visible only to the privileged viewers: the owner, the server's own
bot and each bot the site profile marks `privileged`. The caller
says who it is with an `as_bot` argument. That is an honor system: the server cannot prove
who is calling, it only keeps well-behaved bots from pulling data they do not need.
When as_bot is missing, only normal rows are returned.

Classification is deliberately broad. A false positive hides a row from most bots, which is
the safe direction, and the owner can correct it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from recallkeeper_mcp.site_profile import PROFILE, SERVER_BOT, current_profile

SENSITIVITIES = ("normal", "internal", "confidential", "restricted", "medical", "id")
RESTRICTED = ("internal", "confidential", "restricted", "medical", "id")
PRIVILEGED_VIEWERS = PROFILE.privileged_viewers()


def privileged_listing(conjunction: str | None = "and", *, include_server: bool = True) -> str:
    """The privileged viewers as words for a message: profile bots, the server, the owner.
    With conjunction None the ids are joined by commas only."""
    profile = current_profile()
    names = [b.slug for b in profile.bots if b.privileged]
    if include_server:
        names.append(SERVER_BOT)
    names.append(profile.owner_id)
    if len(names) == 1 or conjunction is None:
        return ", ".join(names)
    return f"{', '.join(names[:-1])} {conjunction} {names[-1]}"
_RANK = {name: i for i, name in enumerate(SENSITIVITIES)}

_MEDICAL_WORDS = [
    r"medicaid", r"medicare", r"medical", r"medications?", r"medicines?", r"prescri\w+",
    r"diagnos\w+", r"doctors?", r"pediatric\w*", r"physicians?", r"clinics?", r"hospital\w*",
    r"urgent care", r"dentists?", r"dental", r"orthodont\w+", r"therap(?:y|ies|ist|ists)",
    r"vaccin\w+", r"immuniz\w+", r"allerg\w+", r"pregnan\w+", r"prenatal", r"postpartum",
    r"ob-?gyn", r"midwi\w+", r"surger\w+", r"symptoms?", r"illness\w*", r"blood pressure",
    r"glucose", r"diabet\w+", r"asthma", r"autis\w+", r"adhd", r"depress\w+", r"anxiety",
    r"mental health", r"health insurance", r"health plan", r"chip coverage",
    r"cancer", r"chemo\w*", r"lab results?", r"epipen", r"nicu", r"c-section",
    r"labor and delivery", r"well-child", r"well child", r"check-?ups?", r"newborn screening",
    r"birth weight", r"pediatrician", r"lactation", r"breastfe\w+", r"infection", r"fever",
]
_ID_WORDS = [
    r"ssn", r"social security", r"passports?", r"driver'?s? licen[cs]es?", r"drivers? lic\.?",
    r"state id", r"member id", r"subscriber id", r"group number", r"policy number",
    r"birth certificates?", r"green card", r"naturalization", r"tax id", r"itin",
    r"medicaid id", r"id number", r"id #", r"identification number", r"case number",
    r"account number", r"routing number", r"date of birth", r"dob",
]
_MEDICAL = re.compile(r"(?<![a-z])(?:" + "|".join(_MEDICAL_WORDS) + r")(?![a-z])", re.IGNORECASE)
_ID = re.compile(r"(?<![a-z])(?:" + "|".join(_ID_WORDS) + r")(?![a-z])", re.IGNORECASE)

_CLASS_CACHE_MAP: dict[str, tuple[tuple[str, ...], re.Pattern[str] | None]] = {}


def _word_regex(tier: str, words: tuple[str, ...]) -> re.Pattern[str] | None:
    if not words:
        return None
    cached = _CLASS_CACHE_MAP.get(tier)
    if cached is not None and cached[0] == words:
        return cached[1]
    pat = re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(re.escape(w) for w in words) + r")(?![a-z0-9])",
        re.IGNORECASE,
    )
    _CLASS_CACHE_MAP[tier] = (words, pat)
    return pat


def parse_sensitivity(value: str) -> str:
    v = (value or "").strip().lower()
    if v not in SENSITIVITIES:
        raise ValueError(f"Invalid sensitivity {value!r}. Valid: {', '.join(SENSITIVITIES)}.")
    return v


def classify(content: str, subject: str | None = None, tags: list[str] | None = None) -> str:
    """Classify into normal, internal, confidential, restricted, medical, or id."""
    hay = " ".join([content, subject or "", *(tags or [])])
    if _ID.search(hay):
        return "id"
    if _MEDICAL.search(hay):
        return "medical"
    profile = current_profile()
    for tier, words in (
        ("restricted", profile.restricted_words),
        ("confidential", profile.confidential_words),
        ("internal", profile.internal_words),
    ):
        pat = _word_regex(tier, words)
        if pat is not None and pat.search(hay):
            return tier
    return "normal"


def more_restrictive(a: str, b: str) -> str:
    return a if _RANK[a] >= _RANK[b] else b


@dataclass(frozen=True)
class Viewer:
    bot: str | None

    @property
    def privileged(self) -> bool:
        return self.bot in PRIVILEGED_VIEWERS


def resolve_viewer(as_bot: str | None) -> Viewer:
    """as_bot to a Viewer. None means anonymous (normal rows only). Unknown ids are rejected."""
    if as_bot is None or not str(as_bot).strip():
        return Viewer(None)
    from recallkeeper_mcp.bots import require_bot

    return Viewer(require_bot(as_bot, "as_bot"))


def rank(sensitivity: str) -> int:
    return _RANK[sensitivity]
