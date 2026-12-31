"""Provenance: whose words a memory is, and how it came in.

owner_words   The owner said it in their own words (chat, message, a file they wrote).
bot_inferred  A bot worked it out or summarized it. The default for every bot write.
imported      Bulk load (seed file, JSONL import). Nobody vouches for it here.

Only owner_words can be a `rule` or a `decision`. Any other provenance on a rule or
decision write is DOWNGRADED to a note (never rejected, so no information is lost).
A note is stored as kind='fact' with note=1 and the requested kind kept in
requested_kind, which keeps the migration additive.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field

from recallkeeper_mcp.config import owner_name
from recallkeeper_mcp.site_profile import current_profile

PROVENANCES = ("owner_words", "bot_inferred", "imported")
GOVERNED_KINDS = ("rule", "decision")
SEED_TAG = "seed-2026-11-03"

_I = re.IGNORECASE


@functools.lru_cache(maxsize=8)
def _owner_quote_patterns(names: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    """Patterns that read as "the owner said this", for the owner's configured name ("Sam").

    The first, second and fourth forms need the name as written; the other two ignore case,
    as a bot's note may say "sam said".
    """
    if not names:
        return ()
    who = "(?:" + "|".join(re.escape(n) for n in names) + ")"
    return (
        re.compile(rf"\(\s*{who}\b[^)]*\)"),  # (Sam confirmed ...), (Sam, 2026-11-06), (Sam)
        re.compile(rf"\b{who}\s*\([^)]*\)\s*:"),  # Sam (2026-11-05 t526u): "..."
        re.compile(rf"\b{who}\s+rules?\b", _I),  # Sam rule (2026-09-14): ...
        re.compile(rf"\b{who}\s+\d{{1,2}}/\d{{1,2}}\b"),  # Sam 11/5 morning brief: approved ...
        re.compile(
            rf"\b{who}\s+(?:explicitly\s+)?(?:said|answered|chose|choose|confirmed|approved|requested|"
            r"specified|rejected|made|wants?|wanted|asked|decided|prefers?|signs|declined|told)\b",
            _I,
        ),
    )


def quotes_owner(text: str) -> bool:
    """True when the text clearly attributes the statement to the owner."""
    patterns = _owner_quote_patterns(current_profile().owner_attribution_names())
    return any(p.search(text) for p in patterns)


quotes_owner = quotes_owner  # the name this had before the owner became configurable


def backfill_provenance(content: str, tags: list[str]) -> tuple[str, str | None]:
    """Conservative guess for a row written before provenance existed."""
    seed_ref = f"seed:{SEED_TAG}" if SEED_TAG in tags else None
    if quotes_owner(content):
        return "owner_words", seed_ref
    if seed_ref:
        return "imported", seed_ref
    return "bot_inferred", None


@dataclass
class KindDecision:
    stored_kind: str
    note: int
    provenance: str
    requested_kind: str | None
    effective_kind: str
    downgraded: bool = False
    warnings: list[str] = field(default_factory=list)


def normalize_provenance(value: str | None) -> str | None:
    """Read an old spelling of owner_words as owner_words.

    The old spellings are whatever this install's profile lists under [compat]; none is
    built in. Anything else is returned unchanged, so an unknown value still fails where
    provenance is validated.
    """
    if value is not None and value in current_profile().owner_words_aliases:
        return "owner_words"
    return value


def default_provenance(source_bot: str) -> str:
    if source_bot == current_profile().owner_id:
        return "owner_words"
    if source_bot == "system":
        return "imported"
    return "bot_inferred"


def decide_kind(
    kind: str,
    provenance: str | None,
    source_ref: str | None,
    source_bot: str,
    enforce: bool = True,
) -> KindDecision:
    """Apply the rule that only the owner's own words can be a rule or decision."""
    prov = normalize_provenance(provenance) or default_provenance(source_bot)
    if prov not in PROVENANCES:
        raise ValueError(f"Invalid provenance {prov!r}; expected one of {', '.join(PROVENANCES)}")
    warnings: list[str] = []
    if prov == "owner_words" and not (source_ref and source_ref.strip()):
        warnings.append(
            "provenance=owner_words without source_ref; add the chat id, message id, file path or URL"
        )
    if kind == "note":
        return KindDecision("fact", 1, prov, None, "note", False, warnings)
    if kind in GOVERNED_KINDS and prov != "owner_words" and enforce:
        owner = owner_name()
        warnings.append(
            f"kind {kind!r} needs provenance=owner_words ({owner}'s own words); stored as a note with "
            f"provenance={prov}. If {owner} said it, send provenance=owner_words and a source_ref."
        )
        return KindDecision("fact", 1, prov, kind, "note", True, warnings)
    return KindDecision(kind, 0, prov, None, kind, False, warnings)
