"""Find calendar dates inside memory text.

Used by the stale check (dates that have passed) and the timeline (event dates).

``find_dates`` recognises four forms, all with a four-digit year in the 2000s:
ISO ``2026-11-04``, US ``11/4/2026``, month name then day then year
(``Nov 4, 2026``, ``November 4th 2026``) and day then month name then year
(``4 Nov 2026``). It never guesses a year, so ``Nov 4`` or ``11/4`` alone is
ignored there; that keeps the stale check and every other ``find_dates`` caller
free of invented dates.

Event dates are the one place a missing year is used: ``extract_event_date_detail``
tries the dated forms above first (source ``text``) and only then looks for a
capitalised month name plus a day with no year (``Nov 4``), taking the year from
``created_at``, the write time (source ``text_inferred_year``). The capitalised
month name is what keeps ``may 5 items`` from reading as a date.

Both paths skip a date that a cue phrase just before it marks as not the day the
memory is about (``due``, ``date of birth``, ``expires`` and the like, see
``NOT_EVENT_CUES``). ``parse_created_at`` and ``normalize_created_at`` handle the
ISO date-time of a write time rather than text dates: the first keeps the
caller's own offset, the second returns the store's UTC whole-second format.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timezone, tzinfo

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MON = r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"

_ISO = re.compile(r"(?<!\d)(20\d{2})-(\d{2})-(\d{2})(?!\d)")
_US = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(20\d{2})(?!\d)")
_MDY = re.compile(_MON + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2})(?!\d)", re.IGNORECASE)
_DMY = re.compile(r"(?<!\d)(\d{1,2})\s+" + _MON + r",?\s+(20\d{2})(?!\d)", re.IGNORECASE)

# Words just before a date that mean the date is not when the memory happened.
NOT_EVENT_CUES = (
    "date of birth", "dob", "due", "deadline", "until", "expires", "expire",
    "coverage start", "first payment", "effective", "scheduled", "valid through",
)
# Words just before a date that mean something is expected on or before that date.
FORWARD_CUES = (
    "due", "deadline", "until", "expires", "on or before", "no later than", "first payment",
    "scheduled", "coverage can end", "renews", "renewal",
)


@dataclass(frozen=True)
class FoundDate:
    value: date
    start: int
    end: int

    @property
    def iso(self) -> str:
        return self.value.isoformat()


def _safe(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def find_dates(text: str) -> list[FoundDate]:
    found: list[FoundDate] = []
    for m in _ISO.finditer(text):
        d = _safe(int(m[1]), int(m[2]), int(m[3]))
        if d:
            found.append(FoundDate(d, m.start(), m.end()))
    for m in _US.finditer(text):
        d = _safe(int(m[3]), int(m[1]), int(m[2]))
        if d:
            found.append(FoundDate(d, m.start(), m.end()))
    for m in _MDY.finditer(text):
        d = _safe(int(m[3]), _MONTHS[m[1][:3].lower()], int(m[2]))
        if d:
            found.append(FoundDate(d, m.start(), m.end()))
    for m in _DMY.finditer(text):
        d = _safe(int(m[3]), _MONTHS[m[2][:3].lower()], int(m[1]))
        if d:
            found.append(FoundDate(d, m.start(), m.end()))
    found.sort(key=lambda f: f.start)
    return found


def cue_before(text: str, found: FoundDate, cues: tuple[str, ...], window: int = 28) -> str | None:
    """The cue phrase sitting just before the date, if any."""
    before = text[max(0, found.start - window): found.start].lower()
    for cue in sorted(cues, key=len, reverse=True):
        if re.search(r"(?<![a-z])" + re.escape(cue) + r"(?![a-z])", before):
            return cue
    return None


def extract_event_date(text: str) -> str | None:
    """The first date in the text that reads as when something happened, as YYYY-MM-DD."""
    for found in find_dates(text):
        if cue_before(text, found, NOT_EVENT_CUES) is None:
            return found.iso
    return None


_MONTH_NAMES = (
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
# "Nov 4" with no year. Capitalised month names only, so "may 5 items" is not a date.
_MD = re.compile(
    r"\b" + _MONTH_NAMES + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?!\s*,?\s*\d{4})(?![:/])"
)

EVENT_SOURCES = ("explicit", "text", "text_inferred_year", "created_at")


def _created_year(created_at: str | None) -> int | None:
    if not created_at:
        return None
    try:
        return datetime.fromisoformat(created_at.replace("Z", "+00:00")).year
    except ValueError:
        return None


def extract_event_date_detail(text: str, created_at: str | None = None) -> tuple[str, str] | None:
    """(date, source) for the first date that reads as when something happened.

    A date with a year is source "text". A month and day with no year takes the year the
    memory was written and is source "text_inferred_year".
    """
    for found in find_dates(text):
        if cue_before(text, found, NOT_EVENT_CUES) is None:
            return found.iso, "text"
    year = _created_year(created_at)
    if year is None:
        return None
    for m in _MD.finditer(text):
        d = _safe(year, _MONTHS[m[1][:3].lower()], int(m[2]))
        if d is None:
            continue
        found = FoundDate(d, m.start(), m.end())
        if cue_before(text, found, NOT_EVENT_CUES) is None:
            return d.isoformat(), "text_inferred_year"
    return None


def parse_iso_date(value: str) -> str:
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError as exc:
        raise ValueError(f"Invalid date {value!r}. Use YYYY-MM-DD.") from exc


def parse_created_at(value: object) -> datetime:
    """A write time as the caller sent it: an ISO 8601 date-time or date-only string.

    The result keeps the caller's own offset (naive when the caller sent none), so the
    caller's local day can still be read from it. Anything else raises ValueError.
    """
    if not isinstance(value, str):
        raise ValueError(
            f"created_at must be an ISO 8601 date or date-time string, got {type(value).__name__}"
        )
    text = value.strip()
    try:
        if not text:
            raise ValueError
        return datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(
            f"created_at is not an ISO 8601 date or date-time: {value!r}. "
            "Use for example 2026-11-17 or 2026-11-17T09:30:00-05:00."
        ) from None


def normalize_created_at(value: object) -> str:
    """created_at in the store's format: UTC, whole seconds, for example 2026-11-17T14:30:00+00:00.

    Accepts an ISO 8601 date-time or date-only string. A value without an offset (and a
    date-only value) is read as UTC. Anything else raises ValueError.
    """
    parsed = parse_created_at(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    try:
        utc = parsed.astimezone(timezone.utc)
    except OverflowError:
        raise ValueError(f"created_at is out of range: {value!r}") from None
    return utc.replace(microsecond=0).isoformat()


def resolve_event_date(
    text: str, created_at: str | None, explicit: str | None = None
) -> tuple[str, str]:
    """The event date and where it came from: explicit, text, text_inferred_year or created_at."""
    if explicit:
        return parse_iso_date(explicit), "explicit"
    hit = extract_event_date_detail(text, created_at)
    if hit:
        return hit
    return (created_at or "")[:10], "created_at"


# One clock for what people read: a stored write time (UTC) is shown as the day in the server's
# local time zone. ask, brief and the review cards all use these two functions.


def local_time(created_at: object, tz: tzinfo | None = None) -> datetime | None:
    """A stored write time (UTC when it has no offset) in the server's local time zone, or in
    `tz` when one is given. None when the value is not an ISO date-time."""
    try:
        dt = datetime.fromisoformat(str(created_at))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    try:
        return dt.astimezone(tz)
    except OverflowError:
        return None


def when_words(value: object, tz: tzinfo | None = None) -> str:
    """A day in plain words, for example "Nov 17, 2026". A write time is shown as its local
    day. A plain date (YYYY-MM-DD, for example a due date read from a note) is shown as
    written, because it has no time of day to move."""
    text = str(value or "")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        try:
            d = date.fromisoformat(text)
        except ValueError:
            return text
        return f"{d:%b} {d.day}, {d.year}"
    dt = local_time(text, tz)
    if dt is None:
        return text[:10]
    return f"{dt:%b} {dt.day}, {dt.year}"


def local_day(value: object, tz: tzinfo | None = None) -> str:
    """The same day as when_words, as YYYY-MM-DD (for example "2026-11-17"). A plain date is
    kept as written. A value that is not a date gives its first 10 characters."""
    text = str(value or "")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text
    dt = local_time(text, tz)
    if dt is None:
        return text[:10]
    return dt.date().isoformat()


def short_day(value: object, tz: tzinfo | None = None) -> str:
    """The same day as when_words without the year, for example "Nov 17"."""
    return when_words(value, tz).split(",")[0]
