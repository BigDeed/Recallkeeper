"""Cues in a question: a date range and the entities it names.

Pure functions. Nothing here reads the database or the clock: `today` is passed in, and the
entity cue takes an `EntityMatcher` built by the caller.

Date phrases (case does not matter, except that "May" must be capitalised, so "you may" is
not a month):

  today, yesterday            that day
  this week, last week,       Monday to Sunday (ISO weeks)
    next week
  this weekend, last weekend, Saturday and Sunday of that ISO week (R3-c)
    next weekend
  this month, last month,     the calendar month
    next month
  this year, last year,       the calendar year
    next year
  N days ago                  that day
  N weeks ago                 the Monday to Sunday week that holds the day N * 7 days back
  N months ago                the calendar month N months back
  N years ago, a year ago     the calendar year N years back
  in <Month> [year]           that month; with no year, the latest such month that is not
                              after the current month

N is a number (1 to 999) or a word: a, an, one to twelve. The first phrase in the question
wins. A phrase inside double quotes ("..." or the curly kind) is quoted text, not a cue.

Known gaps: "in the last month" (read as "last month"), "since Monday", ranges such as
"between March and May", and a second phrase in the same question.

`generic_rest` says whether the words of a question left after its date phrase ask for
nothing in particular ("What's coming up next month?"). Then ask reads the date range
directly (store.rows_in_range) instead of searching, and the answer is "not sure" by design:
such a question asks for a list, and ask quotes one row.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recallkeeper_mcp.entities import EntityMatcher

_MONTH_NUMBERS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9,
    "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}

_B = r"(?<![A-Za-z0-9])"
_E = r"(?![A-Za-z0-9])"
_FIXED = re.compile(
    _B + r"(today|yesterday|(?:this|last|next)\s+(?:weekend|week|month|year))" + _E, re.IGNORECASE
)
_AGO = re.compile(
    _B + r"(\d{1,3}|" + "|".join(_NUMBER_WORDS) + r")\s+(day|week|month|year)s?\s+ago" + _E,
    re.IGNORECASE,
)
# "May" is matched with a capital M only (see the module docstring).
_MONTH_ALT = "|".join(
    sorted((m for m in _MONTH_NUMBERS if m != "may"), key=len, reverse=True)
)
_IN_MONTH = re.compile(
    _B + r"(?i:in)\s+((?i:" + _MONTH_ALT + r")\.?|May)(?:\s+(?i:of\s+)?(\d{4}))?" + _E
)


@dataclass(frozen=True)
class DateRange:
    """An inclusive range of days and the words in the question that gave it."""

    start: date
    end: date
    phrase: str
    # Where the phrase sits in the question (start, end), so a caller can take it out.
    span: tuple[int, int] = field(default=(0, 0), compare=False)

    def without_phrase(self, question: str) -> str:
        """The question with the date phrase taken out."""
        a, b = self.span
        return re.sub(r"\s+", " ", question[:a] + " " + question[b:]).strip()

    def contains(self, day: date) -> bool:
        return self.start <= day <= self.end

    def describe(self) -> str:
        """The range in plain words, for example "from Mar 1, 2025 to Mar 31, 2025"."""
        if self.start == self.end:
            return f"on {day_words(self.start)}"
        return f"from {day_words(self.start)} to {day_words(self.end)}"

    def as_dict(self) -> dict[str, str]:
        return {"from": self.start.isoformat(), "to": self.end.isoformat(), "phrase": self.phrase}


def day_words(day: date) -> str:
    return f"{day:%b} {day.day}, {day.year}"


def _month_range(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def _shift_month(year: int, month: int, back: int) -> tuple[int, int]:
    index = year * 12 + (month - 1) - back
    return index // 12, index % 12 + 1


def _week_of(day: date) -> tuple[date, date]:
    start = day - timedelta(days=day.weekday())
    return start, start + timedelta(days=6)


def _fixed_range(words: str, today: date) -> tuple[date, date]:
    if words == "today":
        return today, today
    if words == "yesterday":
        day = today - timedelta(days=1)
        return day, day
    which, unit = words.split()
    back = {"last": 1, "this": 0, "next": -1}[which]
    if unit == "week":
        return _week_of(today - timedelta(days=7 * back))
    if unit == "weekend":
        monday = _week_of(today - timedelta(days=7 * back))[0]
        return monday + timedelta(days=5), monday + timedelta(days=6)
    if unit == "month":
        return _month_range(*_shift_month(today.year, today.month, back))
    year = today.year - back
    return date(year, 1, 1), date(year, 12, 31)


def _ago_range(count: int, unit: str, today: date) -> tuple[date, date]:
    if unit == "day":
        day = today - timedelta(days=count)
        return day, day
    if unit == "week":
        return _week_of(today - timedelta(days=7 * count))
    if unit == "year":
        year = today.year - count
        return date(year, 1, 1), date(year, 12, 31)
    return _month_range(*_shift_month(today.year, today.month, count))


def _in_month_range(name: str, year_text: str | None, today: date) -> tuple[date, date]:
    month = _MONTH_NUMBERS[name.lower().rstrip(".")]
    if year_text:
        year = int(year_text)
    else:
        year = today.year if month <= today.month else today.year - 1
    return _month_range(year, month)


_QUOTED = re.compile(r'"[^"]*"|\u201c[^\u201d]*\u201d')


def _first_unquoted(rx: re.Pattern[str], question: str, quoted: list[tuple[int, int]]) -> re.Match[str] | None:
    for m in rx.finditer(question):
        if not any(a <= m.start() < b for a, b in quoted):
            return m
    return None


def date_range(question: str, today: date) -> DateRange | None:
    """The date range a question asks about, or None when it names none."""
    quoted = [(m.start(), m.end()) for m in _QUOTED.finditer(question)]
    found: list[tuple[re.Match[str], tuple[date, date]]] = []
    m = _first_unquoted(_FIXED, question, quoted)
    if m:
        words = re.sub(r"\s+", " ", m.group(1).lower())
        try:
            found.append((m, _fixed_range(words, today)))
        except (ValueError, OverflowError):  # "next year" in year 9999
            pass
    m = _first_unquoted(_AGO, question, quoted)
    if m:
        raw = m.group(1).lower()
        count = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
        try:
            found.append((m, _ago_range(count, m.group(2).lower(), today)))
        except (ValueError, OverflowError):  # a date before year 1
            pass
    m = _first_unquoted(_IN_MONTH, question, quoted)
    if m:
        try:
            found.append((m, _in_month_range(m.group(1), m.group(2), today)))
        except ValueError:  # a year outside what date() accepts
            pass
    if not found:
        return None
    m, (start, end) = min(found, key=lambda f: f[0].start())
    return DateRange(start, end, re.sub(r"\s+", " ", m.group(0).strip()), (m.start(), m.end()))


@dataclass(frozen=True)
class AsOfCue:
    """A point-in-time cue in a question ("as of 2026-03-01", "effective on May 1, 2026")."""

    day: date
    phrase: str
    span: tuple[int, int] = field(default=(0, 0), compare=False)

    def without_phrase(self, question: str) -> str:
        """The question with the point-in-time phrase taken out."""
        a, b = self.span
        return re.sub(r"\s+", " ", question[:a] + " " + question[b:]).strip()


_AS_OF_PREFIX = r"(?i:as\s+of|effective\s+on|valid\s+on)"
_AS_OF_MONTH_TOKEN = r"((?i:" + _MONTH_ALT + r")\.?|May)"
_AS_OF_ISO = re.compile(
    _B + _AS_OF_PREFIX + r"\s+(\d{4})-(\d{2})-(\d{2})" + _E
)
_AS_OF_MDY = re.compile(
    _B + _AS_OF_PREFIX + r"\s+" + _AS_OF_MONTH_TOKEN
    + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})" + _E
)
_AS_OF_MY = re.compile(
    _B + _AS_OF_PREFIX + r"\s+" + _AS_OF_MONTH_TOKEN + r"\s+(\d{4})" + _E
)
_AS_OF_REL = re.compile(
    _B + _AS_OF_PREFIX + r"\s+(?i:(yesterday|last\s+month|last\s+year))" + _E
)


def as_of_cue(question: str, today: date) -> AsOfCue | None:
    """Parse an unquoted point-in-time cue (`as of`, `effective on`, `valid on`), or None."""
    quoted = [(m.start(), m.end()) for m in _QUOTED.finditer(question)]
    found: list[tuple[re.Match[str], date]] = []

    m = _first_unquoted(_AS_OF_ISO, question, quoted)
    if m:
        try:
            found.append((m, date(int(m.group(1)), int(m.group(2)), int(m.group(3)))))
        except ValueError:
            pass

    m = _first_unquoted(_AS_OF_MDY, question, quoted)
    if m:
        month = _MONTH_NUMBERS[m.group(1).lower().rstrip(".")]
        try:
            found.append((m, date(int(m.group(3)), month, int(m.group(2)))))
        except ValueError:
            pass

    m = _first_unquoted(_AS_OF_MY, question, quoted)
    if m:
        month = _MONTH_NUMBERS[m.group(1).lower().rstrip(".")]
        try:
            year = int(m.group(2))
            found.append((m, _month_range(year, month)[1]))
        except ValueError:
            pass

    m = _first_unquoted(_AS_OF_REL, question, quoted)
    if m:
        rel = re.sub(r"\s+", " ", m.group(1).lower())
        try:
            if rel == "yesterday":
                found.append((m, today - timedelta(days=1)))
            elif rel == "last month":
                found.append((m, _month_range(*_shift_month(today.year, today.month, 1))[1]))
            else:
                found.append((m, date(today.year - 1, 12, 31)))
        except (ValueError, OverflowError):
            pass

    if not found:
        return None
    m, day = min(found, key=lambda f: f[0].start())
    return AsOfCue(day, re.sub(r"\s+", " ", m.group(0).strip()), (m.start(), m.end()))


# R3-c H: words that ask for nothing in particular once the date phrase is taken out
# ("What's coming up", "What are we doing", "Anything planned"). A first estimate. A question
# whose other words are all in this list (or are recall's common words) is generic.
GENERIC_REST_WORDS = frozenset(
    """
    what whats which is are was were be will going coming come comes up on happening happen
    happens planned plan plans scheduled schedule doing do does did we us our i me my you the
    a an any anything everything something there have has got for to else about tell know
    s
    """.split()
)


def generic_rest(text: str) -> bool:
    """Whether every word of `text` (the question without its date phrase) is in
    GENERIC_REST_WORDS. An empty text is generic too."""
    words = re.findall(r"[a-z]+", text.lower().replace("\u2019", "'"))
    return all(w in GENERIC_REST_WORDS for w in words)


def entity_cues(question: str, matcher: EntityMatcher) -> list[str]:
    """Ids of the entities whose name or alias appears in the question as whole words."""
    return matcher.match(question)
