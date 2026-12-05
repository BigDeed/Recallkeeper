"""Date and entity cues in a question (cues.py). `today` is always passed in."""

from __future__ import annotations

from datetime import date

import pytest

from recallkeeper_mcp.cues import date_range, entity_cues
from recallkeeper_mcp.entities import EntityMatcher

WED = date(2026, 11, 18)  # a Wednesday


def span(question: str, today: date = WED) -> tuple[str, str] | None:
    found = date_range(question, today)
    return None if found is None else (found.start.isoformat(), found.end.isoformat())


@pytest.mark.parametrize(
    "question, expected",
    [
        ("what happened today", ("2026-11-18", "2026-11-18")),
        ("What did Juno say YESTERDAY?", ("2026-11-17", "2026-11-17")),
        ("plans this week", ("2026-11-16", "2026-11-22")),
        ("what did we buy last week", ("2026-11-09", "2026-11-15")),
        ("bills this month", ("2026-11-01", "2026-11-30")),
        ("bills last month", ("2026-10-01", "2026-10-31")),
        ("trips this year", ("2026-01-01", "2026-12-31")),
        ("trips last year", ("2025-01-01", "2025-12-31")),
        ("what did I say 3 days ago", ("2026-11-15", "2026-11-15")),
        ("what did I say three days ago", ("2026-11-15", "2026-11-15")),
        ("a day ago", ("2026-11-17", "2026-11-17")),
        ("2 weeks ago", ("2026-11-02", "2026-11-08")),
        ("a week ago", ("2026-11-09", "2026-11-15")),
        ("one month ago", ("2026-10-01", "2026-10-31")),
        ("what was the bill in March 2025", ("2025-03-01", "2025-03-31")),
        ("what was the bill in March of 2025", ("2025-03-01", "2025-03-31")),
        ("what was the bill in mar 2025", ("2025-03-01", "2025-03-31")),
        ("the trip in Sept. 2024", ("2024-09-01", "2024-09-30")),
        ("what happened in May", ("2026-05-01", "2026-05-31")),
        ("what happened in November", ("2026-11-01", "2026-11-30")),
        ("what happened in December", ("2025-12-01", "2025-12-31")),
        ("water bill in February 2024", ("2024-02-01", "2024-02-29")),
    ],
)
def test_phrases(question: str, expected: tuple[str, str]) -> None:
    assert span(question) == expected


def test_no_date_phrase() -> None:
    for question in (
        "what is Tessa's email",
        "you may pay in cash",  # "may" is not a month unless capitalised
        "the march in town",  # a month name without "in" before it
        "in Marchington",
        "the weekly plan",
        "lastweek",
    ):
        assert date_range(question, WED) is None, question


def test_month_rollover_on_january_first() -> None:
    jan1 = date(2026, 1, 1)  # a Thursday
    assert span("bills last month", jan1) == ("2025-12-01", "2025-12-31")
    assert span("yesterday", jan1) == ("2025-12-31", "2025-12-31")
    assert span("last week", jan1) == ("2025-12-22", "2025-12-28")
    assert span("this week", jan1) == ("2025-12-29", "2026-01-04")
    assert span("2 months ago", jan1) == ("2025-11-01", "2025-11-30")
    assert span("13 months ago", jan1) == ("2024-12-01", "2024-12-31")
    assert span("last year", jan1) == ("2025-01-01", "2025-12-31")
    assert span("in January", jan1) == ("2026-01-01", "2026-01-31")
    assert span("in February", jan1) == ("2025-02-01", "2025-02-28")


def test_month_ends_and_leap_years() -> None:
    assert span("last month", date(2024, 3, 31)) == ("2024-02-01", "2024-02-29")
    assert span("last month", date(2025, 3, 31)) == ("2025-02-01", "2025-02-28")
    assert span("this month", date(2026, 4, 30)) == ("2026-04-01", "2026-04-30")


def test_week_on_a_monday_and_a_sunday() -> None:
    assert span("this week", date(2026, 11, 16)) == ("2026-11-16", "2026-11-22")
    assert span("this week", date(2026, 11, 22)) == ("2026-11-16", "2026-11-22")
    assert span("last week", date(2026, 11, 16)) == ("2026-11-09", "2026-11-15")


def test_first_phrase_wins_and_phrase_is_kept() -> None:
    found = date_range("yesterday or last month?", WED)
    assert found is not None and found.phrase == "yesterday"
    found = date_range("what was paid  last   month", WED)
    assert found is not None and found.phrase == "last month"
    assert found.as_dict() == {"from": "2026-10-01", "to": "2026-10-31", "phrase": "last month"}


def test_describe_in_plain_words() -> None:
    found = date_range("in March 2025", WED)
    assert found is not None and found.describe() == "from Mar 1, 2025 to Mar 31, 2025"
    found = date_range("yesterday", WED)
    assert found is not None and found.describe() == "on Nov 17, 2026"


def test_entity_cues_match_whole_words() -> None:
    matcher = EntityMatcher.from_rows(
        [("tessa", "Tessa Marlow", ["Tessa"]), ("ex7", "Norda EX7", ["EX7", "Norda"])]
    )
    assert entity_cues("What is Tessa's email?", matcher) == ["tessa"]
    assert entity_cues("when is the ex7 due for service", matcher) == ["ex7"]
    assert entity_cues("Tessas and Kiao", matcher) == []
    assert sorted(entity_cues("Tessa drives the Norda", matcher)) == ["ex7", "tessa"]
