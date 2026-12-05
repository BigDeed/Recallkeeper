"""created_at is validated and stored in UTC in the store's own format.

The event date fallback still uses the caller's own day, so a late evening write in a
timezone behind UTC keeps its local date.
"""

from __future__ import annotations

import re

import pytest

from recallkeeper_mcp.dates import normalize_created_at
from recallkeeper_mcp.store import MemoryStore, utc_now_iso

STORE_FORMAT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00$")


def _row(store: MemoryStore, memory_id: str) -> dict:
    return dict(store._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone())


def _count(store: MemoryStore) -> int:
    return store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-11-01", "2026-11-01T00:00:00+00:00"),
        ("2026-11-01T10:00:00Z", "2026-11-01T10:00:00+00:00"),
        ("2026-11-01T23:30:00-05:00", "2026-11-02T04:30:00+00:00"),
        ("2026-11-01T10:00:00", "2026-11-01T10:00:00+00:00"),
        ("2026-11-01 10:00", "2026-11-01T10:00:00+00:00"),
        ("2026-11-01T10:00:00.987654+00:00", "2026-11-01T10:00:00+00:00"),
        ("  2026-11-01T10:00:00+02:00 ", "2026-11-01T08:00:00+00:00"),
    ],
)
def test_normalize_created_at(value: str, expected: str) -> None:
    got = normalize_created_at(value)
    assert got == expected and STORE_FORMAT.match(got)


def test_store_format_matches_utc_now_iso() -> None:
    now = utc_now_iso()
    assert STORE_FORMAT.match(now) and normalize_created_at(now) == now


@pytest.mark.parametrize(
    "value", ["yesterday", 12345, 1.5, True, None, "", "   ", "2026-13-01", "0001-01-01T00:00:00+05:00"]
)
def test_normalize_created_at_rejects(value: object) -> None:
    with pytest.raises(ValueError, match="created_at"):
        normalize_created_at(value)


@pytest.mark.parametrize("value", ["yesterday", 12345])
def test_remember_rejects_bad_created_at_without_writing(store: MemoryStore, value: object) -> None:
    with pytest.raises(ValueError, match="created_at"):
        store.remember_detailed("Bad created_at probe", "fact", "juno", created_at=value)
    assert _count(store) == 0
    with pytest.raises(ValueError, match="created_at"):
        store.import_jsonl_line({"content": "Bad import probe", "created_at": value})
    assert _count(store) == 0
    # The connection is clean afterwards.
    store.remember("Good probe", "fact", "juno")
    assert _count(store) == 1


@pytest.mark.parametrize(
    ("value", "stored"),
    [
        ("2026-10-01", "2026-10-01T00:00:00+00:00"),
        ("2026-10-01T09:15:00Z", "2026-10-01T09:15:00+00:00"),
        ("2026-10-01T09:15:00", "2026-10-01T09:15:00+00:00"),
        ("2026-10-01T09:15:00-05:00", "2026-10-01T14:15:00+00:00"),
    ],
)
def test_remember_stores_normalized_created_at(store: MemoryStore, value: str, stored: str) -> None:
    out = store.remember_detailed("Normalized time probe", "fact", "juno", created_at=value)
    assert _row(store, out["id"])["created_at"] == stored


def test_event_date_fallback_keeps_the_callers_local_day(store: MemoryStore) -> None:
    out = store.remember_detailed(
        "Late evening note with no date", "fact", "juno", created_at="2026-11-01T23:30:00-05:00"
    )
    row = _row(store, out["id"])
    assert row["created_at"] == "2026-11-02T04:30:00+00:00"
    assert (row["event_date"], row["event_date_source"]) == ("2026-11-01", "created_at")
    assert (out["event_date"], out["event_date_source"]) == ("2026-11-01", "created_at")


def test_inferred_year_uses_the_callers_local_year(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The write is "now" on New Year's Day, so the created_at is not in the future.
    monkeypatch.setattr("recallkeeper_mcp.store.utc_now_iso", lambda: "2027-01-01T03:05:00+00:00")
    out = store.remember_detailed(
        "Checkup on Nov 4 went fine", "event", "juno", created_at="2026-12-31T22:00:00-05:00"
    )
    row = _row(store, out["id"])
    assert row["created_at"] == "2027-01-01T03:00:00+00:00"
    assert (row["event_date"], row["event_date_source"]) == ("2026-11-04", "text_inferred_year")


def test_missing_created_at_is_now_in_store_format(store: MemoryStore) -> None:
    for value in (None, ""):
        out = store.remember_detailed(f"No time probe {value!r}", "fact", "juno", created_at=value)
        assert STORE_FORMAT.match(_row(store, out["id"])["created_at"])


def test_import_and_ingest_store_normalized_created_at(store: MemoryStore) -> None:
    mid = store.import_jsonl_line(
        {"content": "Imported with Z", "kind": "fact", "created_at": "2026-09-01T08:00:00Z"}
    )
    assert _row(store, mid)["created_at"] == "2026-09-01T08:00:00+00:00"
    res = store.ingest(
        [
            {"content": "Ingested at local time", "source_ref": "j:1", "source_bot": "juno",
             "created_at": "2026-09-01T20:00:00-05:00"},
            {"content": "Ingested with a word", "source_ref": "j:2", "source_bot": "juno",
             "created_at": "yesterday"},
        ]
    )
    first, second = res["results"]
    assert first["outcome"] == "imported" and second["outcome"] == "error"
    assert "created_at" in second["error"]
    row = _row(store, first["id"])
    assert row["created_at"] == "2026-09-02T01:00:00+00:00"
    assert row["event_date"] == "2026-09-01"


# ------------------------------------------------------------------ file import validation (L3)


@pytest.mark.parametrize("bad", ["yesterday", "   ", "2026-13-01"])
def test_legacy_import_rejects_bad_created_at_with_its_line(store: MemoryStore, bad: str) -> None:
    import json

    from recallkeeper_mcp.jsonl_io import ImportFormatError, import_lines

    lines = [
        json.dumps({"content": "Good line one", "kind": "fact", "source_bot": "juno"}),
        json.dumps({"content": "Bad line two", "kind": "fact", "source_bot": "juno", "created_at": bad}),
    ]
    with pytest.raises(ImportFormatError, match="line 2: created_at") as err:
        import_lines(store, lines)
    assert err.value.line == 2
    assert _count(store) == 0


def test_v2_import_rejects_bad_created_at_with_its_line(store: MemoryStore) -> None:
    import json

    from recallkeeper_mcp.jsonl_io import ImportFormatError, export_lines, import_lines

    store.remember("Exported row", "fact", "juno")
    good = export_lines(store)[0]
    bad = json.loads(good)
    bad["id"] = "other-id"
    bad["created_at"] = "last tuesday"
    with pytest.raises(ImportFormatError, match="line 2: created_at") as err:
        import_lines(store, [good, json.dumps(bad)])
    assert err.value.line == 2
    assert _count(store) == 1
