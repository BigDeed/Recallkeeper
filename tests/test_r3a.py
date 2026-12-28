"""Redesign R3-a: changes to ask, brief, the server instructions and startup that need no
migration. One section per item of the R3-a brief."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pytest

from recallkeeper_mcp import cli as cli_mod
from recallkeeper_mcp import dbguard
from recallkeeper_mcp import server as server_mod
from recallkeeper_mcp.ask import UNAVAILABLE_WHY, _earlier_snippet
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.dbguard import MISSING_SENTENCE, MissingDatabaseError
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore

from .test_ask_brief import NOW, TODAY, bow, day, disabled

LINE = re.compile(r"^\[\d{4}-\d{2}-\d{2}\] [A-Z][\w .'-]*: ")


@pytest.fixture(params=["embeddings_off", "embeddings_on"])
def any_store(request, tmp_path: Path) -> MemoryStore:
    emb: EmbeddingService = disabled() if request.param == "embeddings_off" else bow()
    mem = MemoryStore(tmp_path / f"{request.param}.db", emb)
    yield mem
    mem.close()


# ------------------------------------------------------------------ 2. date and author


def _memory_lines(text: str) -> list[str]:
    """The lines of brief's text that are not headings, card lines or how lines."""
    out = []
    for line in text.splitlines():
        if not line or line.endswith(":") or line.startswith("- ") or line.startswith(
            ("Open review", "No open review", "Call review_cards", "No rules", "Nothing is stored")
        ):
            continue
        out.append(line)
    return out


def test_brief_items_and_text_lines_carry_date_and_author(any_store: MemoryStore) -> None:
    any_store.remember("Never book anything before nine on Mondays", "rule", "robin",
                       provenance="owner_words", source_ref="chat:1", created_at=day(10, 1))
    any_store.remember("Iris school pickup is at three", "decision", "robin", subject="Iris school",
                       provenance="owner_words", source_ref="chat:2", created_at=day(11, 2))
    any_store.remember("Amos tried the new ramen place", "fact", "amos", created_at=day(11, 15))
    any_store.remember("Iris school play is next Friday", "fact", "juno", created_at=day(11, 12))
    out = any_store.brief(topic="Iris school", now=NOW)
    for part in (out["rules"], out["recent"], out["topic"]["decisions"], out["topic"]["hits"]):
        assert part, out
        for row in part:
            assert row["said_by"] and row["when"], row
    assert out["rules"][-1]["said_by"] == "Robin" and out["rules"][-1]["when"] == "Oct 1, 2026"
    lines = _memory_lines(out["text"])
    assert lines and all(LINE.match(line) for line in lines), lines
    assert "[2026-10-01] Robin: Never book anything before nine on Mondays" in lines
    assert "[2026-11-15] Amos: Amos tried the new ramen place" in lines
    assert any(line.startswith("[2026-11-12] Juno: Iris school play") for line in lines)


def test_text_day_is_the_local_day_of_when(store: MemoryStore) -> None:
    from datetime import timedelta, timezone
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        ny = ZoneInfo("America/New_York")
    except ZoneInfoNotFoundError:
        ny = timezone(timedelta(hours=-5))
    # 02:00 UTC on Nov 12 is 9 pm on Nov 11 in New York.
    store.remember("Amos tried the new ramen place", "fact", "amos",
                   created_at="2026-11-12T02:00:00+00:00")
    out = store.brief(now=NOW, tz=ny)
    assert out["recent"][0]["when"] == "Nov 11, 2026"
    assert "[2026-11-11] Amos: Amos tried the new ramen place" in out["text"]


def test_ask_lists_carry_date_and_author(any_store: MemoryStore) -> None:
    long = "Tessa Marlow monthly phone plan with Verizon for her iPhone costs {}"
    for m, amount in ((8, 40), (9, 45), (10, 50)):
        any_store.remember(long.format(f"${amount}"), "fact", "juno", created_at=day(m, 1))
    any_store.remember("Tessa Marlow phone case is blue", "fact", "amos", created_at=day(10, 3))
    out = any_store.ask("Tessa phone plan Verizon", today=TODAY)
    for part in ("earlier", "also"):
        for row in out[part]:
            assert row["said_by"] and row["when"], (part, row)
    assert out["earlier"] and out["earlier"][0]["said_by"] == "Juno"


# ------------------------------------------------------------------ 3. earlier values in the answer

LONG = "Tessa Marlow monthly phone plan with Verizon for her iPhone costs {}"
FILLER = ["The plumber fixed the kitchen sink", "Garbage pickup moved to Thursday",
          "Soccer practice is Saturday", "Lawn mower needs a blade", "Pool filter replaced",
          "Gutter cleaning booked"]


def _fill(store: MemoryStore, n: int = 36) -> None:
    """Unrelated notes, so the words of the test notes are real keywords for recall."""
    for i in range(n):
        store.remember(FILLER[i % len(FILLER)] + f" ({i})", "fact", "juno", created_at=day(1 + i % 9, 2))


def test_answer_shows_at_most_two_earlier_values_newest_first(any_store: MemoryStore) -> None:
    _fill(any_store)
    for m, amount in ((6, 30), (7, 35), (8, 40), (9, 45), (10, 50)):
        any_store.remember(LONG.format(f"${amount}"), "fact", "juno", created_at=day(m, 1))
    out = any_store.ask("Tessa phone plan Verizon", today=TODAY)
    # Five values: the current one, and the newest two earlier ones (EARLIER_MAX), the same
    # two the answer names.
    assert [e["text"][-3:] for e in out["earlier"]] == ["$45", "$40"]
    assert out["earlier_total"] == 4  # a bot knows that two more exist
    head = f"Juno noted on Oct 1, 2026: {LONG.format('$50')}."
    assert out["answer"] == (
        head + " Earlier: ...her iPhone costs $45 (Sep 1). Earlier: ...her iPhone costs $40 (Aug 1)."
    )
    tail = out["answer"][len(head):]
    for part in re.findall(r"Earlier: (.*?) \(\w{3} \d{1,2}\)\.", tail):
        assert len(part) <= 60, part


def test_answer_without_earlier_values_has_no_tail(any_store: MemoryStore) -> None:
    any_store.remember("Iris Marlow favorite color is green", "fact", "juno", created_at=day(10, 1))
    out = any_store.ask("Iris Marlow favorite color", today=TODAY)
    assert out["earlier"] == [] and out["earlier_total"] == 0
    assert out["answer"] == "Juno noted on Oct 1, 2026: Iris Marlow favorite color is green."
    assert "Earlier" not in out["answer"]


def test_short_earlier_value_is_shown_whole_without_a_double_stop() -> None:
    from recallkeeper_mcp.ask import _earlier_snippet, _earlier_tail

    assert _earlier_snippet("Water bill is $82.", "Water bill is $95.") == "Water bill is $82."
    tail = _earlier_tail({"content": "Water bill is $95."},
                         [{"content": "Water bill is $82.", "created_at": day(10, 2)}], None)
    assert tail == " Earlier: Water bill is $82 (Oct 2)."
    # A long text that differs from the first word on is cut from its start.
    long_old = "Completely different wording " + "x " * 40
    assert _earlier_snippet(long_old, "Another text entirely").startswith("Completely different")
    assert len(_earlier_snippet(long_old, "Another text entirely")) <= 60


def _heavy(store: MemoryStore, pad: str = "") -> dict:
    """Every list full: a long series (2 earlier), other matches (3 also) and other notes on the
    same person (3 related)."""
    _fill(store, 120)
    for m in range(1, 11):
        store.remember(LONG.format(f"${30 + m}") + pad, "fact", "juno", created_at=day(m, 1))
    for i, w in enumerate(["store visit", "screen repair", "case order", "trade in offer",
                           "family line", "data limit"]):
        store.remember(f"Tessa Marlow {w} at Verizon for the iPhone" + pad, "fact", "amos",
                       created_at=day(10, 10 + i))
    return store.ask("Tessa phone plan Verizon iPhone", today=TODAY)


def test_whole_ask_result_stays_under_about_500_tokens(any_store: MemoryStore) -> None:
    """2000 characters is the codebase's yardstick for about 500 tokens (BRIEF_TEXT_CHARS)."""
    out = _heavy(any_store)
    size = len(json.dumps(out))
    print(f"\nask result, notes of normal length: {size} characters")
    assert out["answer"] and out["answer"].count("Earlier:") == 2
    assert len(out["earlier"]) == 2 and len(out["also"]) == 3 and len(out["related"]) == 3
    assert out["sources"] is not None
    assert size < 2000, size


def test_ask_result_size_with_every_text_at_its_cap(store: MemoryStore) -> None:
    """A measurement, printed for the CHANGELOG: every text is long enough to be cut."""
    pad = " with extra words about the account, the billing day and the phone shop in town" * 4
    out = _heavy(store, pad)
    size = len(json.dumps(out))
    print(f"\nask result, every text at its cap: {size} characters")
    assert len(out["related"]) == 3 and len(out["earlier"]) == 2
    assert size < 2800, size  # about 2,700 characters, about 675 tokens by chars/4 (CHANGELOG)


# ------------------------------------------------------------------ 4. memory unavailable



class _Broken:
    """A connection whose every call raises, as a locked or failing database would."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def execute(self, *_a, **_k):
        raise self.exc

    def __getattr__(self, _name):
        raise self.exc




@contextmanager
def _broken(store: MemoryStore, exc: Exception):
    real = store._conn
    store._conn = _Broken(exc)
    try:
        yield
    finally:
        store._conn = real


def _assert_ask_unavailable(out: dict, normal_keys: set[str]) -> None:
    assert out["status"] == "unavailable"
    assert out["answer"] is None and out["confidence"] == "unavailable"
    assert out["why"] == UNAVAILABLE_WHY
    assert set(out) == normal_keys
    assert "database" not in out["why"] and "locked" not in json.dumps(out)




@pytest.mark.parametrize("exc", [
    sqlite3.OperationalError("database is locked"),
    sqlite3.DatabaseError("database disk image is malformed at /secret/path"),
    RuntimeError("boom with row text Iris secret"),
])
def test_ask_and_brief_say_unavailable_when_the_read_fails(
    any_store: MemoryStore, caplog, exc: Exception
) -> None:
    _fill(any_store, 30)
    any_store.remember("Iris Marlow favorite color is green", "fact", "juno", created_at=day(10, 1))
    normal = any_store.ask("Iris Marlow favorite color", today=TODAY)
    assert normal["status"] == "ok" and normal["answer"]
    normal_brief = any_store.brief(now=NOW, topic="Iris")
    assert normal_brief["status"] == "ok"
    with _broken(any_store, exc):
        out = any_store.ask("Iris Marlow favorite color", today=TODAY)
        b = any_store.brief(now=NOW, topic="Iris")
    _assert_ask_unavailable(out, set(normal))
    assert "secret" not in json.dumps(out)
    assert b["status"] == "unavailable" and b["text"] == UNAVAILABLE_WHY == b["why"]
    assert b["rules"] is None and b["recent"] is None and b["open"] is None and b["topic"] is None
    assert set(b) == set(normal_brief)  # the same keys as a normal brief (R3-a2)
    assert "secret" not in json.dumps(b) and "locked" not in json.dumps(b)
    assert "Iris secret" not in caplog.text and "/secret/path" not in caplog.text
    assert "memory could not be read" in caplog.text


def test_closed_store_is_unavailable_not_dont_know(tmp_path: Path) -> None:
    s = MemoryStore(tmp_path / "c.db", disabled())
    s.remember("Iris Marlow favorite color is green", "fact", "juno", created_at=day(10, 1))
    keys = set(s.ask("zebra telescope", today=TODAY))
    s.close()
    out = s.ask("Iris Marlow favorite color", today=TODAY)
    _assert_ask_unavailable(out, keys)
    b = s.brief(now=NOW)
    assert b["status"] == "unavailable" and "topic" not in b


def test_validation_errors_still_raise(store: MemoryStore) -> None:
    with _broken(store, sqlite3.OperationalError("database is locked")):
        with pytest.raises(ValueError, match="question must not be empty"):
            store.ask("  ")
        with pytest.raises(ValueError, match="may not call tool 'recall'"):
            store.ask("anything", denied=frozenset({"recall"}))


def test_unavailable_is_not_a_level_of_the_scale() -> None:
    from recallkeeper_mcp.ask import CONFIDENCE_LEVELS, _lower

    assert "unavailable" not in CONFIDENCE_LEVELS
    assert _lower("sure") == "fairly sure" and _lower("not sure") == "not sure"


async def test_unavailable_over_mcp(store: MemoryStore, tmp_data: Path) -> None:
    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
    from recallkeeper_mcp.config import Settings
    from recallkeeper_mcp.policy_enforcement import policy_test_override
    from recallkeeper_mcp.server import create_mcp_server

    settings = Settings(data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1",
                        port=47995, max_content_bytes=4096, rate_limit_per_minute=1000)
    mcp = create_mcp_server(settings, store)
    install_policies({"fleet": FLEET_DEFAULT})
    store.remember("Iris Marlow favorite color is green", "fact", "juno")
    with _broken(store, sqlite3.OperationalError("database is locked")), \
            policy_test_override(FLEET_DEFAULT):
        res = await mcp.call_tool("ask", {"question": "Iris color"})
        out = res[1] if isinstance(res, tuple) else res
        res = await mcp.call_tool("brief", {})
        b = res[1] if isinstance(res, tuple) else res
    assert out["status"] == "unavailable" and out["confidence"] == "unavailable"
    assert b["status"] == "unavailable" and b["text"] == UNAVAILABLE_WHY


# ------------------------------------------------------------------ 5. sources


def test_sources_count_sayers_owner_words_and_kinds(any_store: MemoryStore) -> None:
    _fill(any_store)
    any_store.remember(LONG.format("$45"), "fact", "juno", created_at=day(9, 1))
    any_store.remember(LONG.format("$50"), "note", "amos", created_at=day(10, 1))
    out = any_store.ask("Tessa phone plan Verizon", today=TODAY)
    assert len(out["earlier"]) == 1
    assert out["sources"] == {"distinct_sayers": 2, "owner_words": False, "kinds": ["fact", "note"]}


def test_sources_see_owner_words(any_store: MemoryStore) -> None:
    _fill(any_store)
    any_store.remember("Iris Marlow favorite color is green", "fact", "robin",
                       provenance="owner_words", source_ref="chat:1", created_at=day(10, 1))
    out = any_store.ask("Iris Marlow favorite color", today=TODAY)
    assert out["sources"] == {"distinct_sayers": 1, "owner_words": True, "kinds": ["fact"]}
    assert any_store.ask("zebra telescope", today=TODAY)["sources"] is None


def test_sources_never_change_the_confidence(store: MemoryStore) -> None:
    """Information only in R3-a: the same candidates with other writers and provenance give
    other receipts but the same confidence. Since the owner's answers (rule 15), a fact in the
    owner's own words is quoted with a why that says so; the confidence stays the same."""
    from recallkeeper_mcp.ask import build_ask

    from .test_ask_brief import item

    kw = dict(entity="nothing-here", viewer=None, client_id="fleet", span=None, tz=None, today=TODAY)
    seen = []
    for bots, prov in ((("juno", "juno"), "bot_inferred"), (("juno", "robin"), "owner_words")):
        rows = [
            item(LONG.format("$45"), day(9, 1), entities=("tessa",), cosine=0.9,
                 matched_by="both", id="a", source_bot=bots[0]),
            item(LONG.format("$50"), day(10, 1), entities=("tessa",), cosine=0.9,
                 matched_by="both", id="b", source_bot=bots[1], provenance=prov),
        ]
        out = build_ask(store, "Tessa phone plan", rows, **kw)
        seen.append((out["sources"], out["confidence"], out["why"]))
    assert seen[0][0] == {"distinct_sayers": 1, "owner_words": False, "kinds": ["fact"]}
    assert seen[1][0] == {"distinct_sayers": 2, "owner_words": True, "kinds": ["fact"]}
    assert seen[0][1] == seen[1][1] == "sure"
    assert seen[0][2] == "It matches the question by meaning and by words."
    assert seen[1][2] == "It is Robin's own answer, and the newest one found to this question."


def test_a_bad_viewer_still_raises(store: MemoryStore) -> None:
    store.remember("Iris Marlow favorite color is green", "fact", "juno")
    for call in (lambda: store.ask("Iris color", viewer="Bad Bot!"),
                 lambda: store.brief(viewer="Bad Bot!")):
        with pytest.raises(ValueError):
            call()


# ------------------------------------------------------------------ 6. related


def test_related_shares_an_entity_newest_first_outside_the_series(any_store: MemoryStore) -> None:
    _fill(any_store)
    any_store.remember(LONG.format("$45"), "fact", "juno", created_at=day(9, 1))
    any_store.remember(LONG.format("$50"), "fact", "juno", created_at=day(10, 1))
    any_store.remember("Tessa Marlow book club meets on Tuesday", "fact", "amos",
                       created_at=day(10, 5))
    any_store.remember("Tessa Marlow birthday dinner is booked for Friday at the Thai place",
                       "fact", "juno", created_at=day(10, 7))
    any_store.remember("Tessa Marlow likes oat milk", "fact", "juno", created_at=day(9, 20))
    any_store.remember("Tessa Marlow old school friend moved away", "fact", "juno",
                       created_at=day(8, 20))
    any_store.remember("Iris Marlow is in the school play", "fact", "juno", created_at=day(11, 1))
    out = any_store.ask("Tessa phone plan Verizon", today=TODAY)
    series = {out["current"]["id"], *(e["id"] for e in out["earlier"])}
    rel = out["related"]
    assert [r["text"][:30] for r in rel] == [
        "Tessa Marlow birthday dinner i", "Tessa Marlow book club meets o", "Tessa Marlow likes oat milk"]
    assert not series & {r["id"] for r in rel}
    assert rel[0] == {"id": rel[0]["id"], "said_by": "Juno", "when": "Oct 7, 2026",
                      "text": "Tessa Marlow birthday dinner is booked for Friday at the..."}
    assert all(len(r["text"]) <= 60 for r in rel)


def test_related_ignores_the_owner_and_common_entities(store: MemoryStore) -> None:
    from recallkeeper_mcp.ask import related

    for i in range(30):
        store.remember(f"Tessa note {i} about the garden", "fact", "juno", created_at=day(1 + i % 8, 2))
    store.remember("Robin likes the blue car", "fact", "juno", entities=["robin"], created_at=day(9, 1))
    store.remember("Robin likes his coffee black", "fact", "juno", entities=["robin"], created_at=day(9, 2))
    owner_row = {"entities": ["robin"]}
    assert related(store, owner_row, set(), frozenset({"robin"}), "robin", "fleet", None) == []
    common = __import__("recallkeeper_mcp.ask", fromlist=["common_entities"]).common_entities(
        store, "robin", "fleet")
    assert "tessa" in common
    assert related(store, {"entities": ["tessa"]}, set(), common, "robin", "fleet", None) == []
    # Without the common rule the same row would bring three Tessa notes.
    assert len(related(store, {"entities": ["tessa"]}, set(), frozenset(), "robin", "fleet", None)) == 3


def test_related_skips_forgotten_and_superseded(store: MemoryStore) -> None:
    from recallkeeper_mcp.ask import related

    a = store.remember("Iris Marlow shoe size is 4", "fact", "juno", created_at=day(9, 1))
    b = store.remember("Iris Marlow likes the park", "fact", "juno", created_at=day(9, 2))
    c = store.remember("Iris Marlow teacher is Ms. Park", "fact", "juno", created_at=day(9, 3))
    store.forget(b, "wrong", "juno")
    store.supersede(c, "Iris Marlow teacher is Mr. Lee", "juno")
    rel = related(store, {"entities": ["iris"]}, {a}, frozenset({"robin"}), "robin", "fleet", None)
    assert [r["text"] for r in rel] == ["Iris Marlow teacher is Mr. Lee"]


def test_hidden_rows_never_change_related(tmp_path: Path) -> None:
    """A store with many hidden rows on the same entity, newer than every visible one, gives a
    restricted caller exactly the related list of a store without them."""
    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies

    from .test_ask_brief import RESTRICTED, _masked

    install_policies({"fleet": FLEET_DEFAULT, "restricted": RESTRICTED})
    stores = []
    for name, hidden in (("plain", False), ("full", True)):
        s = MemoryStore(tmp_path / f"{name}.db", disabled())
        _fill(s, 40)
        s.remember(LONG.format("$45"), "fact", "claude-code", created_at=day(9, 1))
        s.remember(LONG.format("$50"), "fact", "claude-code", created_at=day(10, 1))
        for i in range(5):
            s.remember(f"Tessa Marlow visible note {i} about her car", "fact", "claude-code",
                       created_at=day(10, 2 + i))
        if hidden:
            for i in range(12):
                s.remember(f"Tessa Marlow clinic visit {i} for her checkup", "fact",
                           ["juno", "quartermaster"][i % 2], sensitivity=["medical", "id"][i % 2],
                           created_at=day(11, 1 + i))
        stores.append(s)
    plain, full = stores
    try:
        robin = full.ask("Tessa phone plan Verizon", viewer="robin", today=TODAY)
        assert all("clinic" in r["text"] for r in robin["related"]) and len(robin["related"]) == 3
        for client, viewer in (("restricted", "claude-code"), ("restricted", None), ("fleet", None),
                               ("fleet", "claude-code"), ("fleet", "amos")):
            for q in ("Tessa phone plan Verizon", "Tessa car", "Tessa"):
                a = plain.ask(q, viewer=viewer, client_id=client, today=TODAY)
                b = full.ask(q, viewer=viewer, client_id=client, today=TODAY)
                assert _masked(a["related"]) == _masked(b["related"]), (client, viewer, q)
                assert _masked(a) == _masked(b), (client, viewer, q)
                assert not any("clinic" in r["text"] for r in b["related"])
    finally:
        plain.close()
        full.close()


# ------------------------------------------------------------------ 7. missing database file


# Every command that opens the database, with the arguments it needs.
GUARDED = [
    ("serve",), ("audit",), ("ingest-inbox",), ("export",), ("secrets-scan",),
    ("backfill-embeddings",), ("purge", "some-id"), ("ingest", "FILE"), ("import", "FILE"),
]


def _settings_for(data: Path) -> Settings:
    return Settings(data_dir=data, token_file=data / "token", host="127.0.0.1", port=47994,
                    max_content_bytes=4096, rate_limit_per_minute=1000)


@pytest.fixture
def no_allow(monkeypatch):
    monkeypatch.delenv(dbguard.ALLOW_NEW_DB_ENV, raising=False)


def _used(data: Path) -> Path:
    """Open and close a store once, so the folder has its marker. Returns the db path."""
    db = data / "recallkeeper.db"
    MemoryStore(db, disabled()).close()
    assert dbguard.marker_path(db).exists()
    return db


def _lose(db: Path, how: str) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db) + suffix)
        if p.exists():
            p.unlink()
    if how == "zero":
        db.write_bytes(b"")


def _cli(monkeypatch, capsys, *args: str) -> tuple[int, str]:
    monkeypatch.setattr("sys.argv", ["recallkeeper", *args])
    with pytest.raises(SystemExit) as exc:
        cli_mod.main()
    cap = capsys.readouterr()
    return exc.value.code, cap.out + cap.err


def test_marker_is_written_once_with_mode_600(tmp_path: Path) -> None:
    db = _used(tmp_path)
    marker = dbguard.marker_path(db)
    body = json.loads(marker.read_text(encoding="utf-8"))
    assert body["database"] == "recallkeeper.db" and body["schema_version"] >= 1 and body["first_seen"]
    if os.name != "nt":
        assert marker.stat().st_mode & 0o777 == 0o600
    before = (marker.read_bytes(), marker.stat().st_mtime_ns)
    MemoryStore(db, disabled()).close()
    MemoryStore(db, disabled(), migrate=False).close()
    assert (marker.read_bytes(), marker.stat().st_mtime_ns) == before
    assert not list(tmp_path.glob(".initialized-*"))  # no temp file left


def test_fresh_install_with_tokens_issued_first_starts(tmp_data: Path, no_allow) -> None:
    """What install.sh and issue-token.sh leave before the first start: a token, a tokens dir
    with a client token, an empty backups dir, even an alerts.log from a failed first try."""
    (tmp_data / "tokens").mkdir(mode=0o700)
    (tmp_data / "tokens" / "claude-code").write_text("c" * 40 + "\n", encoding="utf-8")
    (tmp_data / "backups").mkdir()
    (tmp_data / "alerts.log").write_text("recallkeeper unit failed\n", encoding="utf-8")
    assert not dbguard.marker_path(tmp_data / "recallkeeper.db").exists()
    server_mod.build_app(_settings_for(tmp_data))
    try:
        assert (tmp_data / "recallkeeper.db").exists()
        assert dbguard.marker_path(tmp_data / "recallkeeper.db").exists()
    finally:
        server_mod.get_store().close()


@pytest.mark.parametrize("how", ["deleted", "zero"])
def test_store_refuses_a_lost_database_in_a_used_folder(tmp_path: Path, no_allow, how: str) -> None:
    db = _used(tmp_path)
    _lose(db, how)
    with pytest.raises(MissingDatabaseError) as exc:
        MemoryStore(db, disabled())
    assert str(exc.value) == MISSING_SENTENCE
    with pytest.raises(MissingDatabaseError):
        MemoryStore(db, disabled(), migrate=False)
    assert db.exists() == (how == "zero") and (how != "zero" or db.stat().st_size == 0)
    assert not Path(str(db) + "-wal").exists()


def test_other_databases_in_the_folder_are_not_guarded(tmp_path: Path, no_allow) -> None:
    _used(tmp_path)  # the marker names recallkeeper.db
    MemoryStore(tmp_path / "copy.db", disabled()).close()


def test_an_unreadable_marker_counts_as_used(tmp_path: Path, no_allow) -> None:
    db = tmp_path / "recallkeeper.db"
    dbguard.marker_path(db).write_text("not json", encoding="utf-8")
    with pytest.raises(MissingDatabaseError):
        MemoryStore(db, disabled())


@pytest.mark.parametrize("how", ["deleted", "zero"])
@pytest.mark.parametrize("command", GUARDED, ids=lambda c: c[0])
def test_every_database_command_refuses(tmp_data: Path, no_allow, monkeypatch, capsys,
                                        command, how) -> None:
    db = _used(tmp_data)
    _lose(db, how)
    note = tmp_data / "notes.md"
    note.write_text("- a note\n", encoding="utf-8")
    args = [str(note) if a == "FILE" else a for a in command]
    code, out = _cli(monkeypatch, capsys, *args)
    assert code == 2
    assert out.strip() == f"recallkeeper: {MISSING_SENTENCE}"
    assert "Traceback" not in out
    assert db.exists() == (how == "zero")
    if db.exists():
        assert db.stat().st_size == 0
    assert not Path(str(db) + "-wal").exists()


def test_override_works_only_for_exactly_1(tmp_path: Path, monkeypatch) -> None:
    db = _used(tmp_path)
    for value in ("0", "yes", "true", " 1", "1 ", "01", ""):
        _lose(db, "deleted")
        monkeypatch.setenv(dbguard.ALLOW_NEW_DB_ENV, value)
        with pytest.raises(MissingDatabaseError):
            MemoryStore(db, disabled())
        assert not db.exists(), value
    monkeypatch.setenv(dbguard.ALLOW_NEW_DB_ENV, "1")
    MemoryStore(db, disabled()).close()
    assert db.exists()


def test_allow_create_opens_a_new_database(tmp_path: Path, no_allow) -> None:
    db = _used(tmp_path)
    _lose(db, "deleted")
    MemoryStore(db, disabled(), allow_create=True).close()
    assert db.exists()


def test_migrate_may_create_and_restore_fills_the_empty_folder(tmp_data: Path, no_allow,
                                                              monkeypatch, capsys) -> None:
    import socket

    src = tmp_data.parent / "elsewhere"
    src.mkdir()
    keep = MemoryStore(src / "recallkeeper.db", disabled())
    keep.remember("Iris Marlow favorite color is green", "fact", "juno")
    keep.close()
    backup = tmp_data.parent / "backup.db"
    con = sqlite3.connect(str(src / "recallkeeper.db"))
    con.execute(f"VACUUM INTO '{backup}'")
    con.close()
    db = _used(tmp_data)
    _lose(db, "deleted")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        monkeypatch.setenv("RECALLKEEPER_PORT", str(sock.getsockname()[1]))
    monkeypatch.setenv("RECALLKEEPER_HOST", "127.0.0.1")
    code, out = _cli(monkeypatch, capsys, "restore", str(backup), "--yes")
    assert code == 0, out
    s = MemoryStore(db, disabled())
    try:
        assert s._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
    finally:
        s.close()
    _lose(db, "deleted")
    # R3-d1: a plain migrate now refuses a lost database; --new-database creates one on purpose.
    code, out = _cli(monkeypatch, capsys, "migrate", "--force")
    assert code == 2 and MISSING_SENTENCE in out
    assert not db.exists()
    code, out = _cli(monkeypatch, capsys, "migrate", "--force", "--new-database")
    assert code == 0, out
    assert db.exists()


_RUNNER = """
from recallkeeper_mcp.embeddings import EmbeddingService

def _no_model(local_files_only):
    raise RuntimeError("no embedding model in this test")

EmbeddingService._new_model = staticmethod(_no_model)
from recallkeeper_mcp.server import run_server
run_server()
"""


def test_serve_exits_2_with_one_sentence(tmp_path: Path) -> None:
    import os
    import socket
    import subprocess
    import sys

    data = tmp_path / "used"
    data.mkdir()
    (data / "token").write_text("t" * 40 + "\n", encoding="utf-8")
    (data / "token").chmod(0o600)
    db = _used(data)
    _lose(db, "deleted")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if k != dbguard.ALLOW_NEW_DB_ENV}
    env.update(RECALLKEEPER_DATA_DIR=str(data), RECALLKEEPER_TOKEN_FILE=str(data / "token"),
               RECALLKEEPER_TOKENS_DIR=str(data / "tokens"), RECALLKEEPER_PORT=str(port),
               RECALLKEEPER_HOST="127.0.0.1")
    proc = subprocess.run([sys.executable, "-c", _RUNNER], env=env, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 2, proc.stderr[-500:]
    lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert lines[-1] == f"recallkeeper: {MISSING_SENTENCE}"
    assert "Traceback" not in proc.stderr
    assert not db.exists()


@pytest.mark.skipif(os.name == "nt", reason="Windows prevents renaming an open database file")
def test_health_reports_database_present(tmp_data: Path) -> None:
    from starlette.testclient import TestClient

    from recallkeeper_mcp.server import create_mcp_server

    store = MemoryStore(tmp_data / "recallkeeper.db", disabled())
    try:
        mcp = create_mcp_server(_settings_for(tmp_data), store)
        with TestClient(mcp.streamable_http_app(), base_url="http://127.0.0.1") as http:
            assert http.get("/health").json()["database_present"] is True
            (tmp_data / "recallkeeper.db").rename(tmp_data / "moved.db")
            assert http.get("/health").json()["database_present"] is False
            (tmp_data / "recallkeeper.db").write_bytes(b"")
            assert http.get("/health").json()["database_present"] is False
    finally:
        store.close()


# ------------------------------------------------------------------ 8. owner words win (test only)

OWNER_CASES = [
    # (owner kind, owner text, bot text, question)
    ("rule", "Never book anything before nine on Mondays",
     "Booking things before nine on Mondays is fine now", "Can I book anything before nine on Mondays?"),
    ("decision", "We use the blue car for school runs",
     "We use the red car for school runs now", "Which car do we use for school runs?"),
]


def _owner_and_bot(store: MemoryStore, kind: str, owner_text: str, bot_text: str, bot_kind: str) -> None:
    _fill(store)
    store.remember(owner_text, kind, "robin", provenance="owner_words", source_ref="chat:1",
                   created_at=day(10, 1))
    # Newer, and written by a bot. A bot's rule or decision is stored as a note.
    store.remember(bot_text, bot_kind, "juno", created_at=day(11, 10))


@pytest.mark.parametrize("kind, owner_text, bot_text, question", OWNER_CASES)
@pytest.mark.parametrize("bot_kind", ["rule", "note", "fact"])
def test_a_bot_note_never_replaces_an_owner_rule_in_brief(any_store: MemoryStore, kind, owner_text,
                                                           bot_text, question, bot_kind) -> None:
    _owner_and_bot(any_store, kind, owner_text, bot_text, bot_kind)
    brief = any_store.brief(now=NOW, viewer="robin")
    assert [r["text"] for r in brief["rules"]] == [owner_text]
    assert brief["rules"][0]["said_by"] == "Robin"


# R3-a item 8 found a gap: with the test embedder, the newer bot note "We use the red car ..."
# has a higher cosine (0.825) than the owner's decision (0.75), and ask quoted the bot note at
# "sure". These cases were strict xfails until R3-c P4 (ask.owner_lift and rule 6 of
# decide_confidence): the owner's decision is quoted, at most "fairly sure", with the bot note
# under also (tests/test_r3c.py checks the confidence and the note line).
ASK_OWNER_CASES = [
    pytest.param(emb, *case, bot_kind,
                 id=f"{emb}-{case[0]}-{bot_kind}")
    for emb in ("embeddings_off", "embeddings_on")
    for case in OWNER_CASES
    for bot_kind in ("rule", "note", "fact")
]


@pytest.mark.parametrize("emb, kind, owner_text, bot_text, question, bot_kind", ASK_OWNER_CASES)
def test_a_bot_note_never_replaces_an_owner_rule_in_ask(tmp_path: Path, emb, kind, owner_text,
                                                         bot_text, question, bot_kind) -> None:
    store = MemoryStore(tmp_path / "o.db", disabled() if emb == "embeddings_off" else bow())
    try:
        _owner_and_bot(store, kind, owner_text, bot_text, bot_kind)
        out = store.ask(question, today=TODAY, viewer="robin")
        assert out["current"]["text"] == owner_text, out["answer"]
        assert out["source"] == "Robin's own words"
        assert out["earlier"] == []  # a rule or decision never joins a series
    finally:
        store.close()


# ------------------------------------------------------------------ R3-a2 2. earlier snippet


PIANO_OLD = ("Mia's piano lesson with Mrs. Kowalski at the community center on Elm Street "
             "costs $45 per week.")


@pytest.mark.parametrize("current", [
    "Now Mia's piano lesson with Mrs. Kowalski at the community center on Elm Street costs $50 per week.",
    "The piano lesson for Mia with Mrs. Kowalski at the community center on Elm Street costs $50 per week.",
    "Mia's piano lesson with Mrs. Kowalski at the community center on Elm Street costs $50 per week.",
])
def test_earlier_snippet_keeps_the_old_value_when_the_start_changes(current: str) -> None:
    out = _earlier_snippet(PIANO_OLD, current)
    assert "$45" in out and len(out) <= 60, out


def test_earlier_snippet_value_at_the_end_and_short_values() -> None:
    old = "Tessa Marlow monthly phone plan with Verizon for her iPhone costs $45"
    new = "Tessa Marlow monthly phone plan with Verizon for her iPhone costs $50"
    assert _earlier_snippet(old, new) == "...her iPhone costs $45"
    assert _earlier_snippet("$45", "$50") == "$45"
    assert _earlier_snippet("No.", "Yes.") == "No."


def test_earlier_snippet_with_unicode() -> None:
    old = "Die Miete für die Wohnung in der Kastanienallee in Köln beträgt jetzt 950 € im Monat"
    new = "Neu: die Miete für die Wohnung in der Kastanienallee in Köln beträgt jetzt 990 € im Monat"
    out = _earlier_snippet(old, new)
    assert "950 €" in out and len(out) <= 60, out


# ------------------------------------------------------------------ R3-a2 3. unavailable log


def test_unavailable_log_names_type_and_frame_but_no_text(store: MemoryStore, monkeypatch,
                                                           caplog) -> None:
    from recallkeeper_mcp import ask as ask_mod

    store.remember("Iris Marlow favorite color is green", "fact", "juno")

    def broken(*_a, **_k):
        raise TypeError("secret row text Iris green")

    monkeypatch.setattr(ask_mod, "build_ask", broken)
    out = store.ask("Iris color", today=TODAY)
    assert out["status"] == "unavailable"
    line = next(r.getMessage() for r in caplog.records if "could not be read" in r.getMessage())
    assert "TypeError at test_r3a.py:" in line and ":broken)" in line
    assert "secret" not in caplog.text and "green" not in caplog.text


def test_operational_error_message_is_logged_without_row_text(store: MemoryStore, caplog) -> None:
    with _broken(store, sqlite3.OperationalError("database is locked")):
        store.brief(now=NOW)
    assert "OperationalError" in caplog.text and "database is locked" in caplog.text
    caplog.clear()
    msg = "Could not decode to UTF-8 column 'content' with text 'Iris secret marker'"
    with _broken(store, sqlite3.OperationalError(msg)):
        store.ask("Iris", today=TODAY)
    assert "Could not decode to UTF-8 column 'content'" in caplog.text
    assert "marker" not in caplog.text and "secret" not in caplog.text


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(3)])
def test_base_exceptions_are_never_caught(store: MemoryStore, exc: BaseException) -> None:
    import asyncio

    for e in (exc, asyncio.CancelledError()):
        with _broken(store, e):
            with pytest.raises(type(e)):
                store.ask("Iris", today=TODAY)
            with pytest.raises(type(e)):
                store.brief(now=NOW)


# ------------------------------------------------------------------ R3-a2 4. shapes and tail wording


def test_brief_keys_are_the_same_when_unavailable(store: MemoryStore) -> None:
    for topic in (None, "Iris"):
        normal = store.brief(now=NOW, topic=topic)
        with _broken(store, sqlite3.OperationalError("database is locked")):
            down = store.brief(now=NOW, topic=topic)
        assert set(normal) == set(down), topic
        assert normal["why"] is None and down["why"] == UNAVAILABLE_WHY


def test_tail_keeps_question_and_exclamation_marks() -> None:
    from recallkeeper_mcp.ask import _earlier_tail

    cur = {"content": "It is Wednesday.", "created_at": day(11, 2)}
    for text, shown in (("Is it Tuesday?", "Is it Tuesday?"), ("Tuesday!", "Tuesday!"),
                        ("Tuesday.", "Tuesday"), ("Tuesday...", "Tuesday...")):
        tail = _earlier_tail(cur, [{"content": text, "created_at": day(11, 1)}], None, TODAY)
        assert tail == f" Earlier: {shown} (Nov 1).", tail


def test_tail_shows_the_year_for_old_values() -> None:
    from recallkeeper_mcp.ask import _earlier_tail

    cur = {"content": "Rent is $990", "created_at": day(11, 1)}
    rows = [{"content": "Rent is $950", "created_at": day(1, 5)},
            {"content": "Rent is $900", "created_at": day(11, 20, 2025)}]
    tail = _earlier_tail(cur, rows, None, TODAY)
    assert tail == " Earlier: Rent is $950 (Jan 5). Earlier: Rent is $900 (Nov 20, 2025)."
    # Without today, the age is measured from the current memory.
    assert "(Nov 20, 2025)" in _earlier_tail(cur, rows, None, None)


# ------------------------------------------------------------------ R3-a2 6. test gaps


def test_related_ignores_the_owner_entity_on_its_own(store: MemoryStore) -> None:
    from recallkeeper_mcp.ask import related

    store.remember("Robin likes the blue car", "fact", "juno", entities=["robin"], created_at=day(9, 1))
    store.remember("Robin and Tessa Marlow like the beach", "fact", "juno", entities=["robin", "tessa"],
                   created_at=day(9, 2))
    store.remember("Tessa Marlow likes oat milk", "fact", "juno", entities=["tessa"], created_at=day(9, 3))
    # An empty common set: only the owner rule can keep the owner's rows out.
    assert related(store, {"entities": ["robin"]}, set(), frozenset(), "robin", "fleet", None) == []
    rel = related(store, {"entities": ["robin", "tessa"]}, set(), frozenset(), "robin", "fleet", None)
    assert [r["text"] for r in rel] == ["Tessa Marlow likes oat milk", "Robin and Tessa Marlow like the beach"]


def test_every_topic_line_has_date_and_author(any_store: MemoryStore) -> None:
    # Older than 14 days, so these show only in the topic part, never in recent.
    any_store.remember("Iris school pickup is at three", "decision", "robin", subject="Iris school",
                       provenance="owner_words", source_ref="chat:2", created_at=day(9, 2))
    any_store.remember("Iris school play is next Friday", "fact", "juno", created_at=day(9, 12))
    out = any_store.brief(topic="Iris school", now=NOW, viewer="robin")
    assert out["topic"]["decisions"] and out["topic"]["hits"]
    text = out["text"]
    part = text.split("About Iris school:\n", 1)[1].split("\n\n", 1)[0]
    lines = [line for line in part.splitlines() if line]
    assert lines and all(LINE.match(line) for line in lines), lines
    assert "[2026-09-02] Robin: Iris school pickup is at three" in lines
    assert "[2026-09-12] Juno: Iris school play is next Friday" in lines
    memory_part = text.split("\n\n", 1)[0]  # the open questions and how lines come after
    assert not any(line.startswith("- ") for line in memory_part.splitlines()), text


VIEWERS = (("restricted", "claude-code"), ("restricted", None), ("fleet", None),
           ("fleet", "claude-code"), ("fleet", "amos"))


def _common_store(path: Path, emb: EmbeddingService, hidden: bool) -> MemoryStore:
    """Counted over ALL rows, tessa is on (10 + 14) / 54 = 44 percent of a full store, so
    common; counted over visible rows it is 10 / 37 = 27 percent, so not common."""
    s = MemoryStore(path, emb)
    for i in range(26):
        s.remember(FILLER[i % 6] + f" ({i})", "fact", "juno", created_at=day(1 + i % 9, 2))
    s.remember(LONG.format("$45"), "fact", "claude-code", created_at=day(9, 1))
    s.remember(LONG.format("$50"), "fact", "amos", created_at=day(10, 1))
    for i in range(8):
        s.remember(f"Tessa Marlow visible note {i} about her bike", "fact", "claude-code",
                   created_at=day(10, 2 + i))
    s.remember("Never book anything before nine on Mondays", "rule", "robin",
               provenance="owner_words", source_ref="chat:1", created_at=day(11, 1))
    if hidden:
        s.remember(LONG.format("$99"), "fact", "quartermaster", sensitivity="medical",
                   created_at=day(11, 3))
        for i in range(14):
            s.remember(f"Tessa Marlow clinic visit {i} for her checkup", "fact",
                       ["juno", "quartermaster"][i % 2], sensitivity=["medical", "id"][i % 2],
                       created_at=day(11, 4 + i))
        s.remember("Remy medical plan stays with the clinic", "decision", "robin",
                   provenance="owner_words", source_ref="chat:2", sensitivity="medical",
                   created_at=day(11, 17))
    return s


@pytest.mark.parametrize("embname", ["off", "on"])
def test_hidden_rows_never_make_an_entity_common(tmp_path: Path, embname: str) -> None:
    """Fails if common_entities counted all rows: tessa would then be common for every caller
    of the full store, and related would be empty there but not in the plain store."""
    from recallkeeper_mcp.ask import common_entities
    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies

    from .test_ask_brief import RESTRICTED, _masked

    install_policies({"fleet": FLEET_DEFAULT, "restricted": RESTRICTED})
    mk = disabled if embname == "off" else bow
    plain = _common_store(tmp_path / "plain.db", mk(), False)
    full = _common_store(tmp_path / "full.db", mk(), True)
    try:
        # Positive control: for the privileged viewer the hidden rows count, and tessa is common.
        assert "tessa" in common_entities(full, "robin", "fleet")
        assert full.ask("Tessa phone plan Verizon", viewer="robin", today=TODAY)["related"] == []
        restricted = plain.ask("Tessa phone plan Verizon", viewer="claude-code",
                               client_id="restricted", today=TODAY)
        assert restricted["related"], "the comparison below must not be empty by accident"
        for client, viewer in VIEWERS:
            assert "tessa" not in common_entities(full, viewer, client), (client, viewer)
            for q in ("Tessa phone plan Verizon", "Tessa bike", "Tessa"):
                a = plain.ask(q, viewer=viewer, client_id=client, today=TODAY)
                b = full.ask(q, viewer=viewer, client_id=client, today=TODAY)
                assert _masked(a) == _masked(b), (client, viewer, q)
            for topic in (None, "Tessa"):
                a = plain.brief(viewer=viewer, client_id=client, topic=topic, now=NOW)
                b = full.brief(viewer=viewer, client_id=client, topic=topic, now=NOW)
                assert _masked(a) == _masked(b), (client, viewer, topic)
    finally:
        plain.close()
        full.close()

# ------------------------------------------------------------------ R3-a2 7. bm25 (known, not fixed)


def _bm25_store(path: Path, hidden: bool) -> MemoryStore:
    s = MemoryStore(path, disabled())
    for i in range(30):
        s.remember(FILLER[i % 6] + f" ({i})", "fact", "juno", created_at=day(1 + i % 9, 2))
    s.remember("Tessa Marlow boat", "fact", "claude-code", created_at=day(9, 1))  # short, word A
    s.remember("Tessa Marlow likes oat milk", "fact", "amos", created_at=day(9, 9))
    s.remember("Iris Marlow trailer hitch was replaced at the shop", "fact", "claude-code",
               created_at=day(9, 2))  # word B
    s.remember("Iris Marlow school bus leaves at seven", "fact", "juno", created_at=day(9, 3))
    if hidden:
        for i in range(25):  # hidden rows with word A make it a weaker keyword
            s.remember(f"boat clinic record {i}", "fact", "quartermaster", sensitivity="medical",
                       created_at=day(10, 1 + i))
    return s


def test_hidden_rows_never_change_the_keyword_order(tmp_path: Path) -> None:
    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies

    from .test_ask_brief import RESTRICTED, _masked

    install_policies({"fleet": FLEET_DEFAULT, "restricted": RESTRICTED})
    plain, full = _bm25_store(tmp_path / "p.db", False), _bm25_store(tmp_path / "f.db", True)
    try:
        for q in ("boat trailer", "trailer boat"):
            a = plain.ask(q, viewer="claude-code", client_id="restricted", today=TODAY)
            b = full.ask(q, viewer="claude-code", client_id="restricted", today=TODAY)
            assert _masked(a) == _masked(b), q
            a = plain.brief(viewer="claude-code", client_id="restricted", topic=q, now=NOW)
            b = full.brief(viewer="claude-code", client_id="restricted", topic=q, now=NOW)
            assert _masked(a) == _masked(b), q
    finally:
        plain.close()
        full.close()
