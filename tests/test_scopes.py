"""Memory scopes: shared, private, project and session memories, expiry, and the token rules
that make them hold (see scopes.py).

Bots and the owner come from the invented test profile: robin is the owner, pike, otto and
bram are ordinary bots.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from recallkeeper_mcp import migrations
from recallkeeper_mcp.client_policy import (
    FLEET_DEFAULT,
    ClientPolicy,
    _parse_policy_body,
    install_policies,
    load_policy_json,
)
from recallkeeper_mcp.config import Settings, load_settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.migrations import applied_versions, rollback_migration
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.scopes import (
    ScopeError,
    WriteScope,
    call_scope,
    resolve_write_scope,
    shared_only_sql,
)
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.token_admin import TokenError, issue_token
from recallkeeper_mcp.upkeep import run_upkeep

from . import invariance as inv
from .test_audit import BowEmbeddings

PRIVATE = WriteScope("private")


def _ago(hours: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).replace(microsecond=0).isoformat()


def _ids(rows: list[dict]) -> list[str]:
    return [r["id"] for r in rows]


def _hidden(store: MemoryStore, mid: str, viewer: str, client_id: str = "fleet") -> None:
    """A row the viewer may not read fails exactly like a missing one."""
    with pytest.raises(ValueError, match="Memory not found"):
        store.history(mid, viewer=viewer, client_id=client_id)


def _remember(store: MemoryStore, text: str, bot: str, where: WriteScope | None = None, **kw) -> str:
    return store.remember_detailed(text, "fact", bot, write_scope=where, **kw)["id"]


def _project_policy(client_id: str, bot: str, projects: set[str] | None) -> ClientPolicy:
    return ClientPolicy(
        client_id=client_id, allowed_bots=frozenset({bot}), owner_words=False,
        sensitivity_read=frozenset(), write=True, tools_denied=frozenset(),
        projects=None if projects is None else frozenset(projects),
    )


# ------------------------------------------------------------------ writing a scope


def test_write_scope_from_arguments() -> None:
    assert resolve_write_scope(None, project=None, session=None, ttl_hours=None) == WriteScope()
    assert resolve_write_scope(None, project="garden", session=None, ttl_hours=None) == WriteScope(
        "project", "garden"
    )
    assert resolve_write_scope("private", project=None, session=None, ttl_hours=None).scope == "private"
    session = resolve_write_scope("session", project=None, session="run-1", ttl_hours=None)
    assert session.scope == "session" and session.key == "run-1" and session.expires_at
    with pytest.raises(ScopeError, match="needs the session argument"):
        resolve_write_scope("session", project=None, session=None, ttl_hours=None)
    with pytest.raises(ScopeError, match="needs the project argument"):
        resolve_write_scope("team", project=None, session=None, ttl_hours=None)
    with pytest.raises(ScopeError, match="Unknown scope"):
        resolve_write_scope("bogus", project=None, session=None, ttl_hours=None)
    with pytest.raises(ScopeError, match="ttl_hours"):
        resolve_write_scope(None, project=None, session=None, ttl_hours=0)
    with pytest.raises(ScopeError, match="takes no project"):
        WriteScope("shared", "garden")


def test_every_existing_row_is_shared_and_never_expires(store: MemoryStore) -> None:
    mid = store.remember("The ladder is in the garage", "fact", "pike")
    row = store._conn.execute("SELECT scope, scope_key, expires_at FROM memories WHERE id = ?", (mid,)).fetchone()
    assert tuple(row) == ("shared", None, None)
    item = store.recall("ladder", viewer="otto")[0]
    assert item["scope"] == "shared" and "expires_at" not in item and "project" not in item


def test_without_scoped_rows_reads_run_the_old_sql(store: MemoryStore) -> None:
    """The scope gate is left out until a row needs it, so an install that never uses scopes
    reads exactly as before."""
    store.remember("The ladder is in the garage", "fact", "pike")
    before = store._visible_clause("otto", "fleet")
    assert "scope" not in before[0] and "expires_at" not in before[0]
    _remember(store, "Pike's scratch note", "pike", PRIVATE)
    after = store._visible_clause("otto", "fleet")
    assert "scope" in after[0] and "expires_at" in after[0]


# ------------------------------------------------------------------ private


def test_private_rows_are_for_their_writer_and_the_owner(store: MemoryStore) -> None:
    shared = store.remember("The ladder is in the garage", "fact", "pike")
    mine = _remember(store, "Pike keeps a spare ladder key", "pike", PRIVATE)
    assert set(_ids(store.recall("ladder", viewer="pike"))) == {shared, mine}
    assert _ids(store.recall("ladder", viewer="otto")) == [shared]
    assert _ids(store.recall("ladder")) == [shared]
    assert set(_ids(store.recall("ladder", viewer="robin"))) == {shared, mine}
    # Lookups by id hold the same line.
    assert store.history(mine, viewer="pike")
    _hidden(store, mine, "otto")
    with pytest.raises(ValueError, match="Memory not found"):
        store.forget(mine, "not needed", "otto")
    with pytest.raises(ValueError, match="Memory not found"):
        store.supersede(mine, "Otto's version", "otto")


def test_a_privileged_bot_does_not_read_another_bots_private_rows(store: MemoryStore) -> None:
    """Privilege is about sensitivity classes; private is about who a note is for."""
    mine = _remember(store, "Pike keeps a spare ladder key", "pike", PRIVATE)
    assert mine not in _ids(store.recall("ladder", viewer="juno"))
    _hidden(store, mine, "juno")


def test_private_scope_does_not_lower_sensitivity(store: MemoryStore) -> None:
    store.remember_detailed(
        "Pike's dentist visit notes", "fact", "pike", sensitivity="medical", write_scope=PRIVATE
    )
    assert _ids(store.recall("dentist", viewer="pike"))
    assert _ids(store.recall("dentist", viewer="robin"))
    assert not _ids(store.recall("dentist", viewer="otto"))


# ------------------------------------------------------------------ project


def test_project_rows_are_listed_only_in_their_project(store: MemoryStore) -> None:
    shared = store.remember("Water the tomatoes every morning", "fact", "pike")
    garden = _remember(store, "Water the tomato seedlings twice", "pike", WriteScope("project", "garden"))
    other = _remember(store, "Water the tomato plants in the lab", "otto", WriteScope("project", "lab"))
    assert _ids(store.recall("tomato", viewer="bram")) == [shared]
    with call_scope(project="garden"):
        assert set(_ids(store.recall("tomato", viewer="bram"))) == {shared, garden}
    with call_scope(project="lab"):
        assert set(_ids(store.recall("tomato", viewer="bram"))) == {shared, other}
    # A lookup by id needs no project: the id shows the caller already found it.
    assert store.history(garden, viewer="bram")


def test_a_token_limited_to_projects_never_reads_another(store: MemoryStore) -> None:
    lab = _remember(store, "The lab door code is on the board", "otto", WriteScope("project", "lab"))
    install_policies({"fleet": FLEET_DEFAULT, "gardener": _project_policy("gardener", "bram", {"garden"})})
    try:
        with call_scope(project="lab"):
            assert _ids(store.recall("lab door", viewer="bram", client_id="gardener")) == []
        _hidden(store, lab, "bram", client_id="gardener")
        with pytest.raises(ScopeError, match="may not write to project 'lab'"):
            _remember(store, "A lab note", "bram", WriteScope("project", "lab"), client_id="gardener")
    finally:
        install_policies({"fleet": FLEET_DEFAULT})


# ------------------------------------------------------------------ session and expiry


def test_session_rows_are_one_agents_and_only_in_that_session(store: MemoryStore) -> None:
    run = _remember(store, "Draft reply is in the outbox", "pike", WriteScope("session", "run-1", _ago(-2)))
    assert _ids(store.recall("draft reply", viewer="pike")) == []
    with call_scope(session="run-1"):
        assert _ids(store.recall("draft reply", viewer="pike")) == [run]
        assert _ids(store.recall("draft reply", viewer="otto")) == []
    with call_scope(session="run-2"):
        assert _ids(store.recall("draft reply", viewer="pike")) == []
    assert store.history(run, viewer="pike")
    _hidden(store, run, "otto")


def test_expired_rows_are_hidden_at_once_and_forgotten_by_upkeep(store: MemoryStore) -> None:
    old = _remember(store, "Draft reply is in the outbox", "pike", WriteScope("session", "run-1", _ago(1)))
    live = _remember(store, "The kettle is descaled", "pike", WriteScope("shared", None, _ago(-5)))
    with call_scope(session="run-1"):
        assert _ids(store.recall("draft reply", viewer="pike")) == []
    _hidden(store, old, "pike")
    assert _ids(store.recall("kettle", viewer="otto")) == [live]
    out = run_upkeep(store)
    assert out["expired"] == {"forgotten": 1}
    row = store._conn.execute("SELECT forgotten_at, forget_reason FROM memories WHERE id = ?", (old,)).fetchone()
    assert row["forgotten_at"] and row["forget_reason"] == "expired"
    assert store._conn.execute("SELECT forgotten_at FROM memories WHERE id = ?", (live,)).fetchone()[0] is None


# ------------------------------------------------------------------ duplicates and supersede


def test_a_duplicate_is_only_one_in_the_same_scope(store: MemoryStore) -> None:
    text = "The spare key is under the blue pot"
    shared = store.remember(text, "fact", "pike")
    mine = _remember(store, text, "pike", PRIVATE)
    assert mine != shared
    assert _remember(store, text, "pike", PRIVATE) == mine
    theirs = _remember(store, text, "otto", PRIVATE)
    assert theirs not in (mine, shared)
    garden = _remember(store, text, "pike", WriteScope("project", "garden"))
    assert garden not in (mine, shared)
    assert _remember(store, text, "otto", WriteScope("project", "garden")) == garden


def test_supersede_keeps_the_scope(store: MemoryStore) -> None:
    old = _remember(store, "Seedlings go out in May", "pike", WriteScope("project", "garden"))
    out = store.supersede_detailed(old, "Seedlings go out in June", "pike")
    assert (out["scope"], out["expires_at"]) == ("project", None)
    row = store._conn.execute("SELECT scope, scope_key FROM memories WHERE id = ?", (out["id"],)).fetchone()
    assert tuple(row) == ("project", "garden")


def test_responses_carry_the_scope(store: MemoryStore) -> None:
    new = store.remember_detailed("Seedlings go out in May", "fact", "pike", write_scope=PRIVATE)
    dup = store.remember_detailed("Seedlings go out in May", "fact", "pike", write_scope=PRIVATE)
    assert new["scope"] == dup["scope"] == "private" and dup["duplicate"]
    assert set(new) == set(dup)


# ------------------------------------------------------------------ jobs that every agent sees


def test_ingest_stores_a_shared_row_beside_a_private_one(store: MemoryStore) -> None:
    text = "The router password hint is on the fridge"
    mine = _remember(store, text, "pike", PRIVATE)
    res = store.ingest([{"content": text, "source_ref": "file:notes.md"}], default_bot="pike")
    stored = res["results"][0]
    assert stored["outcome"] == "imported" and stored["id"] != mine


def test_shared_only_jobs_skip_scoped_and_expiring_rows(store: MemoryStore) -> None:
    keep = store.remember("Shared fact about the shed", "fact", "pike")
    _remember(store, "Private fact about the shed", "pike", PRIVATE)
    _remember(store, "Expiring fact about the shed", "pike", WriteScope("shared", None, _ago(-3)))
    rows = store._conn.execute(f"SELECT m.id FROM memories m WHERE 1{shared_only_sql('m')}").fetchall()
    assert [r[0] for r in rows] == [keep]


# ------------------------------------------------------------------ migration 10


def test_migration_10_round_trip(tmp_data: Path, disabled_embeddings: EmbeddingService) -> None:
    db = tmp_data / "rt10.db"
    store = MemoryStore(db, disabled_embeddings)
    try:
        conn = store._conn
        shared = store.remember("The ladder is in the garage", "fact", "pike")
        rollback_migration(conn, 12)
        rollback_migration(conn, 11)
        rollback_migration(conn, 10)
        v9_schema = sorted(r[0] for r in conn.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL"))
        migrations.apply_migrations(conn, db)
        assert applied_versions(conn)[-1] == 12
        mine = _remember(store, "Pike keeps a spare ladder key", "pike", PRIVATE)
        rollback_migration(conn, 12)
        rollback_migration(conn, 11)
        rollback_migration(conn, 10)
        assert applied_versions(conn)[-1] == 9
        assert sorted(r[0] for r in conn.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")) == v9_schema
        rows = {r["id"]: r for r in conn.execute("SELECT id, forgotten_at, forget_reason FROM memories")}
        # Nothing private is left readable by code that has no scopes.
        assert rows[shared]["forgotten_at"] is None
        assert rows[mine]["forgotten_at"] and "scopes" in rows[mine]["forget_reason"]
    finally:
        store.close()


# ------------------------------------------------------------------ policies and tokens


def test_policy_projects_key() -> None:
    base = {"allowed_bots": ["pike"]}
    assert _parse_policy_body("pike", base).projects is None
    policy = _parse_policy_body("pike", {**base, "projects": ["Garden"]})
    assert policy.projects == frozenset({"garden"}) and policy.default_project == "garden"
    assert _parse_policy_body("pike", {**base, "projects": []}).projects == frozenset()
    with pytest.raises(ValueError, match="Invalid projects entry"):
        _parse_policy_body("pike", {**base, "projects": ["no spaces"]})


def test_token_issue_writes_projects(tmp_path: Path) -> None:
    out = issue_token("pike", tokens_dir=tmp_path / "tokens", projects=["garden", "lab"])
    data = json.loads(Path(out["policy_file"]).read_text())
    assert data["projects"] == ["garden", "lab"]
    assert load_policy_json(Path(out["policy_file"]), "pike").projects == frozenset({"garden", "lab"})
    plain = issue_token("otto", tokens_dir=tmp_path / "tokens")
    assert "projects" not in json.loads(Path(plain["policy_file"]).read_text())
    with pytest.raises(TokenError, match="Invalid project"):
        issue_token("bram", tokens_dir=tmp_path / "tokens", projects=["Not OK"])


def test_session_ttl_setting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("RECALLKEEPER_SESSION_TTL_HOURS", raising=False)
    assert load_settings().session_ttl_hours == 24.0
    monkeypatch.setenv("RECALLKEEPER_SESSION_TTL_HOURS", "6")
    assert load_settings().session_ttl_hours == 6.0
    monkeypatch.setenv("RECALLKEEPER_SESSION_TTL_HOURS", "soon")
    settings = load_settings()  # other commands still run
    with pytest.raises(ScopeError, match="RECALLKEEPER_SESSION_TTL_HOURS"):
        _ = settings.session_ttl_hours


# ------------------------------------------------------------------ through the tools


@pytest.fixture
def mcp(store: MemoryStore, tmp_data: Path):
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47994,
        max_content_bytes=65536, rate_limit_per_minute=1000, session_ttl="2",
    )
    return create_mcp_server(settings, store, stdio=True)


async def _call(mcp, policy: ClientPolicy, name: str, args: dict) -> dict:
    with policy_test_override(policy):
        res = await mcp.call_tool(name, args)
    return res[1] if isinstance(res, tuple) else res


async def test_tools_write_and_read_a_project(mcp, store: MemoryStore) -> None:
    fleet = FLEET_DEFAULT
    out = await _call(mcp, fleet, "remember", {
        "content": "Seedlings go out in May", "kind": "fact", "source_bot": "pike", "project": "garden",
    })
    assert out["scope"] == "project" and out["expires_at"] == ""
    plain = await _call(mcp, fleet, "recall", {"query": "seedlings", "as_bot": "otto"})
    assert plain["results"] == []
    found = await _call(mcp, fleet, "recall", {"query": "seedlings", "as_bot": "otto", "project": "garden"})
    assert [r["id"] for r in found["results"]] == [out["id"]]
    assert found["results"][0]["project"] == "garden"
    answer = await _call(mcp, fleet, "ask", {"question": "When do seedlings go out?", "project": "garden"})
    assert answer["answer"] is not None
    brief = await _call(mcp, fleet, "brief", {"project": "garden"})
    assert "Seedlings" in json.dumps(brief["recent"])


async def test_tools_session_memory_expires_by_the_setting(mcp, store: MemoryStore) -> None:
    out = await _call(mcp, FLEET_DEFAULT, "remember", {
        "content": "Draft reply is in the outbox", "kind": "note", "source_bot": "pike",
        "scope": "session", "session": "run-7",
    })
    expires = datetime.fromisoformat(out["expires_at"])
    assert timedelta(hours=1.9) < expires - datetime.now(timezone.utc) <= timedelta(hours=2)
    found = await _call(mcp, FLEET_DEFAULT, "recall", {"query": "draft", "as_bot": "pike", "session": "run-7"})
    assert [r["id"] for r in found["results"]] == [out["id"]]
    with pytest.raises(Exception, match="needs the session argument"):
        await _call(mcp, FLEET_DEFAULT, "remember", {
            "content": "A session note", "kind": "note", "source_bot": "pike", "scope": "session",
        })


async def test_tools_enforce_a_tokens_projects(mcp, store: MemoryStore) -> None:
    gardener = _project_policy("gardener", "bram", {"garden"})
    install_policies({"fleet": FLEET_DEFAULT, "gardener": gardener})
    try:
        with pytest.raises(Exception, match="may not use project 'lab'"):
            await _call(mcp, gardener, "recall", {"query": "x", "project": "lab"})
        # One allowed project: the token works in it without naming it.
        out = await _call(mcp, gardener, "remember", {
            "content": "Compost turns every week", "kind": "fact", "source_bot": "bram",
            "scope": "project",
        })
        assert out["scope"] == "project"
        found = await _call(mcp, gardener, "recall", {"query": "compost"})
        assert [r["id"] for r in found["results"]] == [out["id"]]
        # Fleet sees it only in the garden.
        assert (await _call(mcp, FLEET_DEFAULT, "recall", {"query": "compost"}))["results"] == []
    finally:
        install_policies({"fleet": FLEET_DEFAULT})


async def test_a_per_agent_token_cannot_claim_another_agent(mcp, store: MemoryStore) -> None:
    """Identity is the token's: a per-agent token cannot write or read as someone else, so
    private rows written through one are really that agent's."""
    pike = dataclasses.replace(_project_policy("pike", "pike", None))
    install_policies({"fleet": FLEET_DEFAULT, "pike": pike})
    try:
        mine = await _call(mcp, pike, "remember", {
            "content": "Pike keeps a spare ladder key", "kind": "fact", "source_bot": "pike",
            "scope": "private",
        })
        with pytest.raises(Exception, match="may not use as_bot"):
            await _call(mcp, pike, "recall", {"query": "ladder", "as_bot": "otto"})
        with pytest.raises(Exception, match="may not use source_bot"):
            await _call(mcp, pike, "remember", {
                "content": "Otto said so", "kind": "fact", "source_bot": "otto", "scope": "private",
            })
        found = await _call(mcp, pike, "recall", {"query": "ladder"})
        assert [r["id"] for r in found["results"]] == [mine["id"]]
    finally:
        install_policies({"fleet": FLEET_DEFAULT})


def test_a_v9_file_opens_with_every_row_shared(tmp_data: Path, disabled_embeddings: EmbeddingService) -> None:
    db = tmp_data / "v9.db"
    store = MemoryStore(db, disabled_embeddings)
    ids = [store.remember(f"Fact number {n} about the shed", "fact", "pike") for n in range(3)]
    rollback_migration(store._conn, 12)
    rollback_migration(store._conn, 11)
    rollback_migration(store._conn, 10)
    store.close()
    conn = sqlite3.connect(db)
    assert "scope" not in {r[1] for r in conn.execute("PRAGMA table_info(memories)")}
    conn.close()
    reopened = MemoryStore(db, disabled_embeddings)
    try:
        assert applied_versions(reopened._conn)[-1] == 12
        assert set(_ids(reopened.recall("shed", viewer="otto"))) == set(ids)
    finally:
        reopened.close()


# ------------------------------------------------------------------ project bubble (eligibility, freshness)


_BUBBLE_TOPIC = "restore test"
_OWNER_RULE = "Do not ship the garden release until the restore test passes."
_GARDEN_HOSE = "The garden restore test uses the spare hose on the north bed."
_GARDEN_NEXT = "Garden next step is to run the restore test before watering."
_PRIVATE_NOTE = "Pike's garden restore test scratch note is under the blue pot."
_SESSION_NOTE = "Draft garden restore test reply is in the outbox."
_LAB_VACUUM = "The lab restore test uses the spare vacuum on the south bench."
_MEDICAL_NOTE = "Garden volunteer dentist visit notes for the restore test."
_ID_NOTE = "Garden volunteer account number for the restore test."
_HIDDEN_TEXTS = (_PRIVATE_NOTE, _SESSION_NOTE, _LAB_VACUUM, _MEDICAL_NOTE, _ID_NOTE)
_RESTRICTED = _project_policy("restricted", "claude-code", None)
# created_at values in a fixed past so a host clock before late 2026 does not rewrite them.
_T = tuple(f"2020-06-01T{h:02d}:00:00+00:00" for h in range(12, 20))


def _bow() -> BowEmbeddings:
    return BowEmbeddings(model_name="bow", enabled=True, _model=None)


def _bubble(store: MemoryStore, **kw) -> dict:
    defaults = dict(project="garden", topic=_BUBBLE_TOPIC, viewer="otto", client_id="fleet")
    return inv.bubble_view(store, **(defaults | kw))


def _texts(view: dict) -> list[str]:
    return [item["text"] for item in [*view.get("core", []), *view.get("details", [])]]


def _write_row(store: MemoryStore, text: str, bot: str, kind: str = "fact",
               where: WriteScope | None = None, **kw) -> str:
    return store.remember_detailed(text, kind, bot, write_scope=where, **kw)["id"]


def _id_of(store: MemoryStore, text: str) -> str:
    return store._conn.execute("SELECT id FROM memories WHERE content = ?", (text,)).fetchone()[0]


def _seed_visible(store: MemoryStore) -> None:
    garden = WriteScope("project", "garden")
    _write_row(
        store, _OWNER_RULE, "the-curator", "rule", provenance="owner_words",
        source_ref="chat:garden-1", created_at=_T[0], tags=["global"],
    )
    _write_row(store, _GARDEN_HOSE, "pike", where=garden, created_at=_T[1])
    _write_row(store, _GARDEN_NEXT, "pike", where=garden, created_at=_T[2])


def _seed_hidden(store: MemoryStore) -> None:
    garden = WriteScope("project", "garden")
    _write_row(store, _PRIVATE_NOTE, "pike", where=PRIVATE, created_at=_T[3])
    _write_row(
        store, _SESSION_NOTE, "pike",
        where=WriteScope("session", "run-1", _ago(-24)), created_at=_T[4],
    )
    _write_row(store, _LAB_VACUUM, "otto", where=WriteScope("project", "lab"), created_at=_T[5])
    _write_row(store, _MEDICAL_NOTE, "juno", where=garden, sensitivity="medical", created_at=_T[6])
    _write_row(store, _ID_NOTE, "juno", where=garden, sensitivity="id", created_at=_T[7])


def _assert_eligible_garden(view: dict) -> None:
    inv.assert_bubble_shape(view)
    texts = _texts(view)
    assert view["status"] == "ok"
    assert {_OWNER_RULE, _GARDEN_HOSE, _GARDEN_NEXT} <= set(texts)
    assert not set(_HIDDEN_TEXTS) & set(texts)


def _freeze_now(monkeypatch: pytest.MonkeyPatch, clock: dict) -> None:
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            n = clock["now"]
            return n if tz is None else n.astimezone(tz)

    monkeypatch.setattr("recallkeeper_mcp.scopes.datetime", FrozenDateTime)
    monkeypatch.setattr("recallkeeper_mcp.store.datetime", FrozenDateTime)


def test_bubble_hidden_rows_do_not_change_order_or_status(tmp_path: Path) -> None:
    """Private, session, other-project and high-sensitivity rows are ineligible before
    ranking, including for the private row's writer and a restricted token."""
    emb = _bow()
    full, plain = MemoryStore(tmp_path / "full.db", emb), MemoryStore(tmp_path / "plain.db", emb)
    install_policies({"fleet": FLEET_DEFAULT, "restricted": _RESTRICTED})
    try:
        with inv.stable_ids(full):
            _seed_visible(full)
            _seed_hidden(full)
        with inv.stable_ids(plain):
            _seed_visible(plain)
        for viewer, client_id in (
            ("pike", "fleet"),
            ("juno", "fleet"),
            ("claude-code", "restricted"),
        ):
            view = inv.assert_bubble_invariant(
                full, plain, project="garden", topic=_BUBBLE_TOPIC,
                viewer=viewer, client_id=client_id,
            )
            _assert_eligible_garden(view)
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        full.close()
        plain.close()


def test_bubble_recomputes_after_expiry_without_a_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": datetime(2020, 6, 15, 12, 0, tzinfo=timezone.utc)}
    _freeze_now(monkeypatch, clock)
    store = MemoryStore(tmp_path / "exp.db", _bow())
    mulch = "Garden mulch restore test expires after the frost."
    try:
        with inv.stable_ids(store):
            _seed_visible(store)
            _write_row(
                store, mulch, "pike",
                where=WriteScope("project", "garden", (clock["now"] + timedelta(hours=2)).isoformat()),
                created_at=_T[3],
            )
        live = _bubble(store)
        _assert_eligible_garden(live)
        assert mulch in _texts(live)
        clock["now"] = clock["now"] + timedelta(hours=3)
        stale = _bubble(store)
        _assert_eligible_garden(stale)
        assert mulch not in _texts(stale)
    finally:
        store.close()


def test_bubble_hidden_foreign_applies_to_rows_do_not_change_output_or_cursor(tmp_path: Path) -> None:
    """Foreign rows tagged applies-to-garden that are private, medical, or in an
    unpermitted project must leave a restricted caller's bubble and cursor identical."""
    emb = _bow()
    full, plain = MemoryStore(tmp_path / "full-ov.db", emb), MemoryStore(tmp_path / "plain-ov.db", emb)
    narrow = _project_policy("narrow", "claude-code", frozenset({"garden"}))
    install_policies({"fleet": FLEET_DEFAULT, "restricted": _RESTRICTED, "narrow": narrow})
    lab = WriteScope("project", "lab")
    try:
        with inv.stable_ids(full):
            _seed_visible(full)
            _write_row(
                full, "Lab normal cross-project note for garden", "pike",
                where=lab, tags=["applies-to-garden"], created_at=_T[3],
            )
            _write_row(
                full, "Lab medical cross-project note for garden", "juno",
                where=lab, sensitivity="medical", tags=["applies-to-garden"], created_at=_T[4],
            )
            _write_row(
                full, "Lab private cross-project note", "pike",
                where=PRIVATE, tags=["applies-to-garden"], created_at=_T[5],
            )
        with inv.stable_ids(plain):
            _seed_visible(plain)
        # Unpermitted project client: sees neither normal nor sensitive lab rows.
        narrow_view = inv.assert_bubble_invariant(
            full, plain, project="garden", topic=_BUBBLE_TOPIC,
            viewer="claude-code", client_id="narrow",
        )
        assert narrow_view["cursor"] and len(narrow_view["cursor"]) == 16
        assert all("Lab " not in t for t in _texts(narrow_view))
        # Permitted-all-projects restricted client: sees normal lab row, never medical/private.
        restricted_view = _bubble(full, viewer="claude-code", client_id="restricted")
        texts = _texts(restricted_view)
        assert "Lab normal cross-project note for garden" in texts
        assert all("medical cross-project" not in t and "private cross-project" not in t for t in texts)
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        full.close()
        plain.close()


def test_bubble_recomputes_after_supersede_and_forget(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "chg.db", _bow())
    barrel = "The garden restore test uses the spare barrel on the east bed."
    try:
        with inv.stable_ids(store):
            _seed_visible(store)
        _assert_eligible_garden(_bubble(store))
        new_id = store.supersede(_id_of(store, _GARDEN_HOSE), barrel, "pike")
        after_sup = _bubble(store)
        inv.assert_bubble_shape(after_sup)
        texts = _texts(after_sup)
        assert _GARDEN_HOSE not in texts and barrel in texts
        store.forget(new_id, "retired", "pike")
        after_fg = _bubble(store)
        inv.assert_bubble_shape(after_fg)
        texts = _texts(after_fg)
        assert barrel not in texts and _GARDEN_HOSE not in texts
        assert _OWNER_RULE in texts and _GARDEN_NEXT in texts
    finally:
        store.close()


def test_bubble_second_connection_commit_and_restart(tmp_path: Path) -> None:
    emb = _bow()
    path = tmp_path / "pair.db"
    extra = "Garden restore test also checks the spare nozzle."
    writer, reader = MemoryStore(path, emb), MemoryStore(path, emb)
    try:
        with inv.stable_ids(writer):
            _seed_visible(writer)
        _assert_eligible_garden(_bubble(reader))
        with inv.stable_ids(writer):
            _write_row(writer, extra, "pike", where=WriteScope("project", "garden"), created_at=_T[3])
        assert extra in _texts(_bubble(reader))
    finally:
        writer.close()
        reader.close()
    restarted = MemoryStore(path, emb)
    try:
        again = _bubble(restarted)
        _assert_eligible_garden(again)
        assert extra in _texts(again)
    finally:
        restarted.close()


def test_bubble_write_mid_read_is_coherent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A forget on another connection after ranking cannot splice into this load."""
    emb = _bow()
    path = tmp_path / "mid.db"
    reader, writer = MemoryStore(path, emb), MemoryStore(path, emb)
    try:
        with inv.stable_ids(writer):
            _seed_visible(writer)
        hose_id = _id_of(writer, _GARDEN_HOSE)
        orig = reader._keyword_ranked

        def ranked_then_forget(*args, **kwargs):
            ranked = orig(*args, **kwargs)
            if not forgotten:
                forgotten.append(True)
                writer.forget(hose_id, "retired", "pike")
            return ranked

        forgotten: list[bool] = []
        monkeypatch.setattr(reader, "_keyword_ranked", ranked_then_forget)
        during = _bubble(reader)
        assert forgotten and _GARDEN_HOSE in _texts(during)
        assert _GARDEN_HOSE not in _texts(_bubble(reader))
    finally:
        reader.close()
        writer.close()


def test_bubble_policy_narrowing_and_denied_tools(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "pol.db", _bow())
    install_policies({
        "fleet": FLEET_DEFAULT,
        "gardener": _project_policy("gardener", "bram", {"garden", "lab"}),
    })
    try:
        with inv.stable_ids(store):
            _seed_visible(store)
            _seed_hidden(store)
        lab = _bubble(store, project="lab", viewer="bram", client_id="gardener")
        inv.assert_bubble_shape(lab)
        assert _LAB_VACUUM in _texts(lab) and _GARDEN_HOSE not in _texts(lab)

        install_policies({
            "fleet": FLEET_DEFAULT,
            "gardener": _project_policy("gardener", "bram", {"garden"}),
        })
        with pytest.raises(ValueError, match="may not use project"):
            store.bubble(
                project="lab", topic=_BUBBLE_TOPIC, budget=2000,
                viewer="bram", client_id="gardener",
            )
        _assert_eligible_garden(_bubble(store, viewer="bram", client_id="gardener"))

        no_recall = _bubble(store, denied=frozenset({"recall"}))
        assert no_recall["status"] == "partial" and no_recall["details"] == []
        assert _OWNER_RULE in _texts(no_recall)
        denied = _bubble(store, denied=frozenset({"brief"}))
        assert denied["status"] == "unavailable" and _texts(denied) == []
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        store.close()
