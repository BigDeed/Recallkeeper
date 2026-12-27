"""Every MCP tool honors the calling token's policy.

Tools are called through the FastMCP object, inside policy_test_override, so the same path a
real request takes (begin_tool, then the store with the caller's client id) is exercised.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, KNOWN_TOOLS, ClientPolicy, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.policy_enforcement import (
    MUTATOR_TOOLS,
    policy_test_override,
    strip_owner_words_if_needed,
)
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore

MAX_BYTES = 2048


def _policy(client_id: str, **changes) -> ClientPolicy:
    return dataclasses.replace(FLEET_DEFAULT, client_id=client_id, **changes)


READ_ONLY = _policy("ro", write=False, owner_words=False)
NO_OWNER_WORDS = _policy("noownerwords", owner_words=False, sensitivity_read=frozenset())
WITH_OWNER_WORDS = _policy("withownerwords", owner_words=True, sensitivity_read=frozenset())
RESTRICTED = _policy(
    "restricted",
    allowed_bots=frozenset({"claude-code"}),
    owner_words=False,
    sensitivity_read=frozenset(),
)
POLICIES = {p.client_id: p for p in (FLEET_DEFAULT, READ_ONLY, NO_OWNER_WORDS, WITH_OWNER_WORDS, RESTRICTED)}

# Valid arguments for every tool. A new tool without an entry fails test_args_cover_every_tool.
ARGS: dict[str, dict] = {
    "remember": {"content": "Amos likes mild spice", "kind": "fact", "source_bot": "juno"},
    "recall": {"query": "spice"},
    "decisions": {},
    "supersede": {"old_id": "missing", "new_content": "Amos likes spice", "source_bot": "juno"},
    "forget": {"id": "missing", "reason": "wrong", "source_bot": "juno"},
    "history": {"id": "missing"},
    "about": {"entity": "Amos"},
    "entities": {},
    "add_entity": {"name": "Amos", "type": "person"},
    "update_entity": {"entity": "Amos", "description": "A person", "dry_run": True},
    "timeline": {},
    "ingest": {
        "items": [{"content": "Journal line one", "source_ref": "j:1"}],
        "source_bot": "juno",
        "dry_run": False,
    },
    "run_audit": {},
    "review_queue": {},
    "resolve_review": {"id": 1, "resolution": "dismissed", "resolved_by": "juno"},
    "set_sensitivity": {"id": "missing", "sensitivity": "normal", "as_bot": "juno"},
    "bots": {},
    "stats": {},
    "review_cards": {},
    "answer_card": {"card_id": "cnothing", "choice": "keep_all", "answered_by": "juno"},
    "ask": {"question": "spice"},
    "brief": {},
    "bubble": {"project": "garden", "topic": "seedlings"},
    "receipts": {},
    "undo": {"receipt_id": "0000000000000000"},
    "feedback": {"rating": "right", "about": "ask"},
}
READ_TOOLS = [
    "recall", "decisions", "entities", "timeline", "review_queue", "review_cards", "bots", "stats",
    "ask", "brief", "bubble", "receipts",
]


@pytest.fixture
def mcp(store: MemoryStore, tmp_data: Path):
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47997,
        max_content_bytes=MAX_BYTES, rate_limit_per_minute=1000,
    )
    server = create_mcp_server(settings, store)
    install_policies(POLICIES)  # after create_mcp_server, which installs the token policies
    return server


async def call(mcp, policy: ClientPolicy, name: str, args: dict) -> dict:
    with policy_test_override(policy):
        res = await mcp.call_tool(name, args)
    return res[1] if isinstance(res, tuple) else res


def _stored(store: MemoryStore, memory_id: str) -> dict:
    return dict(store._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone())


# ------------------------------------------------------------------ tool inventory


async def test_tool_names_match_known_tools(mcp) -> None:
    names = {tool.name for tool in await mcp.list_tools()}
    assert names == set(KNOWN_TOOLS)
    assert MUTATOR_TOOLS <= names


async def test_args_cover_every_tool(mcp) -> None:
    for tool in await mcp.list_tools():
        assert tool.name in ARGS, f"add valid arguments for new tool {tool.name!r} to ARGS"
    assert set(ARGS) == set(KNOWN_TOOLS)


# ------------------------------------------------------------------ write and deny gates


@pytest.mark.parametrize("tool", sorted(MUTATOR_TOOLS))
async def test_read_only_policy_blocks_mutator(mcp, tool: str) -> None:
    with pytest.raises(Exception, match="read-only"):
        await call(mcp, READ_ONLY, tool, ARGS[tool])


async def test_read_only_blocks_update_entity_dry_run_and_real_ingest(mcp) -> None:
    assert ARGS["update_entity"]["dry_run"] is True
    with pytest.raises(Exception, match="read-only"):
        await call(mcp, READ_ONLY, "update_entity", ARGS["update_entity"])
    assert ARGS["ingest"]["dry_run"] is False
    with pytest.raises(Exception, match="read-only"):
        await call(mcp, READ_ONLY, "ingest", ARGS["ingest"])


@pytest.mark.parametrize("tool", READ_TOOLS)
async def test_read_only_policy_still_reads(mcp, tool: str) -> None:
    out = await call(mcp, READ_ONLY, tool, ARGS[tool])
    assert isinstance(out, dict)


async def test_read_only_policy_may_dry_run_ingest(mcp) -> None:
    out = await call(mcp, READ_ONLY, "ingest", {**ARGS["ingest"], "dry_run": True})
    assert out["dry_run"] is True


@pytest.mark.parametrize("tool", sorted(KNOWN_TOOLS))
async def test_tools_denied_blocks_each_tool(mcp, tool: str) -> None:
    policy = _policy("denier", tools_denied=frozenset({tool}))
    with pytest.raises(Exception, match="may not call"):
        await call(mcp, policy, tool, ARGS[tool])


@pytest.mark.parametrize("tool", sorted(KNOWN_TOOLS))
async def test_no_token_context_raises_for_each_tool(mcp, tool: str) -> None:
    with pytest.raises(Exception, match="No authenticated client"):
        await mcp.call_tool(tool, ARGS[tool])


# ------------------------------------------------------------------ hidden rows


async def _seed_hidden(mcp, store: MemoryStore) -> dict[str, str]:
    med = await call(mcp, FLEET_DEFAULT, "remember", {
        "content": "Remy pediatrician visit is Friday", "kind": "event", "source_bot": "juno",
    })
    idr = await call(mcp, FLEET_DEFAULT, "remember", {
        "content": "Remy passport is in the blue folder", "kind": "fact", "source_bot": "juno",
        "sensitivity": "id",
    })
    dec = await call(mcp, FLEET_DEFAULT, "remember", {
        "content": "Remy medical plan stays with the clinic", "kind": "decision",
        "source_bot": "robin", "provenance": "owner_words", "source_ref": "chat:1",
        "sensitivity": "medical", "subject": "remy",
    })
    norm = await call(mcp, FLEET_DEFAULT, "remember", {
        "content": "Remy likes the park", "kind": "fact", "source_bot": "claude-code",
    })
    assert (_stored(store, med["id"])["sensitivity"], _stored(store, idr["id"])["sensitivity"]) == (
        "medical", "id",
    )
    return {"med": med["id"], "id": idr["id"], "dec": dec["id"], "norm": norm["id"]}


def _text(out) -> str:
    return json.dumps(out, default=str)


async def test_restricted_client_sees_no_medical_or_id_rows(mcp, store: MemoryStore) -> None:
    ids = await _seed_hidden(mcp, store)
    hidden = [ids["med"], ids["id"], ids["dec"]]
    queries = {
        "recall": {"query": "Remy"},
        "decisions": {},
        "history": {"id": ids["med"]},
        "about": {"entity": "Remy"},
        "timeline": {},
    }
    for name, args in queries.items():
        # The fleet token reads hidden rows only when it declares a privileged viewer.
        fleet_text = _text(await call(mcp, FLEET_DEFAULT, name, {**args, "as_bot": "robin"}))
        assert any(h in fleet_text for h in hidden), name
        try:
            seen = _text(await call(mcp, RESTRICTED, name, args))
        except Exception as exc:  # a hidden row fails like a missing row
            assert "not found" in str(exc).lower(), name
            continue
        assert not any(h in seen for h in hidden), name
    assert ids["norm"] in _text(await call(mcp, RESTRICTED, "recall", {"query": "Remy"}))


async def test_restricted_client_counts_exclude_hidden_rows(mcp, store: MemoryStore) -> None:
    await _seed_hidden(mcp, store)

    async def remy_count(policy: ClientPolicy) -> int:
        rows = (await call(mcp, policy, "entities", {}))["entities"]
        return [r for r in rows if r["id"] == "remy"][0]["memories"]

    assert await remy_count(FLEET_DEFAULT) == 4
    assert await remy_count(RESTRICTED) == 1
    fleet_stats = await call(mcp, FLEET_DEFAULT, "stats", {})
    restricted_stats = await call(mcp, RESTRICTED, "stats", {})
    assert sum(fleet_stats["by_bot"].values()) == 4
    assert sum(restricted_stats["by_bot"].values()) == 1
    assert restricted_stats["by_sensitivity"] == {"normal": 1}
    assert sum(store.stats()["by_bot"].values()) == 4


async def test_set_sensitivity_cannot_touch_hidden_rows(mcp, store: MemoryStore) -> None:
    ids = await _seed_hidden(mcp, store)
    policy = _policy("helper", allowed_bots=frozenset({"juno"}), sensitivity_read=frozenset(),
                     owner_words=False)
    install_policies({**POLICIES, "helper": policy})
    with pytest.raises(Exception, match="Memory not found") as hidden:
        await call(mcp, policy, "set_sensitivity",
                   {"id": ids["dec"], "sensitivity": "normal", "as_bot": "juno"})
    with pytest.raises(Exception, match="Memory not found") as missing:
        await call(mcp, policy, "set_sensitivity",
                   {"id": "nosuchid", "sensitivity": "normal", "as_bot": "juno"})
    assert str(hidden.value).replace(ids["dec"], "X") == str(missing.value).replace("nosuchid", "X")
    assert _stored(store, ids["dec"])["sensitivity"] == "medical"


async def test_resolve_review_cannot_touch_hidden_flag(mcp, store: MemoryStore) -> None:
    store.remember("Remy pediatrician paperwork due 2020-01-01", "fact", "quartermaster")
    store.run_audit()
    items = store.review_queue(status="all", include_info=True, viewer="robin")["items"]
    rid = [f for f in items if f["flag_type"] == "stale_dated"][0]["id"]
    policy = _policy("helper", allowed_bots=frozenset({"juno"}), sensitivity_read=frozenset(),
                     owner_words=False)
    install_policies({**POLICIES, "helper": policy})
    with pytest.raises(Exception, match="No such review item"):
        await call(mcp, policy, "resolve_review",
                   {"id": rid, "resolution": "dismissed", "resolved_by": "juno"})
    status = store._conn.execute("SELECT status FROM pending_review WHERE id = ?", (rid,)).fetchone()[0]
    assert status == "pending"


async def test_review_cards_hide_and_answer_card_cannot_touch_hidden_card(mcp, store: MemoryStore) -> None:
    store.remember("Remy pediatrician paperwork due 2020-01-01", "fact", "quartermaster")
    store.run_audit()
    owner_view = await call(mcp, FLEET_DEFAULT, "review_cards", {"as_bot": "robin"})
    card_id = owner_view["cards"][0]["card_id"]
    policy = _policy("helper", allowed_bots=frozenset({"juno"}), sensitivity_read=frozenset(),
                     owner_words=False)
    install_policies({**POLICIES, "helper": policy})
    seen = await call(mcp, policy, "review_cards", {})
    assert seen["cards"] == [] and seen["pending_cards"] == 0
    for cid in (card_id, "cnothing"):
        with pytest.raises(Exception, match="No such card"):
            await call(mcp, policy, "answer_card",
                       {"card_id": cid, "choice": "still_true", "answered_by": "juno"})
    statuses = {r[0] for r in store._conn.execute("SELECT status FROM pending_review")}
    assert statuses == {"pending"}


# ------------------------------------------------------------------ owner_words


RULE = "Never schedule anything before nine on Mondays"


async def test_remember_without_provenance_downgrades_for_owner_bot(mcp, store: MemoryStore) -> None:
    out = await call(mcp, NO_OWNER_WORDS, "remember", {"content": RULE, "kind": "rule", "source_bot": "robin"})
    row = _stored(store, out["id"])
    assert row["provenance"] == "bot_inferred"
    assert out["kind"] == "note"
    assert row["kind"] != "rule" or row["note"] == 1


async def test_remember_without_provenance_keeps_rule_with_owner_words(mcp, store: MemoryStore) -> None:
    out = await call(mcp, WITH_OWNER_WORDS, "remember", {
        "content": RULE, "kind": "rule", "source_bot": "robin", "source_ref": "chat:9",
    })
    row = _stored(store, out["id"])
    assert row["provenance"] == "owner_words"
    assert out["kind"] == "rule"


async def test_blank_provenance_is_treated_as_omitted(mcp, store: MemoryStore) -> None:
    assert strip_owner_words_if_needed(NO_OWNER_WORDS, "  ") is None
    assert strip_owner_words_if_needed(NO_OWNER_WORDS, "  ", "juno") is None
    assert strip_owner_words_if_needed(NO_OWNER_WORDS, "", "robin") == "bot_inferred"
    out = await call(mcp, NO_OWNER_WORDS, "remember", {
        "content": "Amos likes tea", "kind": "fact", "source_bot": "juno", "provenance": "  ",
    })
    assert _stored(store, out["id"])["provenance"] == "bot_inferred"
    out = await call(mcp, NO_OWNER_WORDS, "remember", {
        "content": RULE, "kind": "rule", "source_bot": "robin", "provenance": "  ",
    })
    assert _stored(store, out["id"])["provenance"] == "bot_inferred"


async def test_supersede_without_provenance_downgrades_for_owner_bot(mcp, store: MemoryStore) -> None:
    old = await call(mcp, FLEET_DEFAULT, "remember", {
        "content": "Old plan for Mondays", "kind": "fact", "source_bot": "robin",
    })
    out = await call(mcp, NO_OWNER_WORDS, "supersede", {
        "old_id": old["id"], "new_content": RULE, "source_bot": "robin", "kind": "rule",
    })
    row = _stored(store, out["id"])
    assert row["provenance"] == "bot_inferred"
    assert out["kind"] != "rule"


async def test_supersede_keeps_rule_with_owner_words(mcp, store: MemoryStore) -> None:
    old = await call(mcp, FLEET_DEFAULT, "remember", {
        "content": "Old plan for Mondays", "kind": "fact", "source_bot": "robin",
    })
    out = await call(mcp, WITH_OWNER_WORDS, "supersede", {
        "old_id": old["id"], "new_content": RULE, "source_bot": "robin", "kind": "rule",
        "source_ref": "chat:9",
    })
    assert _stored(store, out["id"])["provenance"] == "owner_words"
    assert out["kind"] == "rule"


async def test_ingest_without_provenance_stores_bot_inferred_note(mcp, store: MemoryStore) -> None:
    out = await call(mcp, NO_OWNER_WORDS, "ingest", {
        "items": [{"content": RULE, "source_ref": "j:5", "source_bot": "robin", "kind": "rule"}],
    })
    assert out["imported"] == 1
    row = _stored(store, out["results"][0]["id"])
    assert row["provenance"] == "bot_inferred"
    assert row["kind"] != "rule" or row["note"] == 1
    assert out["results"][0]["kind"] == "note"


async def test_ingest_explicit_owner_words_is_downgraded_without_right(mcp, store: MemoryStore) -> None:
    item = {"content": RULE, "source_ref": "j:6", "source_bot": "robin", "kind": "rule",
            "provenance": "owner_words"}
    out = await call(mcp, NO_OWNER_WORDS, "ingest", {"items": [item]})
    assert _stored(store, out["results"][0]["id"])["provenance"] == "bot_inferred"
    item = {**item, "content": RULE + " please", "source_ref": "j:7"}
    out = await call(mcp, WITH_OWNER_WORDS, "ingest", {"items": [item]})
    row = _stored(store, out["results"][0]["id"])
    assert row["provenance"] == "owner_words"
    assert out["results"][0]["kind"] == "rule"


async def test_ingest_uses_batch_bot_when_row_has_none(mcp, store: MemoryStore) -> None:
    out = await call(mcp, NO_OWNER_WORDS, "ingest", {
        "items": [{"content": RULE, "source_ref": "j:8", "kind": "rule"}],
        "source_bot": "robin",
    })
    assert _stored(store, out["results"][0]["id"])["provenance"] == "bot_inferred"


# ------------------------------------------------------------------ content limits


@pytest.mark.parametrize("bad", ["", "   "])
async def test_empty_content_rejected(mcp, bad: str) -> None:
    for name, args in (
        ("remember", {"content": bad, "kind": "fact", "source_bot": "juno"}),
        ("supersede", {"old_id": "x", "new_content": bad, "source_bot": "juno"}),
        ("forget", {"id": "x", "reason": bad, "source_bot": "juno"}),
    ):
        with pytest.raises(Exception, match="must not be empty"):
            await call(mcp, FLEET_DEFAULT, name, args)


async def test_oversize_content_rejected(mcp) -> None:
    big = "a" * (MAX_BYTES + 1)
    for name, args in (
        ("remember", {"content": big, "kind": "fact", "source_bot": "juno"}),
        ("supersede", {"old_id": "x", "new_content": big, "source_bot": "juno"}),
        ("forget", {"id": "x", "reason": big, "source_bot": "juno"}),
    ):
        with pytest.raises(Exception, match="exceeds"):
            await call(mcp, FLEET_DEFAULT, name, args)
    with pytest.raises(Exception, match="exceeds"):
        await call(mcp, FLEET_DEFAULT, "bubble", {"project": "garden", "topic": big})


# ------------------------------------------------------------------ bubble (optional tool)


async def _seed_garden(mcp) -> None:
    await call(mcp, FLEET_DEFAULT, "remember", {
        "content": "Water the tomato seedlings twice a week",
        "kind": "fact", "source_bot": "pike", "project": "garden",
    })
    await call(mcp, FLEET_DEFAULT, "remember", {
        "content": "Never water the seedlings at night",
        "kind": "rule", "source_bot": "robin", "provenance": "owner_words",
        "source_ref": "chat:1", "project": "garden",
    })


def _assert_bubble_shape(out: dict) -> None:
    assert set(out) == {"version", "status", "core", "details", "follow_up", "mode", "cursor"}
    assert out["version"] == 1
    assert out["status"] in {"ok", "partial", "empty", "unavailable"}
    assert out["mode"] in {"full", "unchanged"}
    assert isinstance(out["cursor"], str)
    if out["status"] != "unavailable":
        assert len(out["cursor"]) == 16
    for item in [*out["core"], *out["details"]]:
        assert "id" not in item
        assert {"text", "kind", "source"} <= set(item)


async def test_bubble_returns_eligible_project_evidence(mcp) -> None:
    await _seed_garden(mcp)
    out = await call(mcp, FLEET_DEFAULT, "bubble", {
        "project": "garden", "topic": "tomato seedlings",
    })
    _assert_bubble_shape(out)
    assert out["status"] in {"ok", "partial"}
    blob = json.dumps(out).lower()
    assert "seedling" in blob
    assert out["follow_up"] is None or isinstance(out["follow_up"], str)


async def test_bubble_needs_an_explicit_allowed_project(mcp) -> None:
    gardener = _policy(
        "gardener", allowed_bots=frozenset({"pike"}), owner_words=False,
        write=True, projects=frozenset({"garden"}),
    )
    install_policies({**POLICIES, "gardener": gardener})
    await _seed_garden(mcp)
    with pytest.raises(Exception, match="bubble needs a project"):
        await call(mcp, gardener, "bubble", {"project": "  ", "topic": "seedlings"})
    with pytest.raises(Exception, match="may not use project"):
        await call(mcp, gardener, "bubble", {"project": "lab", "topic": "seedlings"})
    out = await call(mcp, gardener, "bubble", {"project": "garden", "topic": "seedlings"})
    _assert_bubble_shape(out)
    assert out["status"] in {"ok", "partial"}


async def test_bubble_denied_when_brief_is_denied(mcp) -> None:
    policy = _policy("nobrief", tools_denied=frozenset({"brief"}))
    with pytest.raises(Exception, match="may not call tool 'brief'"):
        await call(mcp, policy, "bubble", ARGS["bubble"])


async def test_bubble_read_only_token_still_reads(mcp) -> None:
    await _seed_garden(mcp)
    out = await call(mcp, READ_ONLY, "bubble", {"project": "garden", "topic": "seedlings"})
    _assert_bubble_shape(out)
    assert out["status"] != "unavailable"
