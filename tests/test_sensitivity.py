from __future__ import annotations

import json
from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.migrations import _m7_up, applied_versions, rollback_migration
from recallkeeper_mcp.secrets_guard import SecretFound, check_no_secrets, find_secret
from recallkeeper_mcp.sensitivity import classify, parse_sensitivity
from recallkeeper_mcp.policy_enforcement import policy_test_override
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Iris Medicaid ID is on file", "id"),
        ("Tessa date of birth is in the profile", "id"),
        ("Her passport expires next year", "id"),
        ("Jonah's pediatrician is Meadowlark", "medical"),
        ("Remy has an allergy to peanuts", "medical"),
        ("Remy has allergies to peanuts", "medical"),
        ("Iris had a dental cleaning", "medical"),
        ("Soccer practice moved to Tuesday", "normal"),
        ("Fleet health report ran fine", "normal"),
        ("Bills paid on time", "normal"),
    ],
)
def test_classify(text: str, expected: str) -> None:
    assert classify(text) == expected


def test_classify_reads_subject_and_tags() -> None:
    assert classify("See file", subject="prescription refill") == "medical"
    assert classify("See file", tags=["passport"]) == "id"


def test_parse_sensitivity() -> None:
    assert parse_sensitivity(" Medical ") == "medical"
    with pytest.raises(ValueError, match="Valid"):
        parse_sensitivity("secret")


@pytest.fixture
def seeded(store: MemoryStore) -> dict[str, str]:
    ids = {
        "med": store.remember("Jonah's pediatrician is Meadowlark", "fact", "quartermaster"),
        "id": store.remember("Iris date of birth is in the profile", "fact", "juno"),
        "mine": store.remember("Outlook saw Medicare marketing mail", "fact", "outlook"),
        "plain": store.remember("Jonah likes the red cup", "preference", "juno"),
    }
    return ids


def contents(rows: list[dict]) -> set[str]:
    return {r["id"] for r in rows}


def test_write_classifies_and_warns(store: MemoryStore) -> None:
    out = store.remember_detailed("Jonah has a pediatric appointment", "event", "juno")
    assert out["sensitivity"] == "medical"
    assert any("sensitivity medical" in w for w in out["warnings"])
    plain = store.remember_detailed("Jonah has soccer", "event", "juno")
    assert plain["sensitivity"] == "normal" and plain["warnings"] == []


def test_explicit_sensitivity_can_only_raise(store: MemoryStore) -> None:
    up = store.remember_detailed("Jonah has soccer", "event", "juno", sensitivity="medical")
    assert up["sensitivity"] == "medical"
    row = store._conn.execute("SELECT sensitivity_source FROM memories WHERE id = ?", (up["id"],)).fetchone()
    assert row[0] == "explicit"
    down = store.remember_detailed("Jonah pediatrician visit", "event", "juno", sensitivity="normal")
    assert down["sensitivity"] == "medical"
    assert any("ignored" in w for w in down["warnings"])


def test_recall_default_deny(store: MemoryStore, seeded: dict[str, str]) -> None:
    anon = contents(store.recall("Jonah Iris Outlook", limit=20))
    assert anon == {seeded["plain"]}
    for who in ("juno", "Quartermaster", "recallkeeper", "robin"):
        got = contents(store.recall("Jonah Iris Outlook", limit=20, viewer=who))
        assert {seeded["med"], seeded["id"], seeded["mine"], seeded["plain"]} <= got, who
    amos = contents(store.recall("Jonah Iris Outlook", limit=20, viewer="amos"))
    assert amos == {seeded["plain"]}
    author = contents(store.recall("Outlook Medicare", limit=20, viewer="outlook"))
    assert seeded["mine"] in author and seeded["med"] not in author


def test_unknown_viewer_is_rejected(store: MemoryStore) -> None:
    with pytest.raises(ValueError, match="as_bot.*Valid ids"):
        store.recall("x", viewer="mystery")


def test_decisions_and_history_and_about_and_timeline(store: MemoryStore) -> None:
    rule = store.remember(
        "Never schedule dentist visits on Fridays", "rule", "juno",
        provenance="owner_words", source_ref="chat:1",
    )
    assert store.decisions() == []
    assert contents(store.decisions(viewer="juno")) == {rule}
    assert contents(store.decisions(viewer="amos")) == set()
    with pytest.raises(ValueError, match="not found"):
        store.history(rule)
    assert [h["id"] for h in store.history(rule, viewer="robin")] == [rule]
    med = store.remember("Jonah pediatrician is Meadowlark", "fact", "juno")
    assert store.about("jonah")["counts"]["active"] == 0
    assert store.about("jonah", viewer="juno")["counts"]["active"] == 1
    assert store.timeline("Jonah")["count"] == 0
    assert [e["id"] for e in store.timeline("Jonah", viewer="robin")["events"]] == [med]


def test_history_hides_restricted_versions_only(store: MemoryStore) -> None:
    old = store.remember("Jonah naps at noon", "fact", "juno")
    new = store.supersede(old, "Jonah naps at noon, see his pediatrician note", "juno")
    assert [h["id"] for h in store.history(old)] == [old]
    assert [h["id"] for h in store.history(old, viewer="juno")] == [old, new]


def test_supersede_inherits_restriction(store: MemoryStore) -> None:
    old = store.remember("Jonah pediatrician is Meadowlark", "fact", "juno")
    new = store.supersede(old, "Jonah doctor is now Valley Kids", "juno")
    row = store._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (new,)).fetchone()
    assert row[0] == "medical"
    plain = store.remember("Jonah likes the red cup", "fact", "juno")
    new2 = store.supersede(plain, "Jonah likes the blue cup", "juno")
    assert store._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (new2,)).fetchone()[0] == "normal"


def test_forget_and_supersede_blocked_for_non_viewers(store: MemoryStore, seeded: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="not found"):
        store.forget(seeded["med"], "cleanup", "amos")
    with pytest.raises(ValueError, match="not found"):
        store.supersede(seeded["med"], "changed", "amos")
    store.forget(seeded["mine"], "my own row", "outlook")
    store.forget(seeded["med"], "cleanup", "quartermaster")
    left = contents(store.recall("Jonah Iris", limit=20, viewer="robin"))
    assert seeded["med"] not in left


def test_review_queue_hides_flags_on_restricted_memories(store: MemoryStore) -> None:
    store.remember("Iris pediatrician paperwork due 2020-01-01", "fact", "juno")
    store.run_audit()
    all_flags = store.review_queue(status="all", include_info=True, viewer="robin")
    anon = store.review_queue(status="all", include_info=True)
    assert len(all_flags["items"]) >= 1
    assert anon["items"] == [] and anon["hidden_restricted"] >= 1


def test_set_sensitivity_is_privileged_only(store: MemoryStore, seeded: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="limited to"):
        store.set_sensitivity(seeded["mine"], "normal", "amos")
    with pytest.raises(ValueError, match="limited to"):
        store.set_sensitivity(seeded["mine"], "normal", None)
    out = store.set_sensitivity(seeded["mine"], "normal", "Juno")
    assert out["previous"] == "medical" and out["sensitivity"] == "normal"
    assert seeded["mine"] in contents(store.recall("Outlook Medicare"))
    src = store._conn.execute("SELECT sensitivity_source FROM memories WHERE id = ?", (seeded["mine"],)).fetchone()[0]
    assert src == "manual:juno"
    with pytest.raises(ValueError, match="Valid"):
        store.set_sensitivity(seeded["mine"], "top-secret", "juno")


def test_stats_by_sensitivity(store: MemoryStore, seeded: dict[str, str]) -> None:
    assert store.stats()["by_sensitivity"] == {"id": 1, "medical": 2, "normal": 1}


def test_migration_7_backfill_and_rollback(store: MemoryStore, seeded: dict[str, str]) -> None:
    store.set_sensitivity(seeded["plain"], "id", "robin")
    for version in sorted(applied_versions(store._conn), reverse=True):
        if version < 7:
            break
        rollback_migration(store._conn, version)
    rows = {r["id"]: r["sensitivity"] for r in store._conn.execute("SELECT id, sensitivity FROM memories")}
    assert rows[seeded["med"]] == "normal"  # computed class cleared
    assert rows[seeded["plain"]] == "id"  # manual class kept
    _m7_up(store._conn)
    rows = {r["id"]: r["sensitivity"] for r in store._conn.execute("SELECT id, sensitivity FROM memories")}
    assert rows[seeded["med"]] == "medical" and rows[seeded["plain"]] == "id"


# ------------------------------------------------------------------ secrets

REJECT = [
    "the password is hunter2hunter2",
    "Password: Tr0ub4dor&3",
    "her PIN is 4821",
    "key sk-abcdefghijklmnopqrstuvwxyz123456",
    "token ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    "Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123",
    "card 4111 1111 1111 1111 exp 12/29",
    "SSN 123-45-6789",
    "ssn is 123456789",
    "-----BEGIN RSA PRIVATE KEY-----",
    "connect to https://admin:s3cretpass@example.com/db",
    "api key = a1b2c3d4e5f6g7h8i9j0",
    "AWS AKIAABCDEFGHIJKLMNOP",
]
ALLOW = [
    "the Wi-Fi password is in the password manager",
    "password reset email arrived",
    "Pin 3 on the board is loose",
    "Medicaid ID is 9781653501",
    "cell 478-319-7579",
    "order 1234567890123 shipped",
    "token budget is large",
    "the pin number was never shared",
]


@pytest.mark.parametrize("text", REJECT)
def test_secret_patterns_rejected(text: str) -> None:
    assert find_secret(text) is not None
    with pytest.raises(SecretFound) as exc:
        check_no_secrets(text)
    assert text not in str(exc.value)


@pytest.mark.parametrize("text", ALLOW)
def test_harmless_text_allowed(text: str) -> None:
    assert find_secret(text) is None


def test_write_paths_reject_secrets(store: MemoryStore) -> None:
    with pytest.raises(SecretFound):
        store.remember("the password is hunter2hunter2", "fact", "juno")
    with pytest.raises(SecretFound):
        store.remember("fine text", "fact", "juno", subject="pin is 4821")
    with pytest.raises(SecretFound):
        store.remember("fine text", "fact", "juno", tags=["123-45-6789"])
    ok = store.remember("Jonah likes the red cup", "fact", "juno")
    with pytest.raises(SecretFound):
        store.supersede(ok, "password is hunter2hunter2", "juno")
    assert store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1


def test_ingest_rejects_secrets_per_item(store: MemoryStore) -> None:
    res = store.ingest(
        [
            {"content": "api key = a1b2c3d4e5f6g7h8i9j0", "source_ref": "j:1", "source_bot": "juno"},
            {"content": "Amos likes mild spice", "source_ref": "j:2", "source_bot": "amos"},
        ]
    )
    assert (res["imported"], res["error"]) == (1, 1)
    dry = store.ingest(
        [{"content": "the pin is 4821", "source_ref": "j:3", "source_bot": "juno"}], dry_run=True
    )
    assert dry["error"] == 1


# ------------------------------------------------------------------ MCP surface


@pytest.fixture
def mcp(store: MemoryStore, tmp_data: Path):
    settings = Settings(
        data_dir=tmp_data, token_file=tmp_data / "token", host="127.0.0.1", port=47996,
        max_content_bytes=65536, rate_limit_per_minute=1000,
    )
    return create_mcp_server(settings, store)


async def call(mcp, name: str, args: dict) -> dict:
    with policy_test_override(FLEET_DEFAULT):
        res = await mcp.call_tool(name, args)
    return res[1] if isinstance(res, tuple) else res


async def test_tools_honor_as_bot(mcp) -> None:
    out = await call(
        mcp, "remember",
        {"content": "Remy pediatrician visit is Friday", "kind": "event", "source_bot": "juno"},
    )
    assert out["sensitivity"] == "medical"
    assert all(isinstance(v, str) for v in out.values())
    assert (await call(mcp, "recall", {"query": "pediatrician"}))["results"] == []
    seen = (await call(mcp, "recall", {"query": "pediatrician", "as_bot": "juno"}))["results"]
    assert [r["id"] for r in seen] == [out["id"]]
    assert seen[0]["sensitivity"] == "medical"
    fixed = await call(
        mcp, "set_sensitivity", {"id": out["id"], "sensitivity": "normal", "as_bot": "robin"}
    )
    assert fixed["previous"] == "medical"
    # The text still reads medical, so a new write would classify it again, but the row is fixed.
    assert len((await call(mcp, "recall", {"query": "pediatrician"}))["results"]) == 1


async def test_secret_rejected_over_mcp(mcp) -> None:
    with pytest.raises(Exception, match="secret"):
        await call(mcp, "remember", {"content": "password is hunter2hunter2", "kind": "fact", "source_bot": "juno"})


async def test_tool_descriptions_have_no_em_dashes(mcp) -> None:
    for tool in await mcp.list_tools():
        text = (tool.description or "") + json.dumps(tool.inputSchema)
        assert "\u2014" not in text and "\u2013" not in text, tool.name
