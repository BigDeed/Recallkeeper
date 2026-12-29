"""Regression tests for v0.4.2 search & bubbles Wave 1 fixes (SB-1, SB-2, SB-3)."""

from __future__ import annotations

import dataclasses
from datetime import date

import pytest

from recallkeeper_mcp.ask import build_ask
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.cues import date_range
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import MemoryStore


def _restricted_policy(client_id: str = "bot-a") -> ClientPolicy:
    return dataclasses.replace(
        FLEET_DEFAULT,
        client_id=client_id,
        allowed_bots=frozenset({"otto"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        projects=frozenset({"proj-a"}),
    )


def _seed_hidden_entity(store: MemoryStore) -> None:
    install_policies({"fleet": FLEET_DEFAULT, "bot-a": _restricted_policy("bot-a")})
    store.add_entity(
        "Dr. Secret Oncologist",
        "person",
        aliases=["onco-secret", "dr secret"],
        description="Private doctor",
        viewer="robin",
        client_id="fleet",
    )
    store.remember(
        "Robin sees Dr. Secret Oncologist for biopsy follow-up",
        kind="fact",
        source_bot="robin",
        sensitivity="medical",
        entities=["dr-secret-oncologist"],
        client_id="fleet",
    )
    store.remember(
        "Proj A deployment uses blue-green rollout",
        kind="fact",
        source_bot="otto",
        subject="deploy",
        tags=["goal"],
        write_scope=WriteScope("project", "proj-a"),
        client_id="fleet",
    )
    store.remember(
        "Norda EX7 oil change done",
        kind="fact",
        source_bot="otto",
        entities=["ex7"],
        created_at="2026-05-10T12:00:00+00:00",
        client_id="fleet",
    )


def _same_entity_error(
    hidden: pytest.ExceptionInfo[ValueError],
    hidden_ref: str,
    missing: pytest.ExceptionInfo[ValueError],
    missing_ref: str = "no-such-entity",
) -> bool:
    return str(hidden.value).replace(hidden_ref, "X") == str(missing.value).replace(
        missing_ref, "X"
    )


def test_sb1_recall_ask_rows_in_range_hide_unknown_and_unreadable_entities(
    store: MemoryStore,
) -> None:
    _seed_hidden_entity(store)

    # recall()
    with pytest.raises(ValueError, match="Unknown entity") as hidden_recall:
        store.recall("anything", entity="dr-secret-oncologist", viewer="otto", client_id="bot-a")
    with pytest.raises(ValueError, match="Unknown entity") as missing_recall:
        store.recall("anything", entity="no-such-entity", viewer="otto", client_id="bot-a")
    assert _same_entity_error(hidden_recall, "dr-secret-oncologist", missing_recall)
    assert "dr-secret-oncologist" not in str(missing_recall.value)
    assert "ex7" in str(missing_recall.value)

    # Alias lookup for a hidden entity fails identically too.
    with pytest.raises(ValueError, match="Unknown entity") as alias_recall:
        store.recall("anything", entity="onco-secret", viewer="otto", client_id="bot-a")
    assert _same_entity_error(alias_recall, "onco-secret", missing_recall)

    # ask()
    with pytest.raises(ValueError, match="Unknown entity") as hidden_ask:
        store.ask(
            "What happened?", entity="dr-secret-oncologist", viewer="otto", client_id="bot-a"
        )
    with pytest.raises(ValueError, match="Unknown entity") as missing_ask:
        store.ask("What happened?", entity="no-such-entity", viewer="otto", client_id="bot-a")
    assert _same_entity_error(hidden_ask, "dr-secret-oncologist", missing_ask)
    assert "dr-secret-oncologist" not in str(missing_ask.value)

    # rows_in_range()
    with pytest.raises(ValueError, match="Unknown entity") as hidden_rir:
        store.rows_in_range(
            date(2026, 1, 1),
            date(2026, 12, 31),
            entity="dr-secret-oncologist",
            viewer="otto",
            client_id="bot-a",
        )
    with pytest.raises(ValueError, match="Unknown entity") as missing_rir:
        store.rows_in_range(
            date(2026, 1, 1),
            date(2026, 12, 31),
            entity="no-such-entity",
            viewer="otto",
            client_id="bot-a",
        )
    assert _same_entity_error(hidden_rir, "dr-secret-oncologist", missing_rir)
    assert "dr-secret-oncologist" not in str(missing_rir.value)

    # Visible entity and fleet access remain intact.
    assert store.recall("oil change", entity="ex7", viewer="otto", client_id="bot-a")
    assert store.recall(
        "biopsy", entity="dr-secret-oncologist", viewer="robin", client_id="fleet"
    )


def test_sb2_timeline_hides_unreadable_entity_metadata_and_falls_back_to_text(
    store: MemoryStore,
) -> None:
    _seed_hidden_entity(store)

    # Hidden entity alias alone yields match.entity=None and count=0.
    tl_hidden = store.timeline(subject="onco-secret", viewer="otto", client_id="bot-a")
    assert tl_hidden["match"] == {"entity": None, "by": "subject+text"}
    assert tl_hidden["count"] == 0

    # Even if a visible row literally mentions the alias without an entity link,
    # timeline falls back to text matching without exposing the entity id.
    mid = store.remember(
        "Unlinked public note mentioning onco-secret string literally",
        kind="fact",
        source_bot="otto",
        client_id="fleet",
    )
    with store._write_transaction():
        store._conn.execute(
            "DELETE FROM memory_entities WHERE memory_id = ? AND entity_id = ?",
            (mid, "dr-secret-oncologist"),
        )
    tl_text = store.timeline(subject="onco-secret", viewer="otto", client_id="bot-a")
    assert tl_text["match"] == {"entity": None, "by": "subject+text"}
    assert tl_text["count"] == 1
    assert "onco-secret string literally" in tl_text["events"][0]["content"]

    # Fleet still resolves the entity cleanly.
    tl_fleet = store.timeline(subject="onco-secret", viewer="robin", client_id="fleet")
    assert tl_fleet["match"] == {"entity": "dr-secret-oncologist", "by": "entity+subject"}
    assert tl_fleet["count"] == 1


def test_sb3_ask_hides_unreadable_entity_name_and_preserves_visible_pairing(
    store: MemoryStore,
) -> None:
    _seed_hidden_entity(store)

    # Hidden entity alias alone must not leak display name in searched["entity"].
    res_hidden = store.ask(
        "What happened with onco-secret?", viewer="otto", client_id="bot-a"
    )
    assert res_hidden["answer"] is None
    assert res_hidden["searched"]["entity"] is None

    # Direct build_ask() with an explicit hidden entity also suppresses searched["entity"].
    with store._read_scope():
        direct = build_ask(
            store,
            "What happened?",
            [],
            entity="dr-secret-oncologist",
            viewer="otto",
            client_id="bot-a",
            span=None,
            today=date(2026, 6, 1),
        )
    assert direct["searched"]["entity"] is None

    # Hidden entity co-mentioned with one visible entity must not break visible pairing.
    res_vis = store.ask(
        "What about EX7 in May 2026?",
        viewer="otto",
        client_id="bot-a",
        today=date(2026, 6, 1),
    )
    res_mix = store.ask(
        "What about EX7 and onco-secret in May 2026?",
        viewer="otto",
        client_id="bot-a",
        today=date(2026, 6, 1),
    )
    assert res_vis["searched"]["entity"] == "Norda EX7"
    assert res_mix["searched"]["entity"] == "Norda EX7"
    assert res_mix["answer"] is not None

    # _with_entity_range also ignores the hidden entity when pulling date-range rows.
    store.remember(
        "Outback alternator replaced",
        kind="fact",
        source_bot="otto",
        entities=["ex7"],
        created_at="2026-04-12T12:00:00+00:00",
        client_id="fleet",
    )
    span = date_range("in April 2026", date(2026, 6, 1))
    assert span is not None
    expanded = store._with_entity_range(
        "What about EX7 and onco-secret in April 2026?",
        [],
        span,
        viewer="otto",
        client_id="bot-a",
        tz=None,
    )
    assert any("Outback alternator replaced" in r["content"] for r in expanded)

    # Fleet still resolves the hidden entity name.
    res_fleet = store.ask(
        "What happened with onco-secret?", viewer="robin", client_id="fleet"
    )
    assert res_fleet["searched"]["entity"] == "Dr. Secret Oncologist"


def test_sb1_sb2_sb3_hide_other_project_and_private_entities(store: MemoryStore) -> None:
    _seed_hidden_entity(store)
    store.add_entity(
        "Secret Project X",
        "thing",
        aliases=["proj-x-thing"],
        description="Belongs only to proj-b",
        viewer="robin",
        client_id="fleet",
    )
    store.remember(
        "Proj B uses Secret Project X internally",
        kind="fact",
        source_bot="otto",
        entities=["secret-project-x"],
        write_scope=WriteScope("project", "proj-b"),
        client_id="fleet",
    )
    with pytest.raises(ValueError, match="Unknown entity") as exc_info:
        store.recall("anything", entity="secret-project-x", viewer="otto", client_id="bot-a")
    with pytest.raises(ValueError, match="Unknown entity") as miss_info:
        store.recall("anything", entity="no-such-entity", viewer="otto", client_id="bot-a")
    assert _same_entity_error(exc_info, "secret-project-x", miss_info)
    assert "secret-project-x" not in str(miss_info.value)

    tl = store.timeline(subject="proj-x-thing", viewer="otto", client_id="bot-a")
    assert tl["match"] == {"entity": None, "by": "subject+text"}
    assert tl["count"] == 0

    res = store.ask("What is proj-x-thing?", viewer="otto", client_id="bot-a")
    assert res["searched"]["entity"] is None

    # Private entity written by another bot is hidden identically.
    store.add_entity(
        "Private Diary Note",
        "thing",
        aliases=["robin-diary"],
        description="Robin's private item",
        viewer="robin",
        client_id="fleet",
    )
    store.remember(
        "Robin keeps notes in Private Diary Note",
        kind="fact",
        source_bot="robin",
        entities=["private-diary-note"],
        write_scope=WriteScope("private"),
        client_id="fleet",
    )
    with pytest.raises(ValueError, match="Unknown entity") as priv_exc:
        store.recall("anything", entity="private-diary-note", viewer="otto", client_id="bot-a")
    assert _same_entity_error(priv_exc, "private-diary-note", miss_info)
    assert "private-diary-note" not in str(miss_info.value)
    assert store.timeline(subject="robin-diary", viewer="otto", client_id="bot-a")["match"] == {
        "entity": None,
        "by": "subject+text",
    }
    assert store.ask("What about robin-diary?", viewer="otto", client_id="bot-a")["searched"][
        "entity"
    ] is None
