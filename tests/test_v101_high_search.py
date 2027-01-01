"""Regression tests for v1.0.1 Wave 1 High search and entity visibility fixes (H09, H10, H11)."""

from __future__ import annotations

import dataclasses
from datetime import date

import pytest

from recallkeeper_mcp import entities
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.scopes import WriteScope, call_scope
from recallkeeper_mcp.store import MemoryStore


def test_h09_ask_pass2_preserves_entity_filter_normal_and_span(store: MemoryStore) -> None:
    car = store.add_entity("Family Car", "thing", aliases=["subaru", "outback"])
    house = store.add_entity("Main House", "thing")

    r_car = store.remember(
        "Oil check noted",
        kind="fact",
        source_bot="robin",
        subject="maint",
        entities=[car["id"]],
        created_at="2026-06-10T10:00:00+00:00",
    )
    r_car_extra = store.remember(
        "Subaru cabin filter replaced",
        kind="fact",
        source_bot="robin",
        subject="maint",
        entities=[car["id"]],
        created_at="2026-06-11T10:00:00+00:00",
    )
    r_house = store.remember(
        "Roof repair oil stain quote is $900",
        kind="fact",
        source_bot="robin",
        subject="maint",
        entities=[house["id"]],
        created_at="2026-06-12T10:00:00+00:00",
    )
    r_house_alias = store.remember(
        "Outback deck lumber costs $500",
        kind="fact",
        source_bot="robin",
        subject="deck",
        entities=[house["id"]],
        created_at="2026-06-13T10:00:00+00:00",
    )
    # Remove the auto-link added because the text mentions the alias "Outback" so this row
    # strictly tests alias-expansion filtering against memory_entities.
    store._conn.execute(
        "DELETE FROM memory_entities WHERE memory_id = ? AND entity_id = ?",
        (r_house_alias, car["id"]),
    )
    store._conn.commit()

    # Direct Pass 2 check: expands linked car row, excludes non-car subject and alias rows.
    p1 = store.recall("oil check", limit=5, entity=car["id"], viewer="robin")
    p2 = store._ask_pass2_candidates(
        "oil check",
        p1,
        entity=car["id"],
        limit=5,
        pool=15,
        span=None,
        viewer="robin",
        client_id="fleet",
    )
    p2_ids = {r["id"] for r in p2}
    assert r_car in p2_ids
    assert r_car_extra in p2_ids
    assert r_house not in p2_ids
    assert r_house_alias not in p2_ids

    # End-to-end normal ask with entity= never quotes or relates non-car rows.
    ans = store.ask("oil deck lumber", entity=car["id"], viewer="robin")
    assert ans["current"] is not None
    assert ans["current"]["id"] in {r_car, r_car_extra}
    assert all(r["id"] not in {r_house, r_house_alias} for r in ans["related"])
    assert all("Outback deck lumber" not in item["text"] for item in ans["also"])

    # End-to-end date-span ask with entity= never quotes non-car rows.
    ans_span = store.ask(
        "deck painted lumber this month",
        entity=car["id"],
        viewer="robin",
        today=date(2026, 6, 15),
    )
    if ans_span["current"] is not None:
        assert ans_span["current"]["id"] not in {r_house, r_house_alias}
    assert all(r["id"] not in {r_house, r_house_alias} for r in ans_span["related"])

    # Hidden or unknown entity passed directly to Pass 2 expands nothing.
    assert store._ask_pass2_candidates(
        "oil check",
        p1,
        entity="missing-entity",
        limit=5,
        pool=15,
        span=None,
        viewer="robin",
        client_id="fleet",
    ) == p1


def test_h10_entity_errors_never_enumerate_hidden_ids(store: MemoryStore) -> None:
    sec_ent = store.add_entity("Secret Clinic", "org")
    store.remember(
        "Visit at Secret Clinic",
        kind="fact",
        source_bot="robin",
        sensitivity="medical",
        entities=[sec_ent["id"]],
    )
    pub_ent = store.add_entity("Public Shop", "org")
    store.remember(
        "Bought coffee at Public Shop",
        kind="fact",
        source_bot="robin",
        entities=[pub_ent["id"]],
    )
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "restricted": dataclasses.replace(
                FLEET_DEFAULT,
                client_id="restricted",
                allowed_bots=frozenset({"otto"}),
                owner_words=False,
                sensitivity_read=frozenset(),
                teams=frozenset(),
            ),
        }
    )

    can_view = lambda eid: store._can_view_entity(eid, "otto", "restricted")  # noqa: E731
    assert not can_view(sec_ent["id"])
    assert can_view(pub_ent["id"])

    with pytest.raises(ValueError) as req_err:
        entities.require_entities(store._conn, ["no-such-ent"], can_view=can_view)
    assert "public-shop" in str(req_err.value)
    assert "secret-clinic" not in str(req_err.value)

    with pytest.raises(ValueError) as upd_err:
        entities.update_entity(store._conn, "no-such-ent", can_view_entity=can_view)
    assert "public-shop" in str(upd_err.value)
    assert "secret-clinic" not in str(upd_err.value)


def test_h11_summary_originals_counts_only_active_visible_rows(store: MemoryStore) -> None:
    ent = store.add_entity("Garage", "thing")
    summary_id = store.remember(
        "Summary of garage notes",
        kind="fact",
        source_bot="system",
        tags=["summary"],
        entities=[ent["id"]],
    )
    normal_id = store.remember(
        "Normal garage note about tires",
        kind="fact",
        source_bot="robin",
        entities=[ent["id"]],
    )
    med_id = store.remember(
        "Allergy medicine kept in glovebox",
        kind="fact",
        source_bot="robin",
        sensitivity="medical",
        entities=[ent["id"]],
    )
    priv_id = store.remember(
        "Private note from owner",
        kind="fact",
        source_bot="robin",
        write_scope=WriteScope("private"),
        entities=[ent["id"]],
    )
    team_id = store.remember(
        "Restricted team note",
        kind="fact",
        source_bot="robin",
        write_scope=WriteScope("team", "secret-team"),
        entities=[ent["id"]],
    )
    store._conn.execute(
        "UPDATE memories SET hidden_by = ? WHERE id IN (?, ?, ?, ?)",
        (summary_id, normal_id, med_id, priv_id, team_id),
    )
    store._conn.commit()

    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "proj-only": dataclasses.replace(
                FLEET_DEFAULT,
                client_id="proj-only",
                allowed_bots=frozenset({"otto"}),
                owner_words=False,
                sensitivity_read=frozenset(),
                projects=frozenset({"proj-a"}),
                teams=frozenset(),
            ),
        }
    )

    ans_otto = store.ask("Summary of garage notes", viewer="otto", client_id="fleet")
    ans_proj = store.ask("Summary of garage notes", viewer="otto", client_id="proj-only")
    ans_robin = store.ask("Summary of garage notes", viewer="robin", client_id="fleet")
    with call_scope(team="secret-team"):
        ans_robin_team = store.ask("Summary of garage notes", viewer="robin", client_id="fleet")
        ans_proj_team = store.ask("Summary of garage notes", viewer="otto", client_id="proj-only")
    assert ans_otto["from_summary"] is True
    assert ans_otto["originals"] == 1
    assert ans_proj["originals"] == 1
    assert ans_proj_team["originals"] == 1
    assert ans_robin["originals"] == 3
    assert ans_robin_team["originals"] == 4

    store._conn.execute(
        "UPDATE memories SET forgotten_at = '2026-01-01T00:00:00+00:00' WHERE id = ?",
        (normal_id,),
    )
    store._conn.commit()

    assert store.ask("Summary of garage notes", viewer="otto", client_id="fleet")["originals"] == 0
    assert store.ask("Summary of garage notes", viewer="otto", client_id="proj-only")["originals"] == 0
    assert store.ask("Summary of garage notes", viewer="robin", client_id="fleet")["originals"] == 2
    with call_scope(team="secret-team"):
        assert store.ask("Summary of garage notes", viewer="robin", client_id="fleet")["originals"] == 3
