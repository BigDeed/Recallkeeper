"""Stage 2 tests: ask Pass 2, project summary folding, singleton goal auto-supersede, and upkeep --preview."""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

from recallkeeper_mcp.client_policy import FLEET_DEFAULT, ClientPolicy, install_policies
from recallkeeper_mcp.scopes import WriteScope, call_scope
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.summaries import run_summaries
from recallkeeper_mcp.upkeep import run_upkeep
from tests.test_audit import BowEmbeddings

TODAY = date(2026, 12, 27)
NOW = "2026-12-27T12:00:00+00:00"


def _ago(days: int) -> str:
    return f"{(TODAY - timedelta(days=days)).isoformat()}T12:00:00+00:00"


@pytest.fixture
def bow_store(tmp_data: Path) -> MemoryStore:
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    s = MemoryStore(tmp_data / "stage2.db", emb)
    install_policies({"fleet": FLEET_DEFAULT})
    yield s
    s.close()


# ------------------------------------------------------------------ ask Pass 2


def test_ask_pass2_recovers_entity_alias_and_preserves_hidden_invariance(tmp_path: Path) -> None:
    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    full = MemoryStore(tmp_path / "full.db", emb)
    plain = MemoryStore(tmp_path / "plain.db", emb)
    worker = ClientPolicy(
        client_id="worker",
        allowed_bots=frozenset({"claude-code"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
    )
    install_policies({"fleet": FLEET_DEFAULT, "worker": worker})
    try:
        for s, inc in ((full, True), (plain, False)):
            s.add_entity("Northbridge Clinic", "org", ["Harborfront"], "Regional clinic")
            s.remember("Harborfront parking garage closes at 18:00.", "fact", "pike")
            if inc:
                s.remember(
                    "Northbridge Clinic patient intake PIN is medical file",
                    "fact", "juno", sensitivity="medical",
                )
        res_full = full.ask(
            "What time does Northbridge Clinic close?",
            viewer="claude-code", client_id="worker", today=TODAY,
        )
        res_plain = plain.ask(
            "What time does Northbridge Clinic close?",
            viewer="claude-code", client_id="worker", today=TODAY,
        )
        def _strip_ids(obj):
            if isinstance(obj, dict):
                return {k: _strip_ids(v) for k, v in obj.items() if k != "id"}
            if isinstance(obj, list):
                return [_strip_ids(v) for v in obj]
            return obj

        assert _strip_ids(res_full) == _strip_ids(res_plain)
        assert res_full["current"] is not None
        assert "18:00" in res_full["current"]["text"]
        assert "medical" not in json.dumps(res_full).lower()
    finally:
        install_policies({"fleet": FLEET_DEFAULT})
        full.close()
        plain.close()


def test_ask_pass2_never_inflates_confidence_for_unrelated_note(bow_store: MemoryStore) -> None:
    bow_store.add_entity("Maple Press", "org", ["Cedarworks"], "Print shop")
    bow_store.remember("Cedarworks ordered blue paper stock.", "fact", "pike")
    out = bow_store.ask("What is Maple Press Wi-Fi password?", today=TODAY)
    assert out["confidence"] in ("don't know", "not sure")


# ------------------------------------------------------------------ project summaries


def test_project_summaries_fold_entity_and_subject_isolated_from_shared_and_other_project(
    bow_store: MemoryStore,
) -> None:
    kiln_only = ClientPolicy(
        client_id="kiln-bot",
        allowed_bots=frozenset({"pike"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
        projects=frozenset({"kiln"}),
    )
    loom_only = ClientPolicy(
        client_id="loom-bot",
        allowed_bots=frozenset({"otto"}),
        owner_words=False,
        sensitivity_read=frozenset(),
        write=True,
        tools_denied=frozenset(),
        projects=frozenset({"loom"}),
    )
    install_policies({"fleet": FLEET_DEFAULT, "kiln-bot": kiln_only, "loom-bot": loom_only})
    try:
        kiln = WriteScope("project", "kiln")
        loom = WriteScope("project", "loom")
        # 5 old subject-keyed readings in project 'kiln' (4 old fold, newest stays live)
        for i in range(5):
            bow_store.remember_detailed(
                f"The kiln chamber temperature gauge reading is {100 + i} degrees",
                "fact", "pike", subject="chamber temp",
                created_at=_ago(150 - i * 20), write_scope=kiln,
            )
        # Active goal and blocker must never be folded.
        goal = bow_store.remember_detailed(
            "Goal for kiln: stabilize glaze curve", "fact", "pike",
            tags=["goal"], created_at=_ago(200), write_scope=kiln,
        )
        blocker = bow_store.remember_detailed(
            "Blocker for kiln: thermocouple drift", "fact", "pike",
            tags=["blocker"], created_at=_ago(200), write_scope=kiln,
        )
        # Unrelated project 'loom' has only 1 row.
        bow_store.remember_detailed(
            "The loom tension gauge reading is 40 units", "fact", "otto",
            subject="tension", created_at=_ago(150), write_scope=loom,
        )

        # Preview must not mutate DB.
        preview = run_summaries(bow_store, TODAY, NOW, dry_run=True)
        assert preview["dry_run"] is True
        assert preview["would_build"] == 1
        assert preview["would_fold"] == 4
        assert bow_store.receipts()["total"] == 0

        res = run_summaries(bow_store, TODAY, NOW)
        assert res["built"] == 1
        assert res["folded"] == 4

        # Goal and blocker stay visible (not hidden_by).
        for mid in (goal["id"], blocker["id"]):
            hidden = bow_store._conn.execute("SELECT hidden_by FROM memories WHERE id = ?", (mid,)).fetchone()[0]
            assert hidden is None

        # Summary lives strictly inside project 'kiln', never in shared or 'loom'.
        shared_hits = bow_store.recall("Summary", viewer="pike", client_id="fleet")
        assert all("kiln" not in r["content"].lower() for r in shared_hits)
        with call_scope("loom", None):
            loom_hits = bow_store.recall("kiln chamber", viewer="otto", client_id="loom-bot")
            assert loom_hits == []
        with call_scope("kiln", None):
            kiln_hits = bow_store.recall("chamber temperature gauge", viewer="pike", client_id="kiln-bot")
            assert any("104 degrees" in r["content"] for r in kiln_hits)
            # Subject-keyed summary is suppressed when the live newest note on that subject matches.
            asked = bow_store.ask(
                "What is the kiln chamber temperature gauge reading?",
                viewer="pike", client_id="kiln-bot", today=TODAY,
            )
            assert asked["current"] is not None
            assert "104 degrees" in asked["current"]["text"]

        # Undo restores all 4 originals.
        receipt = bow_store.receipts(kind="summary_built")["receipts"][0]
        assert receipt["ref"]["summary_id"] not in receipt["description"]
        bow_store.undo(receipt["ref"]["receipt_id"])
        unfolded = bow_store._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE scope = 'project' AND scope_key = 'kiln' AND hidden_by IS NOT NULL"
        ).fetchone()[0]
        assert unfolded == 0
    finally:
        install_policies({"fleet": FLEET_DEFAULT})


# ------------------------------------------------------------------ singleton goal auto-supersede


def test_singleton_goal_auto_supersedes_with_undo_and_protects_owner_rules(bow_store: MemoryStore) -> None:
    proj = WriteScope("project", "orchard")
    g1 = bow_store.remember_detailed(
        "Goal for orchard: plant apple saplings", "fact", "pike",
        subject="orchard", tags=["goal"], write_scope=proj,
    )
    g2 = bow_store.remember_detailed(
        "Goal for orchard: prune mature pear trees", "fact", "pike",
        subject="orchard", tags=["goal"], write_scope=proj,
    )
    assert any(g1["id"] in w and "superseded prior active goal" in w for w in g2["warnings"])
    row1 = bow_store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (g1["id"],)).fetchone()
    assert row1["superseded_by"] == g2["id"]

    rec = bow_store.receipts(kind="goal_superseded")["receipts"][0]
    assert g1["id"] not in rec["description"] and g2["id"] not in rec["description"]
    undo_res = bow_store.undo(rec["ref"]["receipt_id"])
    assert undo_res["undone"] is True
    row1_after = bow_store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (g1["id"],)).fetchone()
    assert row1_after["superseded_by"] is None

    # After undo, g1 is protected from auto-supersede (g3 may replace unblocked g2, never g1).
    g3 = bow_store.remember_detailed(
        "Goal for orchard: mulch perimeter fence", "fact", "pike",
        subject="orchard", tags=["goal"], write_scope=proj,
    )
    assert bow_store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (g1["id"],)).fetchone()[0] is None
    assert bow_store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (g2["id"],)).fetchone()[0] == g3["id"]
    # And once g3 is forgotten, writing g4 warns about protected g1 without superseding it.
    bow_store.forget(g3["id"], "cancelled", "pike")
    g4 = bow_store.remember_detailed(
        "Goal for orchard: repair irrigation valves", "fact", "pike",
        subject="orchard", tags=["goal"], write_scope=proj,
    )
    assert bow_store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (g1["id"],)).fetchone()[0] is None
    assert any(g1["id"] in w and "already has an active goal" in w for w in g4["warnings"])

    # A bot_inferred goal must NOT auto-supersede an owner_words rule goal.
    owner_proj = WriteScope("project", "apiary")
    owner_goal = bow_store.remember_detailed(
        "Goal for apiary: keep two reserve hives", "rule", "robin",
        provenance="owner_words", source_ref="chat:apiary-1",
        subject="apiary", tags=["goal"], write_scope=owner_proj,
    )
    bot_goal = bow_store.remember_detailed(
        "Goal for apiary: move hives east", "fact", "pike",
        subject="apiary", tags=["goal"], write_scope=owner_proj,
    )
    assert bow_store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (owner_goal["id"],)).fetchone()[0] is None
    assert any("already has an active goal" in w for w in bot_goal["warnings"])

    # next-step rows still only warn and never auto-supersede.
    s1 = bow_store.remember_detailed(
        "Next step for orchard: order stakes", "fact", "pike",
        subject="orchard", tags=["next-step"], write_scope=proj,
    )
    s2 = bow_store.remember_detailed(
        "Next step for orchard: test drip line", "fact", "pike",
        subject="orchard", tags=["next-step"], write_scope=proj,
    )
    assert bow_store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (s1["id"],)).fetchone()[0] is None
    assert any("already has an active next-step" in w for w in s2["warnings"])


# ------------------------------------------------------------------ upkeep --preview


def test_upkeep_preview_and_cli_leave_database_unchanged(
    bow_store: MemoryStore, tmp_data: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    bow_store.remember_detailed(
        "Expired session scratch note", "note", "pike",
        write_scope=WriteScope("session", "sess-1", expires_at=_ago(2)),
    )
    proj = WriteScope("project", "forge")
    for i in range(5):
        bow_store.remember_detailed(
            f"The forge anvil reading is {200 + i} pounds", "fact", "pike",
            subject="anvil", created_at=_ago(140 - i * 15), write_scope=proj,
        )
    before_count = bow_store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    before_forgotten = bow_store._conn.execute(
        "SELECT COUNT(*) FROM memories WHERE forgotten_at IS NOT NULL"
    ).fetchone()[0]

    preview = run_upkeep(bow_store, TODAY, NOW, dry_run=True)
    assert preview["expired"] == {"dry_run": True, "would_forget": 1}
    assert preview["summaries"]["dry_run"] is True
    assert preview["summaries"]["would_build"] == 1
    assert preview["summaries"]["would_fold"] == 4
    assert preview["owner_updates"]["dry_run"] is True
    assert preview["auto_close"]["dry_run"] is True
    assert preview["entities"]["dry_run"] is True
    assert bow_store.receipts()["total"] == 0
    assert bow_store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == before_count
    assert bow_store._conn.execute(
        "SELECT COUNT(*) FROM memories WHERE forgotten_at IS NOT NULL"
    ).fetchone()[0] == before_forgotten

    # Also check CLI `recallkeeper upkeep --preview`.
    from recallkeeper_mcp import cli

    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(tmp_data))
    db_file = tmp_data / "recallkeeper.db"
    bow_store.close()
    tmp_db = tmp_data / "stage2.db"
    tmp_db.replace(db_file)
    monkeypatch.setattr(sys, "argv", ["recallkeeper", "upkeep", "--preview"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["expired"]["would_forget"] == 1
    assert payload["summaries"]["dry_run"] is True
