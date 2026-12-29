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


def test_sb4_decimal_amounts_preserved_and_canonicalized() -> None:
    from recallkeeper_mcp.ask import may_differ, note_values
    from recallkeeper_mcp.series import same_labelled_value_changed, value_labels

    # ask.note_values / may_differ preserve decimals and equate trailing zeros.
    assert note_values("Parking fee is $1.50")["amount"] == frozenset({"$1.5"})
    assert note_values("Parking fee is $150")["amount"] == frozenset({"$150"})
    assert may_differ(
        {"content": "Parking fee is $1.50"}, {"content": "Parking fee is $150"}
    )
    assert may_differ(
        {"content": "Tax rate is 1.5%"}, {"content": "Tax rate is 15%"}
    )
    assert may_differ(
        {"content": "Fee is $12.50"}, {"content": "Fee is $1,250"}
    )
    assert not may_differ(
        {"content": "Fee is $100"}, {"content": "Fee is $100.00"}
    )
    assert not may_differ(
        {"content": "Rate is 10%"}, {"content": "Rate is 10.00%"}
    )
    # Non-numeric abbreviations still strip dots (e.g. a.m., Jan.).
    assert note_values("Alarm set for 8 a.m.")["time"] == note_values("Alarm set for 8am")["time"]
    assert note_values("Due Jan. 5")["date"] == note_values("Due Jan 5")["date"]

    # series.value_labels / same_labelled_value_changed canonicalize decimals too.
    assert not same_labelled_value_changed("Water bill $100", "Water bill $100.00")
    assert not same_labelled_value_changed("Savings rate 1.5%", "Savings rate 1.50%")
    assert same_labelled_value_changed("Water bill $1.50", "Water bill $150")
    assert value_labels("ID 001234567")[0][1] == "001234567"


def test_sb5_ask_pass2_applies_z_stats_and_floor_passes(tmp_path) -> None:
    import numpy as np

    from recallkeeper_mcp.config import RecallFloor

    class _FakeEmb:
        def __init__(self, vecs: dict[str, np.ndarray]) -> None:
            self.enabled = True
            self._vecs = vecs

        def embed_one(self, text: str) -> np.ndarray:
            return self._vecs.get(text, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        def embed(self, texts: list[str]) -> list[np.ndarray]:
            return [self.embed_one(t) for t in texts]

    def _unit(x: float) -> np.ndarray:
        v = np.array([x, (1.0 - x * x) ** 0.5, 0.0, 0.0], dtype=np.float32)
        return v / np.linalg.norm(v)

    q = "What is the vaultpin?"
    vecs = {q: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)}
    store = MemoryStore(
        tmp_path / "sb5.db",
        _FakeEmb(vecs),
        recall_floor=RecallFloor(hard=0.50, soft=0.40, min_z=1.0, hub_z=0.5, min_rows=5),
    )
    try:
        for i in range(20):
            txt = f"unrelated archive entry {i}"
            vecs[txt] = _unit(0.88 + 0.0045 * i)
            store.remember(txt, kind="fact", source_bot="otto", subject=f"f-{i}", vector=vecs[txt])
        anchor = "vaultpin vaultpin vaultpin vaultpin index"
        vecs[anchor] = _unit(0.10)
        store.remember(anchor, kind="fact", source_bot="otto", subject="vault", vector=vecs[anchor])
        target = "Safe box vaultpin 7711"
        vecs[target] = _unit(0.72)
        store.remember(target, kind="fact", source_bot="otto", subject="vault", vector=vecs[target])

        p1 = store.recall(q, limit=50, viewer="robin", client_id="fleet")
        anchor_only = [r for r in p1 if "index" in r["content"]]
        target_p1 = [r for r in p1 if "7711" in r["content"]]
        assert target_p1 and target_p1[0]["matched_by"] == "keyword"

        merged = store._ask_pass2_candidates(
            q, anchor_only, entity=None, limit=5, pool=15, span=None, viewer="robin", client_id="fleet"
        )
        added = [r for r in merged if "7711" in r["content"]]
        assert added and added[0]["matched_by"] == "keyword"
        with store._read_scope():
            built = build_ask(
                store,
                q,
                merged,
                entity=None,
                viewer="robin",
                client_id="fleet",
                span=None,
                today=date(2026, 12, 29),
            )
        assert built["confidence"] == "not sure"
    finally:
        store.close()


def test_sb6_per_connection_fts_and_stats_caches_are_bounded(store: MemoryStore) -> None:
    from unittest.mock import patch

    _seed_hidden_entity(store)
    with patch("recallkeeper_mcp.store.visibility_now") as mock_vn:
        for i in range(80):
            mock_vn.return_value = f"2026-12-29T{i // 60:02d}:{i % 60:02d}:00+00:00"
            store.recall("deployment", subject=f"subj-{i}", viewer="otto", client_id="bot-a")
            store.recall("deployment", entity="ex7", viewer="otto", client_id="bot-a")
        with store._read_scope():
            cc = store._conn_cache()
            fts_masks = cc["fts_data"].get("rowid-masks", {})
            stat_masks = cc["stat_cache"].get("rowid-masks", {})
            assert len(fts_masks) <= store._MASK_CACHE_MAX
            assert len(stat_masks) <= store._MASK_CACHE_MAX

            # _population_positions is also bounded in stat_cache.
            class _Snap:
                generation = 1

                @staticmethod
                def position(mid: str) -> int | None:
                    return 0 if mid else None

            snap = _Snap()
            for j in range(80):
                store._population_positions(snap, "m.subject = ?", (f"s-{j}",))
            assert len(cc["stat_cache"].get("population-pos", {})) <= store._POP_CACHE_MAX


def test_sb7_bubble_ignores_info_severity_conflict_flags(store: MemoryStore) -> None:
    import json

    install_policies({"fleet": FLEET_DEFAULT, "bot-a": _restricted_policy("bot-a")})
    pid1 = store.remember(
        "Proj A budget is $500",
        kind="fact",
        source_bot="otto",
        subject="budget",
        tags=["goal"],
        write_scope=WriteScope("project", "proj-a"),
        created_at="2026-01-01T12:00:00+00:00",
        client_id="fleet",
    )
    pid2 = store.remember(
        "Proj A budget is $600",
        kind="fact",
        source_bot="otto",
        subject="budget",
        tags=["blocker"],
        write_scope=WriteScope("project", "proj-a"),
        created_at="2026-02-01T12:00:00+00:00",
        client_id="fleet",
    )
    with store._write_transaction():
        store._conn.execute(
            "INSERT INTO audit_runs (started_at, finished_at, trigger) "
            "VALUES ('2026-02-02T00:00:00+00:00', '2026-02-02T00:00:01+00:00', 'manual')"
        )
        run_id = store._conn.execute("SELECT MAX(id) FROM audit_runs").fetchone()[0]
        store._conn.execute(
            "INSERT INTO pending_review (fingerprint, flag_type, severity, entity_id, memory_ids, "
            "summary, detail, status, created_at, last_seen_at, first_run_id, last_run_id) "
            "VALUES ('fp-sb7-info', 'conflict', 'info', NULL, ?, 'info conflict', ?, 'pending', "
            "'2026-02-02T00:00:00+00:00', '2026-02-02T00:00:00+00:00', ?, ?)",
            (json.dumps([pid1, pid2]), json.dumps({"differs_on": ["money"]}), run_id, run_id),
        )
    assert store.review_cards(viewer="robin", client_id="fleet")["pending_cards"] == 0
    bubble = store.bubble(project="proj-a", topic="budget", viewer="otto", client_id="bot-a")
    assert "review_cards" not in (bubble["follow_up"] or "")


def test_sb8_entity_named_bot_words_skips_unreadable_person_entities(tmp_path) -> None:
    import numpy as np

    from recallkeeper_mcp.config import RecallFloor

    class _FakeEmb:
        enabled = True

        def embed_one(self, text: str) -> np.ndarray:
            del text
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def embed(self, texts: list[str]) -> list[np.ndarray]:
            return [self.embed_one(t) for t in texts]

    store = MemoryStore(
        tmp_path / "sb8.db",
        _FakeEmb(),
        recall_floor=RecallFloor(hard=0.9, soft=0.8, min_z=1.0, hub_z=0.5, min_rows=5),
    )
    try:
        install_policies(
            {
                "fleet": FLEET_DEFAULT,
                "bot-a": dataclasses.replace(
                    FLEET_DEFAULT,
                    client_id="bot-a",
                    allowed_bots=frozenset({"otto"}),
                    owner_words=False,
                    sensitivity_read=frozenset(),
                ),
            }
        )
        ortho = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        pub_id = store.remember(
            "Amos brought firewood yesterday", kind="fact", source_bot="otto", vector=ortho
        )
        for i in range(5):
            store.remember(
                f"Ordinary household note {i}", kind="fact", source_bot="otto", vector=ortho
            )

        assert store.recall("amos", viewer="otto", client_id="bot-a") == []
        store.add_entity(
            "Amos",
            "person",
            aliases=["Amos"],
            description="Private uncle",
            viewer="robin",
            client_id="fleet",
        )
        # Keep the entity linked only to unreadable medical rows so it is truly hidden from bot-a.
        with store._write_transaction():
            store._conn.execute(
                "DELETE FROM memory_entities WHERE memory_id = ? AND entity_id = 'amos'",
                (pub_id,),
            )
        store.remember(
            "Amos medical record private",
            kind="fact",
            source_bot="robin",
            sensitivity="medical",
            entities=["amos"],
            vector=ortho,
        )
        with store._read_scope():
            assert not store._can_view_entity("amos", "otto", "bot-a")
            assert store._entity_named_bot_words("amos", viewer="otto", client_id="bot-a") == []
            assert store._entity_named_bot_words("amos", viewer="robin", client_id="fleet") == [
                "amos"
            ]
        # Restricted caller still sees 0 hits; fleet sees the person-name promotion.
        assert store.recall("amos", viewer="otto", client_id="bot-a") == []
        assert len(store.recall("amos", viewer="robin", client_id="fleet")) >= 1
    finally:
        store.close()


def test_sb9_history_stops_at_unreadable_rows_and_masks_superseded(store: MemoryStore) -> None:
    install_policies({"fleet": FLEET_DEFAULT, "bot-a": _restricted_policy("bot-a")})

    # Medical middle row: h_a (normal, otto) -> h_mid (medical, robin) -> h_b (normal, robin)
    h_a = store.remember("Old normal fact v1", kind="fact", source_bot="otto", subject="hchain", client_id="fleet")
    h_mid = store.supersede(h_a, "Middle medical fact v2", source_bot="otto", client_id="fleet")
    with store._write_transaction():
        store._conn.execute(
            "UPDATE memories SET sensitivity = 'medical', source_bot = 'robin' WHERE id = ?",
            (h_mid,),
        )
    h_b = store.supersede(h_mid, "New normal fact v3", source_bot="robin", client_id="fleet")
    with store._write_transaction():
        store._conn.execute("UPDATE memories SET sensitivity = 'normal' WHERE id = ?", (h_b,))

    chain_a = store.history(h_a, viewer="otto", client_id="bot-a")
    assert [(c["content"], c["superseded_by"], c["superseded"]) for c in chain_a] == [
        ("Old normal fact v1", None, False)
    ]
    chain_b = store.history(h_b, viewer="otto", client_id="bot-a")
    assert [(c["content"], c["superseded_by"], c["superseded"]) for c in chain_b] == [
        ("New normal fact v3", None, False)
    ]

    # Private middle row: p_a (shared) -> p_mid (private, robin) -> p_b (shared)
    p_a = store.remember("Shared normal v1", kind="fact", source_bot="otto", subject="pchain", client_id="fleet")
    p_mid = store.supersede(p_a, "Robin private v2", source_bot="robin", client_id="fleet")
    with store._write_transaction():
        store._conn.execute("UPDATE memories SET scope = 'private' WHERE id = ?", (p_mid,))
    p_b = store.supersede(p_mid, "Shared normal v3", source_bot="robin", client_id="fleet")
    with store._write_transaction():
        store._conn.execute("UPDATE memories SET scope = 'shared' WHERE id = ?", (p_b,))

    chain_pa = store.history(p_a, viewer="otto", client_id="bot-a")
    assert [(c["content"], c["superseded_by"], c["superseded"]) for c in chain_pa] == [
        ("Shared normal v1", None, False)
    ]
    chain_pb = store.history(p_b, viewer="otto", client_id="bot-a")
    assert [(c["content"], c["superseded_by"], c["superseded"]) for c in chain_pb] == [
        ("Shared normal v3", None, False)
    ]

    # Fleet owner still sees the complete 3-node chain with superseded=True.
    chain_fleet = store.history(h_a, viewer="robin", client_id="fleet")
    assert [c["id"] for c in chain_fleet] == [h_a, h_mid, h_b]
    assert chain_fleet[0]["superseded"] is True and chain_fleet[0]["superseded_by"] == h_mid
    assert chain_fleet[1]["superseded"] is True and chain_fleet[1]["superseded_by"] == h_b
    assert chain_fleet[2]["superseded"] is False and chain_fleet[2]["superseded_by"] is None


def test_sb10_bubble_applies_to_allows_dot_and_underscore(store: MemoryStore) -> None:
    install_policies(
        {
            "fleet": FLEET_DEFAULT,
            "bot-dot": dataclasses.replace(
                FLEET_DEFAULT,
                client_id="bot-dot",
                allowed_bots=frozenset({"otto"}),
                owner_words=False,
                sensitivity_read=frozenset(),
                projects=frozenset({"app.v1", "app_v2"}),
            ),
        }
    )
    store.remember(
        "Link to v2",
        kind="fact",
        source_bot="otto",
        tags=["goal", "applies-to-app_v2"],
        write_scope=WriteScope("project", "app.v1"),
        client_id="fleet",
    )
    store.remember(
        "Critical blocker in v2",
        kind="fact",
        source_bot="otto",
        tags=["blocker"],
        write_scope=WriteScope("project", "app_v2"),
        client_id="fleet",
    )
    b_dot = store.bubble(project="app.v1", topic="link", viewer="otto", client_id="bot-dot")
    texts = [d["text"] for d in b_dot["details"]]
    assert "Critical blocker in v2" in texts


def test_sb11_decisions_normalizes_since_offset(store: MemoryStore) -> None:
    store.remember(
        "Use strict mode always",
        kind="rule",
        source_bot="robin",
        provenance="owner_words",
        created_at="2026-01-01T10:00:00+00:00",
        client_id="fleet",
    )
    assert store.decisions(since="2026-01-01T14:00:00+00:00", viewer="robin", client_id="fleet") == []
    assert store.decisions(since="2026-01-01T09:00:00-05:00", viewer="robin", client_id="fleet") == []
    assert len(store.decisions(since="2026-01-01T05:00:00-05:00", viewer="robin", client_id="fleet")) == 1


def test_sb12_out_of_range_plain_note_does_not_suppress_in_range_summary(tmp_path) -> None:
    import numpy as np

    from recallkeeper_mcp import summaries

    class _FakeEmb:
        def __init__(self, vecs: dict[str, np.ndarray]) -> None:
            self.enabled = True
            self._vecs = vecs

        def embed_one(self, text: str) -> np.ndarray:
            return self._vecs.get(text, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        def embed(self, texts: list[str]) -> list[np.ndarray]:
            return [self.embed_one(t) for t in texts]

    q = "What happened with EX7?"
    store = MemoryStore(
        tmp_path / "sb12.db",
        _FakeEmb({q: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)}),
    )
    try:
        store.remember(
            "EX7 brake pads replaced and rotor inspection",
            kind="fact",
            source_bot=summaries.SUMMARY_BOT,
            tags=[summaries.SUMMARY_TAG],
            entities=["ex7"],
            created_at="2026-05-10T12:00:00+00:00",
            vector=np.array([0.95, 0.3122, 0.0, 0.0], dtype=np.float32),
        )
        parked_id = store.remember(
            "Parked EX7 in driveway",
            kind="fact",
            source_bot="otto",
            entities=["ex7"],
            created_at="2026-05-11T12:00:00+00:00",
            vector=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        )
        with store._write_transaction():
            store._conn.execute("DELETE FROM memory_entities WHERE memory_id = ?", (parked_id,))
        store.remember(
            "EX7 tire rotation scheduled next week",
            kind="fact",
            source_bot="otto",
            entities=["ex7"],
            created_at="2026-06-15T12:00:00+00:00",
            vector=np.array([0.9, 0.4359, 0.0, 0.0], dtype=np.float32),
        )
        res = store.ask(
            "What happened with EX7 in May 2026?",
            viewer="robin",
            client_id="fleet",
            today=date(2026, 7, 1),
        )
        assert "brake pads replaced" in (res["answer"] or "")
    finally:
        store.close()


def test_sb13_extreme_boundary_dates_do_not_overflow(store: MemoryStore) -> None:
    from datetime import timedelta, timezone
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    from recallkeeper_mcp.dates import local_time

    try:
        ny: timezone | ZoneInfo = ZoneInfo("America/New_York")
        tokyo: timezone | ZoneInfo = ZoneInfo("Asia/Tokyo")
    except ZoneInfoNotFoundError:
        ny = timezone(timedelta(hours=-5))
        tokyo = timezone(timedelta(hours=9))

    assert local_time("0001-01-01T00:00:00+00:00", ny) is None
    assert local_time("9999-12-31T23:00:00+00:00", tokyo) is None
    assert store.rows_in_range(date(1, 1, 1), date(1, 1, 10), viewer="robin", client_id="fleet") == []
    assert store.rows_in_range(date(9999, 12, 20), date(9999, 12, 31), viewer="robin", client_id="fleet") == []
    res = store.ask("What happened this year?", viewer="robin", client_id="fleet", today=date(9999, 6, 1))
    assert res["status"] == "ok"


def test_sb14_unpaired_surrogates_in_search_do_not_raise(store: MemoryStore) -> None:
    store.remember("Hello brave world", kind="fact", source_bot="otto", client_id="fleet")
    assert store.recall("\ud800", viewer="robin", client_id="fleet") == []
    hits = store.recall("hello \ud800 world", viewer="robin", client_id="fleet")
    assert any("Hello brave world" in h["content"] for h in hits)
    res = store.ask("\ud800", viewer="robin", client_id="fleet")
    assert res["status"] == "ok"


def test_sb15_brief_empty_topic_does_not_promote_blank_subject_rules(store: MemoryStore) -> None:
    from recallkeeper_mcp.scopes import call_scope

    install_policies({"fleet": FLEET_DEFAULT, "bot-a": _restricted_policy("bot-a")})
    store.remember(
        "General blank-subject rule",
        kind="rule",
        source_bot="robin",
        provenance="owner_words",
        subject="",
        created_at="2026-01-02T00:00:00+00:00",
        client_id="fleet",
    )
    store.remember(
        "Specific newer rule",
        kind="rule",
        source_bot="robin",
        provenance="owner_words",
        subject="unrelated",
        created_at="2026-06-01T00:00:00+00:00",
        client_id="fleet",
    )
    with call_scope("proj-a", None):
        br = store.brief(viewer="otto", client_id="bot-a", topic=None)
    assert [r["text"] for r in br["rules"]] == [
        "Specific newer rule",
        "General blank-subject rule",
    ]
    # Non-empty topic matching a subject still promotes it to tier 1.
    store.remember(
        "Topic matched older rule",
        kind="rule",
        source_bot="robin",
        provenance="owner_words",
        subject="deployments",
        created_at="2025-12-01T00:00:00+00:00",
        client_id="fleet",
    )
    with call_scope("proj-a", None):
        br_topic = store.brief(viewer="otto", client_id="bot-a", topic="deployments")
    assert br_topic["rules"][0]["text"] == "Topic matched older rule"
