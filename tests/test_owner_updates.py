"""The owner changed their mind: newer owner words replace the older rule with no card."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from recallkeeper_mcp.audit import _fingerprint
from recallkeeper_mcp.client_policy import ClientPolicy, load_policy_json, owner_level
from recallkeeper_mcp.owner_updates import apply_owner_updates, is_owner_update
from recallkeeper_mcp.policy_enforcement import strip_owner_words_if_needed
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.token_admin import issue_token
from recallkeeper_mcp.upkeep import run_upkeep

from .test_audit import bow_store  # noqa: F401 (fixture used by name in test signatures)

DAY1 = "2026-10-01T12:00:00+00:00"
DAY1_LATER = "2026-10-01T18:00:00+00:00"
DAY2 = "2026-10-20T12:00:00+00:00"

OLD_RULE = "Job search rule: minimum pay for a new role is $60,000 a year."
NEW_RULE = "Job search rule: minimum pay for a new role is $75,000 a year."


def _owner_rule(store: MemoryStore, text: str, when: str, ref: str, **kw) -> dict:
    return store.remember_detailed(
        text, "rule", "pike", provenance="owner_words", source_ref=ref, created_at=when,
        subject="job search", **kw,
    )


def _row(store: MemoryStore, mid: str):
    return store._conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()


def _conflicts(store: MemoryStore, status: str = "pending") -> list:
    return store._conn.execute(
        "SELECT * FROM pending_review WHERE flag_type = 'conflict' AND status = ?", (status,)
    ).fetchall()


def test_newer_owner_words_replace_the_older_rule_on_write(bow_store: MemoryStore) -> None:
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    new = _owner_rule(bow_store, NEW_RULE, DAY2, "chat:2")
    assert _row(bow_store, old["id"])["superseded_by"] == new["id"]
    assert _row(bow_store, new["id"])["superseded_by"] is None
    assert any(w.startswith(f"replaces {old['id']}") for w in new["warnings"])
    receipts = bow_store.receipts(kind="owner_update", viewer="robin")["receipts"]
    assert len(receipts) == 1
    assert receipts[0]["ref"]["old_id"] == old["id"] and receipts[0]["ref"]["new_id"] == new["id"]
    assert old["id"] not in receipts[0]["description"]
    bow_store.run_audit()
    assert _conflicts(bow_store) == []
    assert bow_store.review_cards(viewer="robin", include_info=True)["pending_cards"] == 0
    # The older rule is still in history.
    assert _row(bow_store, old["id"])["forgotten_at"] is None
    assert old["id"] not in {r["id"] for r in bow_store.decisions()}


def test_a_reversal_in_newer_owner_words_replaces_the_older_rule(
    bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("recallkeeper_mcp.audit.REVERSAL_COSINE", 0.3)
    old = _owner_rule(bow_store, "Job search rule: never include remote roles.", DAY1, "chat:1")
    new = _owner_rule(
        bow_store,
        "Job search rule: remote roles are allowed when the employer is based in Springfield.",
        DAY2, "chat:2",
    )
    assert _row(bow_store, old["id"])["superseded_by"] == new["id"]
    bow_store.run_audit()
    assert _conflicts(bow_store) == []


def test_a_bot_note_asked_to_be_a_rule_is_replaced_by_the_owner(bow_store: MemoryStore) -> None:
    old = bow_store.remember_detailed(OLD_RULE, "rule", "pike", created_at=DAY1, subject="job search")
    assert old["kind"] == "note"
    new = _owner_rule(bow_store, NEW_RULE, DAY2, "chat:2")
    assert _row(bow_store, old["id"])["superseded_by"] == new["id"]


def test_same_day_contradiction_stays_a_card(bow_store: MemoryStore) -> None:
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    new = _owner_rule(bow_store, NEW_RULE, DAY1_LATER, "chat:2")
    assert _row(bow_store, old["id"])["superseded_by"] is None
    assert not any(w.startswith("replaces ") for w in new["warnings"])
    bow_store.run_audit()
    assert len(_conflicts(bow_store)) == 1


def test_two_bot_notes_stay_a_card(bow_store: MemoryStore) -> None:
    a = bow_store.remember(OLD_RULE, "rule", "pike", created_at=DAY1, subject="job search")
    b = bow_store.remember(NEW_RULE, "rule", "juno", created_at=DAY2, subject="job search")
    bow_store.run_audit()
    assert _row(bow_store, a)["superseded_by"] is None and _row(bow_store, b)["superseded_by"] is None
    assert len(_conflicts(bow_store)) == 1


def test_a_bot_note_never_replaces_the_owner_rule(bow_store: MemoryStore) -> None:
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    bow_store.remember(NEW_RULE, "rule", "juno", created_at=DAY2, subject="job search")
    assert _row(bow_store, old["id"])["superseded_by"] is None
    bow_store.run_audit()
    assert len(_conflicts(bow_store)) == 1


def test_plain_facts_still_raise_a_card(bow_store: MemoryStore) -> None:
    bow_store.remember(
        OLD_RULE.replace("rule", "note"), "fact", "robin", provenance="owner_words",
        source_ref="chat:1", created_at=DAY1, subject="job search",
    )
    bow_store.remember(
        NEW_RULE.replace("rule", "note"), "fact", "robin", provenance="owner_words",
        source_ref="chat:2", created_at=DAY2, subject="job search",
    )
    bow_store.run_audit()
    assert len(_conflicts(bow_store)) == 1


def test_restricted_rows_are_never_replaced_on_their_own(bow_store: MemoryStore) -> None:
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1", sensitivity="medical")
    _owner_rule(bow_store, NEW_RULE, DAY2, "chat:2")
    assert _row(bow_store, old["id"])["superseded_by"] is None


def test_undo_puts_the_older_rule_back_and_asks_instead(
    bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECALLKEEPER_OWNER_UPDATES", "1")
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    new = _owner_rule(bow_store, NEW_RULE, DAY2, "chat:2")
    receipt = bow_store.receipts(kind="owner_update", viewer="robin")["receipts"][0]
    out = bow_store.undo(receipt["ref"]["receipt_id"], viewer="robin")
    assert out["undone"] is True
    assert _row(bow_store, old["id"])["superseded_by"] is None
    # The owner undid it: no job replaces it again, and the pair becomes a normal question.
    assert apply_owner_updates(bow_store)["replaced"] == 0
    assert run_upkeep(bow_store, today=date(2026, 10, 21))["owner_updates"] == {"replaced": 0}
    assert _row(bow_store, old["id"])["superseded_by"] is None
    bow_store.run_audit()
    pending = _conflicts(bow_store)
    assert len(pending) == 1 and set(json.loads(pending[0]["memory_ids"])) == {old["id"], new["id"]}
    with pytest.raises(ValueError, match="already undone"):
        bow_store.undo(receipt["ref"]["receipt_id"], viewer="robin")


def test_undo_refuses_when_the_older_rule_changed_again(bow_store: MemoryStore) -> None:
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    _owner_rule(bow_store, NEW_RULE, DAY2, "chat:2")
    receipt = bow_store.receipts(kind="owner_update", viewer="robin")["receipts"][0]
    bow_store.forget(old["id"], "No longer needed.", "robin")
    with pytest.raises(ValueError, match="changed again"):
        bow_store.undo(receipt["ref"]["receipt_id"], viewer="robin")


def test_upkeep_replaces_what_a_write_left_and_closes_the_open_card(
    bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("recallkeeper_mcp.owner_updates.apply_for_new_row", lambda store, mid: [])
    monkeypatch.setenv("RECALLKEEPER_OWNER_UPDATES", "1")
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    new = _owner_rule(bow_store, NEW_RULE, DAY2, "chat:2")
    assert _row(bow_store, old["id"])["superseded_by"] is None
    # A card an older version of the audit raised for this pair.
    fp = _fingerprint("conflict", [old["id"], new["id"]])
    bow_store._conn.execute(
        "INSERT INTO pending_review (fingerprint, flag_type, severity, memory_ids, summary, detail, "
        "status, created_at, last_seen_at) VALUES (?, 'conflict', 'high', ?, 's', '{}', 'pending', ?, ?)",
        (fp, json.dumps([old["id"], new["id"]]), DAY2, DAY2),
    )
    bow_store._conn.commit()
    out = run_upkeep(bow_store, today=date(2026, 10, 21))
    assert out["owner_updates"] == {"replaced": 1}
    assert _row(bow_store, old["id"])["superseded_by"] == new["id"]
    flag = bow_store._conn.execute("SELECT status, resolved_by FROM pending_review WHERE fingerprint = ?", (fp,)).fetchone()
    assert tuple(flag) == ("obsolete", "system")


def test_a_rule_changed_twice_becomes_a_chain(bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("recallkeeper_mcp.owner_updates.apply_for_new_row", lambda store, mid: [])
    a = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    b = _owner_rule(bow_store, NEW_RULE, DAY2, "chat:2")
    c = _owner_rule(
        bow_store, "Job search rule: minimum pay for a new role is $80,000 a year.",
        "2026-11-02T12:00:00+00:00", "chat:3",
    )
    assert apply_owner_updates(bow_store)["replaced"] == 2
    assert _row(bow_store, a["id"])["superseded_by"] == b["id"]
    assert _row(bow_store, b["id"])["superseded_by"] == c["id"]
    assert _row(bow_store, c["id"])["superseded_by"] is None


def test_is_owner_update_rules() -> None:
    older = {"id": "a", "effective_kind": "rule", "provenance": "owner_words", "created_at": DAY1}
    newer = {
        "id": "b", "effective_kind": "rule", "provenance": "owner_words", "created_at": DAY2,
        "written_by": "fleet",
    }
    assert is_owner_update(older, newer)
    # Only a writer the owner trusts to change a rule; a row with no recorded writer never.
    assert not is_owner_update(older, {**newer, "written_by": None})
    assert not is_owner_update(older, {**newer, "written_by": "nobody"})
    assert not is_owner_update(older, {**newer, "provenance": "bot_inferred"})
    assert not is_owner_update(older, {**newer, "effective_kind": "note"})
    assert not is_owner_update(older, {**newer, "created_at": DAY1_LATER})
    assert not is_owner_update({**older, "effective_kind": "fact"}, newer)
    assert is_owner_update({**older, "effective_kind": "note", "requested_kind": "decision"}, newer)
    assert is_owner_update({**older, "effective_kind": "preference"}, {**newer, "effective_kind": "decision"})
    assert not is_owner_update({**older, "sensitivity": "medical"}, newer)
    assert not is_owner_update(older, newer, {("a", "b")})


# ------------------------------------------------------------------ owner_quotes policy

QUOTER = ClientPolicy(
    client_id="pike", allowed_bots=frozenset({"pike"}), owner_words=False,
    sensitivity_read=frozenset(), write=True, tools_denied=frozenset(), owner_quotes=True,
)
PLAIN = ClientPolicy(
    client_id="pike", allowed_bots=frozenset({"pike"}), owner_words=False,
    sensitivity_read=frozenset(), write=True, tools_denied=frozenset(),
)


def test_owner_quotes_keeps_owner_words_only_with_a_source_ref() -> None:
    assert strip_owner_words_if_needed(QUOTER, "owner_words", "pike", "chat:42") == "owner_words"
    assert strip_owner_words_if_needed(QUOTER, "owner_words", "pike", None) == "bot_inferred"
    assert strip_owner_words_if_needed(QUOTER, "owner_words", "pike", "   ") == "bot_inferred"
    assert strip_owner_words_if_needed(PLAIN, "owner_words", "pike", "chat:42") == "bot_inferred"
    # It never lets a token write as the owner's own bot id.
    assert strip_owner_words_if_needed(QUOTER, None, "robin", "chat:42") == "bot_inferred"


def test_owner_quotes_parses_and_is_not_owner_level(tmp_path: Path) -> None:
    path = tmp_path / "pike.policy.json"
    path.write_text(json.dumps({"allowed_bots": ["pike"], "owner_quotes": True}), encoding="utf-8")
    policy = load_policy_json(path, "pike")
    assert policy.owner_quotes is True and policy.owner_words is False
    path.write_text(json.dumps({"allowed_bots": ["pike"], "owner_quotes": "yes"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_policy_json(path, "pike")
    from recallkeeper_mcp.client_policy import install_policies

    install_policies({"pike": QUOTER})
    assert owner_level("pike") is False


def test_issue_token_writes_owner_quotes_only_when_asked(tmp_path: Path) -> None:
    out = issue_token("pike", tokens_dir=tmp_path / "tokens", owner_quotes=True)
    assert json.loads(out["policy_file"].read_text())["owner_quotes"] is True
    out = issue_token("juno", tokens_dir=tmp_path / "tokens")
    assert "owner_quotes" not in json.loads(out["policy_file"].read_text())


def test_server_instructions_say_not_to_ask_about_a_change_of_mind() -> None:
    from recallkeeper_mcp.server import server_instructions

    text = server_instructions(owner="Robin")
    assert "If Robin changes their mind, supersede the old one without asking which is right." in text


# ------------------------------------------------- who may replace a rule on their own

REPLACER = ClientPolicy(
    client_id="pike", allowed_bots=frozenset({"pike"}), owner_words=False,
    sensitivity_read=frozenset(), write=True, tools_denied=frozenset(), owner_quotes=True,
    quotes_replace_rules=True,
)


def _quoted_rule(store: MemoryStore, text: str, when: str, client: str) -> dict:
    return store.remember_detailed(
        text, "rule", "pike", provenance="owner_words", source_ref="chat:quoted", created_at=when,
        subject="job search", client_id=client,
    )


def test_a_quoting_token_raises_a_card_instead_of_replacing_the_owner_rule(
    bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies

    monkeypatch.setenv("RECALLKEEPER_OWNER_UPDATES", "1")
    install_policies({"fleet": FLEET_DEFAULT, "quoter": QUOTER})
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    new = _quoted_rule(bow_store, NEW_RULE, DAY2, "quoter")
    assert _row(bow_store, new["id"])["provenance"] == "owner_words"
    assert _row(bow_store, old["id"])["superseded_by"] is None
    assert run_upkeep(bow_store, today=date(2026, 10, 21))["owner_updates"] == {"replaced": 0}
    assert _row(bow_store, old["id"])["superseded_by"] is None
    bow_store.run_audit()
    pending = _conflicts(bow_store)
    assert len(pending) == 1 and set(json.loads(pending[0]["memory_ids"])) == {old["id"], new["id"]}


def test_a_quoting_token_with_quotes_replace_rules_replaces_the_rule(bow_store: MemoryStore) -> None:
    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies

    install_policies({"fleet": FLEET_DEFAULT, "replacer": REPLACER})
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    new = _quoted_rule(bow_store, NEW_RULE, DAY2, "replacer")
    assert _row(bow_store, old["id"])["superseded_by"] == new["id"]


def test_a_rule_with_no_recorded_writer_never_replaces_on_its_own(
    bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECALLKEEPER_OWNER_UPDATES", "1")
    monkeypatch.setattr("recallkeeper_mcp.owner_updates.apply_for_new_row", lambda store, mid: [])
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    new = _owner_rule(bow_store, NEW_RULE, DAY2, "chat:2")
    # Rows from before written_by existed (or that an old migration labeled from their text).
    bow_store._conn.execute("UPDATE memories SET written_by = NULL WHERE id = ?", (new["id"],))
    bow_store._conn.commit()
    assert apply_owner_updates(bow_store)["replaced"] == 0
    assert _row(bow_store, old["id"])["superseded_by"] is None


def test_may_replace_owner_rules() -> None:
    from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies, may_replace_owner_rules

    install_policies({"fleet": FLEET_DEFAULT, "quoter": QUOTER, "replacer": REPLACER, "plain": PLAIN})
    assert may_replace_owner_rules("fleet") is True
    assert may_replace_owner_rules("replacer") is True
    assert may_replace_owner_rules("quoter") is False
    assert may_replace_owner_rules("plain") is False
    assert may_replace_owner_rules("unknown") is False
    assert may_replace_owner_rules(None) is False
    install_policies({})
    assert may_replace_owner_rules("fleet") is True  # the CLI without token files
    assert may_replace_owner_rules("replacer") is False


def test_quotes_replace_rules_parses_and_needs_owner_quotes(tmp_path: Path) -> None:
    path = tmp_path / "pike.policy.json"
    body = {"allowed_bots": ["pike"], "owner_quotes": True, "quotes_replace_rules": True}
    path.write_text(json.dumps(body), encoding="utf-8")
    policy = load_policy_json(path, "pike")
    assert policy.quotes_replace_rules is True and policy.owner_words is False
    path.write_text(json.dumps({"allowed_bots": ["pike"], "quotes_replace_rules": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="needs 'owner_quotes'"):
        load_policy_json(path, "pike")
    path.write_text(json.dumps({**body, "quotes_replace_rules": "yes"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_policy_json(path, "pike")
    path.write_text(json.dumps({"allowed_bots": ["pike"], "owner_quotes": True}), encoding="utf-8")
    assert load_policy_json(path, "pike").quotes_replace_rules is False


def test_issue_token_writes_quotes_replace_rules_only_with_owner_quotes(tmp_path: Path) -> None:
    from recallkeeper_mcp.token_admin import TokenError

    out = issue_token("pike", tokens_dir=tmp_path / "tokens", owner_quotes=True, quotes_replace_rules=True)
    assert json.loads(out["policy_file"].read_text())["quotes_replace_rules"] is True
    out = issue_token("juno", tokens_dir=tmp_path / "tokens", owner_quotes=True)
    assert "quotes_replace_rules" not in json.loads(out["policy_file"].read_text())
    with pytest.raises(TokenError, match="needs --owner-quotes"):
        issue_token("lark", tokens_dir=tmp_path / "tokens", quotes_replace_rules=True)


def test_cli_nightly_commands_load_the_token_policies(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from recallkeeper_mcp.cli import _install_token_policies
    from recallkeeper_mcp.client_policy import install_policies, may_replace_owner_rules

    tokens = tmp_path / "tokens"
    issue_token("pike", tokens_dir=tokens, owner_quotes=True, quotes_replace_rules=True)
    install_policies({})
    assert may_replace_owner_rules("pike") is False
    _install_token_policies(SimpleNamespace(token_file=tmp_path / "token", tokens_dir=tokens))
    assert may_replace_owner_rules("pike") is True


# ------------------------------------------------------- the nightly pass starts as a dry run

def test_nightly_owner_updates_is_a_dry_run_until_turned_on(
    bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("recallkeeper_mcp.owner_updates.apply_for_new_row", lambda store, mid: [])
    monkeypatch.delenv("RECALLKEEPER_OWNER_UPDATES", raising=False)
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    new = _owner_rule(bow_store, NEW_RULE, DAY2, "chat:2")
    out = run_upkeep(bow_store, today=date(2026, 10, 21))
    assert out["owner_updates"] == {"dry_run": True, "would_replace": 1}
    assert _row(bow_store, old["id"])["superseded_by"] is None
    assert bow_store.receipts(kind="owner_update", viewer="robin")["receipts"] == []
    monkeypatch.setenv("RECALLKEEPER_OWNER_UPDATES", "1")
    assert run_upkeep(bow_store, today=date(2026, 10, 21))["owner_updates"] == {"replaced": 1}
    assert _row(bow_store, old["id"])["superseded_by"] == new["id"]


def test_a_write_of_owner_words_still_replaces_without_the_nightly_switch(
    bow_store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RECALLKEEPER_OWNER_UPDATES", raising=False)
    old = _owner_rule(bow_store, OLD_RULE, DAY1, "chat:1")
    new = _owner_rule(bow_store, NEW_RULE, DAY2, "chat:2")
    assert _row(bow_store, old["id"])["superseded_by"] == new["id"]
