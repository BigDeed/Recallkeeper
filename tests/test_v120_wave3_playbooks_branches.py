"""Tests for v1.2.0 Wave 3A: playbooks, branch overlays, blocked-by readiness, and promotion."""

from __future__ import annotations

import json

import pytest

from recallkeeper_mcp import bubbles, playbooks, store_bubbles
from recallkeeper_mcp.scopes import ScopeError, WriteScope
from recallkeeper_mcp.store import MemoryStore


def _add_feedback(store: MemoryStore, memory_id: str, rating: str, count: int = 1) -> None:
    for i in range(count):
        store._conn.execute(
            "INSERT INTO feedback (created_at, rating, about, confidence, memory_id, note, written_by) "
            "VALUES ('2026-06-01T00:00:00+00:00', ?, 'recall', 'sure', ?, ?, 'fleet')",
            (rating, memory_id, f"fb-{rating}-{i}"),
        )
    store._conn.commit()


def test_split_project_branch_validation() -> None:
    assert bubbles.split_project_branch("myproj") == ("myproj", None)
    assert bubbles.split_project_branch("MyProj@Feat/OAuth_v1.2") == ("myproj", "feat/oauth_v1.2")

    for bad in (
        "",
        "   ",
        "myproj@",
        "@feat",
        "myproj@a@b",
        "myproj@feat branch",
        "myproj@../escape",
        "myproj@/leading",
        "myproj@trailing/",
        "myproj@a//b",
        "myproj@bad\nname",
    ):
        with pytest.raises(ScopeError):
            bubbles.split_project_branch(bad)


def test_playbooks_crud_feedback_ranking_and_demotion(store: MemoryStore) -> None:
    good = playbooks.create_playbook(
        store,
        slug="deploy-canary",
        title="Canary Deploy Runbook",
        trigger="deploy canary rollback",
        steps=["Deploy 10% traffic", "Check error budget", "Promote to 100%"],
        verification="Error rate stays below 0.5%",
        project="svc-alpha",
        source_bot="robin",
    )
    bad = playbooks.create_playbook(
        store,
        slug="deploy-legacy",
        title="Legacy Deploy Runbook",
        trigger="deploy canary rollback",
        steps=["SSH into host", "Restart process manually"],
        project="svc-alpha",
        source_bot="robin",
    )
    shared = playbooks.create_playbook(
        store,
        slug="oncall-page",
        title="Shared Oncall Paging",
        trigger="paging outage",
        steps=["Acknowledge alert", "Open incident channel"],
        source_bot="robin",
    )
    # Attach applies-to-svc-alpha on shared playbook.
    store._conn.execute(
        "UPDATE memories SET tags = ? WHERE id = ?",
        (json.dumps([*shared["tags"], "applies-to-svc-alpha"]), shared["id"]),
    )
    store._conn.commit()

    _add_feedback(store, good["id"], "right", count=4)
    _add_feedback(store, bad["id"], "wrong", count=4)

    listed = playbooks.list_playbooks(store, project="svc-alpha", viewer="robin")
    by_slug = {p["slug"]: p for p in listed}
    assert {"deploy-canary", "deploy-legacy", "oncall-page"} <= set(by_slug)
    assert by_slug["deploy-canary"]["win_rate"] > 0.8
    assert by_slug["deploy-legacy"]["win_rate"] < 0.25

    matched = playbooks.match_playbooks(
        store, "How do we deploy canary rollback safely?", project="svc-alpha", viewer="robin"
    )
    assert [m["slug"] for m in matched[:2]] == ["deploy-canary", "deploy-legacy"]
    assert matched[0]["match_score"] > matched[1]["match_score"]
    assert "Deploy 10% traffic" in matched[0]["steps"]
    assert matched[0]["verification"] == "Error rate stays below 0.5%"


def test_bubble_branch_isolation_singleton_override_and_cursors(store: MemoryStore) -> None:
    store.remember(
        "Base goal: ship v1.2",
        kind="fact",
        source_bot="robin",
        tags=["goal"],
        write_scope=WriteScope("project", "myproj"),
        created_at="2026-06-01T10:00:00+00:00",
    )
    store.remember(
        "Base current state: stable main",
        kind="fact",
        source_bot="robin",
        tags=["current-state"],
        write_scope=WriteScope("project", "myproj"),
        created_at="2026-06-01T11:00:00+00:00",
    )
    store.remember(
        "Branch goal: finish oauth pkce",
        kind="fact",
        source_bot="robin",
        tags=["goal", "branch:feat/oauth"],
        write_scope=WriteScope("project", "myproj"),
        created_at="2026-06-02T10:00:00+00:00",
    )
    store.remember(
        "Branch note: rotate test key",
        kind="fact",
        source_bot="robin",
        tags=["branch:feat/oauth"],
        write_scope=WriteScope("project", "myproj"),
        created_at="2026-06-02T11:00:00+00:00",
    )

    base = store.bubble(project="myproj", topic="oauth", viewer="robin", client_id="fleet")
    feat = store.bubble(project="myproj@feat/oauth", topic="oauth", viewer="robin", client_id="fleet")

    # BubbleV1 shape stays strictly unchanged.
    assert set(base.keys()) == {"version", "status", "core", "details", "follow_up", "mode", "cursor"}
    assert set(feat.keys()) == {"version", "status", "core", "details", "follow_up", "mode", "cursor"}
    assert base["cursor"] != feat["cursor"]

    base_texts = [item["text"] for item in base["details"]]
    feat_texts = [item["text"] for item in feat["details"]]
    assert "Base goal: ship v1.2" in base_texts
    assert "Base current state: stable main" in base_texts
    assert all("Branch " not in t for t in base_texts)

    # Branch overrides the singleton `goal` while keeping base `current-state`.
    assert "Branch goal: finish oauth pkce" in feat_texts
    assert "Base goal: ship v1.2" not in feat_texts
    assert "Base current state: stable main" in feat_texts
    assert "Branch note: rotate test key" in feat_texts

    # A second goal on the same branch supersedes only that branch's prior goal;
    # a branch next-step does not warn about a base next-step.
    store.remember(
        "Base next step: tag release",
        kind="fact",
        source_bot="robin",
        tags=["next-step"],
        write_scope=WriteScope("project", "myproj"),
        created_at="2026-06-01T12:00:00+00:00",
    )
    branch_step = store.remember_detailed(
        "Branch next step: add pkce tests",
        kind="fact",
        source_bot="robin",
        tags=["next-step", "branch:feat/oauth"],
        write_scope=WriteScope("project", "myproj"),
        created_at="2026-06-02T12:00:00+00:00",
    )
    assert all("already has an active next-step" not in w for w in branch_step["warnings"])
    branch_goal_2 = store.remember_detailed(
        "Branch goal: ship oauth pkce + refresh",
        kind="fact",
        source_bot="robin",
        tags=["goal", "branch:feat/oauth"],
        write_scope=WriteScope("project", "myproj"),
        created_at="2026-06-03T10:00:00+00:00",
    )
    assert any("superseded prior active goal" in w for w in branch_goal_2["warnings"])
    base_after = store.bubble(project="myproj", topic="oauth", viewer="robin", client_id="fleet")
    assert "Base goal: ship v1.2" in [item["text"] for item in base_after["details"]]


def test_bubble_blocked_by_readiness_and_playbook_trigger_injection(store: MemoryStore) -> None:
    store.remember(
        "Waiting on IAM approval from security",
        kind="fact",
        source_bot="robin",
        tags=["blocker", "blocker:iam-gate"],
        write_scope=WriteScope("project", "ops-app"),
        created_at="2026-06-01T10:00:00+00:00",
    )
    store.remember(
        "Deploy new worker fleet",
        kind="fact",
        source_bot="robin",
        tags=["next-step", "blocked-by:iam-gate"],
        write_scope=WriteScope("project", "ops-app"),
        created_at="2026-06-02T12:00:00+00:00",
    )
    store.remember(
        "Write unit tests for queue consumer",
        kind="fact",
        source_bot="robin",
        tags=["next-step", "step:unit-tests"],
        write_scope=WriteScope("project", "ops-app"),
        created_at="2026-06-02T10:00:00+00:00",
    )
    store.remember(
        "Run integration smoke suite",
        kind="fact",
        source_bot="robin",
        tags=["next-step", "blocked-by:unit-tests"],
        write_scope=WriteScope("project", "ops-app"),
        created_at="2026-06-02T11:00:00+00:00",
    )

    good_pb = playbooks.create_playbook(
        store,
        slug="queue-restart",
        title="Queue Restart Procedure",
        trigger="queue consumer",
        steps=["Drain inflight jobs", "Restart worker pods"],
        project="ops-app",
        source_bot="robin",
    )
    bad_pb = playbooks.create_playbook(
        store,
        slug="queue-bad",
        title="Outdated Queue Procedure",
        trigger="queue consumer",
        steps=["Drop queue table"],
        project="ops-app",
        source_bot="robin",
    )
    _add_feedback(store, bad_pb["id"], "wrong", count=3)

    bub = store.bubble(project="ops-app", topic="queue consumer", viewer="robin", client_id="fleet")
    texts = [item["text"] for item in bub["details"]]
    by_text = {item["text"]: item for item in bub["details"]}

    # Matching good playbook injected; demoted playbook (wrong > right + 1) skipped.
    assert any(good_pb["title"] in t for t in texts)
    assert all(bad_pb["title"] not in t for t in texts)

    # Unblocked next-step precedes both blocked next-steps, which carry unresolved=True.
    idx_unblocked = texts.index("Write unit tests for queue consumer")
    idx_blocked_iam = texts.index("Deploy new worker fleet")
    idx_blocked_step = texts.index("Run integration smoke suite")
    assert idx_unblocked < idx_blocked_iam
    assert idx_unblocked < idx_blocked_step
    assert by_text["Write unit tests for queue consumer"]["unresolved"] is False
    assert by_text["Deploy new worker fleet"]["unresolved"] is True
    assert by_text["Run integration smoke suite"]["unresolved"] is True


def test_promote_branch_dry_run_live_and_receipt(store: MemoryStore) -> None:
    base_goal = store.remember(
        "Base goal v1",
        kind="fact",
        source_bot="robin",
        tags=["goal"],
        write_scope=WriteScope("project", "proj-p"),
        created_at="2026-06-01T10:00:00+00:00",
    )
    branch_goal = store.remember(
        "Branch goal v2",
        kind="fact",
        source_bot="robin",
        tags=["goal", "branch:feat/v2"],
        write_scope=WriteScope("project", "proj-p"),
        created_at="2026-06-02T10:00:00+00:00",
    )

    dry = store_bubbles.promote_branch(
        store, project="proj-p", branch="feat/v2", source_bot="robin", dry_run=True
    )
    assert dry["dry_run"] is True
    assert dry["promoted"] == 1
    assert dry["superseded_base"] == 1
    assert dry["receipt_key"] is None
    # Nothing mutated on dry-run.
    base_before = store.bubble(project="proj-p", topic="", viewer="robin", client_id="fleet")
    assert [i["text"] for i in base_before["details"]] == ["Base goal v1"]

    live = store_bubbles.promote_branch(
        store, project="proj-p", branch="feat/v2", source_bot="robin", dry_run=False
    )
    assert live["dry_run"] is False
    assert live["promoted"] == 1
    assert live["superseded_base"] == 1
    assert live["receipt_key"] is not None

    # Base bubble now contains promoted goal v2 without branch tag; old rows superseded.
    base_after = store.bubble(project="proj-p", topic="", viewer="robin", client_id="fleet")
    assert [i["text"] for i in base_after["details"]] == ["Branch goal v2"]
    assert all(not t.startswith("branch:") for t in base_after["details"][0]["tags"])

    old_base_row = store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (base_goal,)).fetchone()
    old_branch_row = store._conn.execute("SELECT superseded_by FROM memories WHERE id = ?", (branch_goal,)).fetchone()
    new_id = live["items"][0]["new_id"]
    assert old_base_row[0] == new_id
    assert old_branch_row[0] == new_id

    receipt = store._conn.execute(
        "SELECT kind, ref FROM auto_changes WHERE key = ?", (live["receipt_key"],)
    ).fetchone()
    assert receipt is not None
    assert receipt[0] == "branch_promoted"
    assert json.loads(receipt[1])["branch"] == "feat/v2"


def test_exact_dup_content_isolated_by_branch(store: MemoryStore) -> None:
    base_id = store.remember(
        "Current state: deploying oauth",
        kind="note",
        source_bot="robin",
        tags=["current-state"],
        write_scope=WriteScope("project", "dup-proj"),
    )
    br_id = store.remember(
        "Current state: deploying oauth",
        kind="note",
        source_bot="robin",
        tags=["current-state", "branch:feat"],
        write_scope=WriteScope("project", "dup-proj"),
    )
    assert base_id != br_id
    base_row = store._conn.execute("SELECT tags FROM memories WHERE id = ?", (base_id,)).fetchone()
    br_row = store._conn.execute("SELECT tags FROM memories WHERE id = ?", (br_id,)).fetchone()
    assert json.loads(base_row[0]) == ["current-state"]
    assert json.loads(br_row[0]) == ["current-state", "branch:feat"]
    base_bub = store.bubble(project="dup-proj", topic="oauth", viewer="robin", client_id="fleet")
    assert "Current state: deploying oauth" in [i["text"] for i in base_bub["details"]]

    ba = store.remember(
        "Retry token refresh with backoff",
        kind="note",
        source_bot="robin",
        tags=["next-step", "branch:a"],
        write_scope=WriteScope("project", "dup-proj"),
    )
    bb = store.remember(
        "Retry token refresh with backoff",
        kind="note",
        source_bot="robin",
        tags=["next-step", "branch:b"],
        write_scope=WriteScope("project", "dup-proj"),
    )
    assert ba != bb
    ba_tags = json.loads(store._conn.execute("SELECT tags FROM memories WHERE id = ?", (ba,)).fetchone()[0])
    bb_tags = json.loads(store._conn.execute("SELECT tags FROM memories WHERE id = ?", (bb,)).fetchone()[0])
    assert ba_tags == ["next-step", "branch:a"]
    assert bb_tags == ["next-step", "branch:b"]
