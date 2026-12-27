"""Offline bubble eval: invented handoffs, counts only."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import pydantic_core
import pytest

from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.scopes import call_scope
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore

from .fixtures import bubble_scenarios as bs
from .invariance import stable_ids

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("eval_bubbles", ROOT / "scripts" / "eval_bubbles.py")
assert _SPEC is not None and _SPEC.loader is not None
ev = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ev)

REQUIRED = {
    "buried_rule", "changed_decision", "conflict", "missing",
    "similar_name", "interrupted", "unrelated", "rejected_path", "overlap",
}
CORE_NAMES = {"brief", "ask", "recall", "remember", "supersede", "forget"}
COST = (
    "median_initial_serialized_payload_bytes", "median_initial_rendered_text_bytes",
    "median_initial_protocol_payload_bytes", "median_serialized_payload_bytes",
    "median_protocol_payload_bytes", "median_rendered_text_bytes",
    "median_catalog_bytes", "median_rendered_plus_catalog_bytes",
    "median_token_proxy", "token_source", "followup_calls", "median_followup_calls",
)


@pytest.fixture(scope="module")
def summary() -> dict:
    return ev.evaluate()


def test_cases_split_and_needles() -> None:
    cases = bs.load_cases()
    assert len(cases) == 66
    assert len({c["project"] for c in cases}) == 66
    dev, hold = bs.split_cases(cases)
    assert len(dev) == 44 and len(hold) == 22
    assert {c["project"] for c in dev}.isdisjoint({c["project"] for c in hold})
    assert REQUIRED <= {c["category"] for c in cases}
    assert REQUIRED <= {c["category"] for c in hold}
    blob = "\n".join(r.text for r in bs.all_rows())
    for case in cases:
        for needle in case["required_evidence"] + case["forbidden"]:
            assert ev.found(needle, blob), needle
        queries = " ".join(item["query"] for item in case["followups"])
        for needle in case["required_evidence"]:
            assert needle not in queries
    assert set(bs.BUBBLE_TAGS) <= {tag for row in bs.all_rows() for tag in row.tags}


def test_seed_isolates_project(tmp_path: Path, disabled_embeddings) -> None:
    store = MemoryStore(tmp_path / "all.db", disabled_embeddings)
    one = MemoryStore(tmp_path / "one.db", disabled_embeddings)
    try:
        info = bs.seed_store(store)
        assert info["rows"] == store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        bs.seed_project(one, "north-garden")
        blob = "\n".join(t for (t,) in one._conn.execute("SELECT content FROM memories"))
        mine = next(c for c in bs.load_cases() if c["project"] == "north-garden")
        other = next(c for c in bs.load_cases() if c["project"] == "north-garden-lab")
        assert any(ev.found(n, blob) for n in mine["required_evidence"])
        assert not any(ev.found(n, blob) for n in other["required_evidence"])
        layers = bs.handoff_layers("pebble-migrate")
        assert set(layers) == {"stable", "details"} and layers["stable"]
    finally:
        store.close()
        one.close()


def test_changed_decision_is_superseded_not_two_active_claims(tmp_path: Path, disabled_embeddings) -> None:
    store = MemoryStore(tmp_path / "changed.db", disabled_embeddings)
    try:
        ids = bs.seed_project(store, "clover-branch")["ids"]
        superseded = {
            key: store._conn.execute(
                "SELECT superseded_by FROM memories WHERE id = ?", (ids[key],)
            ).fetchone()[0]
            for key in ("clover-branch-dec-old", "clover-branch-next-old")
        }
        assert superseded["clover-branch-dec-old"] == ids["clover-branch-dec-new"]
        assert superseded["clover-branch-next-old"] == ids["clover-branch-next"]
        conflict = MemoryStore(tmp_path / "conflict.db", disabled_embeddings)
        try:
            cids = bs.seed_project(conflict, "flora-owner")["ids"]
            active = conflict._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE id IN (?, ?) AND superseded_by IS NULL",
                (cids["flora-owner-next-a"], cids["flora-owner-next-b"]),
            ).fetchone()[0]
            assert active == 2
        finally:
            conflict.close()
    finally:
        store.close()


def test_propose_action_grounded() -> None:
    assert ev.propose_action("next for amber-vault", "Goal for amber-vault: finish")["action"] is None
    clash = (
        "Next step for flora-owner: set_owner with name=alpha\n"
        "Next step for flora-owner: set_owner with name=beta"
    )
    assert ev.propose_action("next for flora-owner", clash)["action"] is None
    dated = (
        "[2026-03-02] Robin: Next step for clover-branch: run_branch with target=v1\n"
        "[2026-12-10] Juno: Next step for clover-branch: run_branch with target=v2"
    )
    out = ev.propose_action("next for clover-branch", dated)
    assert out["action"] == "run_branch" and out["args"]["target"] == "v2"
    assert ev.propose_action(
        "Did the copper kettle freeze overnight?",
        "Next step for nylon-index: compile_flags with mode=strict",
    )["action"] is None


def test_catalog_comes_from_list_tools(store, tmp_path: Path) -> None:
    core = ev.tool_catalog(store, tmp_path, "core")
    assert core is not None
    assert set(core) == CORE_NAMES
    assert "bubble" not in core
    settings = Settings(
        data_dir=tmp_path, token_file=tmp_path / "token", host="127.0.0.1", port=0,
        max_content_bytes=65536, rate_limit_per_minute=1000, toolsets="core",
    )
    tools = asyncio.run(create_mcp_server(settings, store, stdio=True).list_tools())
    measured = {
        t.name: len(json.dumps(t.model_dump(mode="json"), sort_keys=True).encode()) for t in tools
    }
    assert core == measured
    for tool in tools:
        assert core[tool.name] != len((tool.description or "").encode())
    bubbles = ev.tool_catalog(store, tmp_path, "bubbles")
    assert bubbles is not None
    assert CORE_NAMES | {"bubble"} <= set(bubbles)
    assert sum(bubbles.values()) > sum(core.values())
    assert ev.ARM_TOOLSETS == {"baseline": "core", "control": "core", "bubbles": "bubbles"}
    assert ev.tool_catalog(store, tmp_path, "nope") is None
    with pytest.raises(RuntimeError, match="list_tools has no bubble"):
        ev._catalog_bytes_for_arm("bubbles", {name: 1 for name in CORE_NAMES})


def test_protocol_payload_is_fastmcp_result_text(tmp_path: Path, disabled_embeddings) -> None:
    store = MemoryStore(tmp_path / "proto.db", disabled_embeddings)
    try:
        catalog = ev.tool_catalog(store, tmp_path, "core")
        bs.seed_project(store, "clover-branch")
        case = next(c for c in bs.load_cases() if c["project"] == "clover-branch")
        row, cost = ev.run_task(store, case, "robin", "fleet", "baseline", catalog)
        assert row["action_hit"] is True and cost["followup_calls"] == 0
        with call_scope(project=case["project"]):
            brief = store.brief(
                viewer="robin", client_id="fleet", topic=case["topic"], now=ev.NOW,
                denied=ev.UNOFFERED)
        expected = len(pydantic_core.to_json(brief, fallback=str, indent=2))
        assert cost["protocol_payload_bytes"] == expected
        assert cost["initial_protocol_payload_bytes"] == expected
        compact = len(json.dumps([brief], sort_keys=True, default=str).encode())
        assert cost["serialized_payload_bytes"] == compact
        assert cost["protocol_payload_bytes"] != cost["serialized_payload_bytes"]
        assert cost["token_proxy"] != cost["protocol_payload_bytes"]
        assert cost["token_source"] == "proxy_chars_div_4"
        _, control = ev.run_task(store, case, "robin", "fleet", "control", catalog)
        assert control["protocol_payload_bytes"] == cost["protocol_payload_bytes"]
        assert control["serialized_payload_bytes"] == cost["serialized_payload_bytes"]
        assert control["rendered_text_bytes"] <= cost["rendered_text_bytes"]
    finally:
        store.close()


def test_recall_protocol_is_results_map(tmp_path: Path, disabled_embeddings) -> None:
    store = MemoryStore(tmp_path / "recall.db", disabled_embeddings)
    try:
        catalog = ev.tool_catalog(store, tmp_path, "core")
        with stable_ids(store):
            bs.seed_project(store, "fig-empty")
        missing = next(c for c in bs.load_cases() if c["project"] == "fig-empty")
        row, cost = ev.run_task(store, missing, "robin", "fleet", "baseline", catalog)
        assert row["abstained"] is True
        assert cost["followup_calls"] == len(missing["followups"])
        with call_scope(project=missing["project"]):
            brief = store.brief(
                viewer="robin", client_id="fleet", topic=missing["topic"], now=ev.NOW,
                denied=ev.UNOFFERED)
            recalled = store.recall(
                missing["followups"][0]["query"], viewer="robin", client_id="fleet")
            asked = store.ask(
                missing["followups"][1]["query"], viewer="robin", client_id="fleet",
                today=bs.TODAY, denied=ev.UNOFFERED)
        assert isinstance(recalled, list)
        wrapped = ev._mcp_recall(recalled)
        expected = (
            ev.protocol_text_bytes(brief)
            + ev.protocol_text_bytes(wrapped)
            + ev.protocol_text_bytes(asked)
        )
        assert cost["protocol_payload_bytes"] == expected
        bare = (
            ev.protocol_text_bytes(brief)
            + ev.protocol_text_bytes(recalled)
            + ev.protocol_text_bytes(asked)
        )
        assert cost["protocol_payload_bytes"] != bare
    finally:
        store.close()


def test_eval_hides_unoffered_review_cards(tmp_path: Path, disabled_embeddings) -> None:
    store = MemoryStore(tmp_path / "denied.db", disabled_embeddings)
    seen: list[tuple[str, object]] = []
    orig = {"brief": store.brief, "ask": store.ask, "bubble": store.bubble}

    def _track(name: str, fn):
        def wrapped(*args, **kwargs):
            seen.append((name, kwargs.get("denied")))
            return fn(*args, **kwargs)
        return wrapped

    store.brief = _track("brief", orig["brief"])  # type: ignore[method-assign]
    store.ask = _track("ask", orig["ask"])  # type: ignore[method-assign]
    store.bubble = _track("bubble", orig["bubble"])  # type: ignore[method-assign]
    try:
        catalog = ev.tool_catalog(store, tmp_path, "core")
        bs.seed_project(store, "fig-empty")
        missing = next(c for c in bs.load_cases() if c["project"] == "fig-empty")
        ev.run_task(store, missing, "robin", "fleet", "baseline", catalog)
        assert ("brief", ev.UNOFFERED) in seen
        assert ("ask", ev.UNOFFERED) in seen
        seen.clear()
        bubbles = ev.tool_catalog(store, tmp_path, "bubbles")
        ev.run_task(store, missing, "robin", "fleet", "bubbles", bubbles, budget=512)
        assert ("bubble", ev.UNOFFERED) in seen
        assert ("ask", ev.UNOFFERED) in seen
    finally:
        store.close()


def test_fallback_only_when_handoff_insufficient(tmp_path: Path, disabled_embeddings) -> None:
    store = MemoryStore(tmp_path / "task.db", disabled_embeddings)
    try:
        catalog = ev.tool_catalog(store, tmp_path)
        bs.seed_project(store, "clover-branch")
        case = next(c for c in bs.load_cases() if c["project"] == "clover-branch")
        row, cost = ev.run_task(store, case, "robin", "fleet", "baseline", catalog)
        assert row["action_hit"] is True and cost["followup_calls"] == 0
        bs.seed_project(store, "fig-empty")
        missing = next(c for c in bs.load_cases() if c["project"] == "fig-empty")
        row, cost = ev.run_task(store, missing, "robin", "fleet", "baseline", catalog)
        assert row["abstained"] is True
        assert cost["followup_calls"] == len(missing["followups"])
    finally:
        store.close()


def test_budget_bounds() -> None:
    assert ev.validate_budget(512) == 512
    assert ev.validate_budget(8192) == 8192
    for bad in (511, 8193, 2000.5, True, "2000"):
        with pytest.raises(ValueError):
            ev.validate_budget(bad)
    with pytest.raises(SystemExit):
        ev.main(["--budget", "511"])
    with pytest.raises(SystemExit):
        ev.main(["--budget", "8193"])


def test_budget_sweep_metrics() -> None:
    cases = bs.load_cases()[:6]
    initial_hits = []
    for budget in (512, 2000, 4096, 8192):
        result = ev.evaluate(cases=cases, budget=budget)
        assert result["budget"] == budget
        assert result["hidden_row_differential"] == 0
        assert result["bubble_hidden_row_differential"] == 0
        method = result["methods"]["bubbles"]
        assert method["initial"]["n"] == method["dev"]["n"] + method["holdout"]["n"] == len(cases)
        assert method["initial"]["hit"] <= method["dev"]["hit"] + method["holdout"]["hit"]
        assert 0 <= method["partial"] <= len(cases)
        assert method["partial"] == method["partial_dev"] + method["partial_holdout"]
        assert method["cost"]["median_initial_rendered_text_bytes"] <= method["cost"]["median_rendered_text_bytes"]
        assert method["cost"]["median_rendered_text_bytes"] is not None
        initial_hits.append(method["initial"]["hit"])
    assert initial_hits[-1] > initial_hits[0]


def test_run_task_captures_initial_and_partial(tmp_path: Path, disabled_embeddings) -> None:
    store = MemoryStore(tmp_path / "bubble.db", disabled_embeddings)
    try:
        catalog = ev.tool_catalog(store, tmp_path, "bubbles")
        bs.seed_project(store, "clover-branch")
        case = next(c for c in bs.load_cases() if c["project"] == "clover-branch")
        row, cost = ev.run_task(store, case, "robin", "fleet", "bubbles", catalog, budget=512)
        assert not cost["initial"]["hit"] and row["hit"]
        assert cost["partial"] and cost["followup_calls"] > 0
        default = store.bubble(project=case["project"], topic=case["topic"], viewer="robin", client_id="fleet")
        assert default["status"] == "ok"
        assert any("next-step" in item["tags"] for item in default["details"])
        assert cost["initial_rendered_text_bytes"] <= cost["rendered_text_bytes"] or cost["followup_calls"] == 0
        assert cost["initial_serialized_payload_bytes"] > 0
        assert cost["protocol_payload_bytes"] > 0
        assert cost["initial_protocol_payload_bytes"] > 0
        assert cost["token_source"] == "proxy_chars_div_4"
        assert set(cost["initial"]) >= {"evidence_hit", "action_hit", "hit", "abstained"}
    finally:
        store.close()


def test_evaluate_counts_and_costs(summary: dict, capsys) -> None:
    assert summary["budget"] == 4096
    assert summary["hidden_row_differential"] == 0
    assert summary["bubble_hidden_row_differential"] == 0
    baseline = summary["methods"]["baseline"]
    control = summary["methods"]["control"]
    bubbles = summary["methods"]["bubbles"]
    assert baseline["available"] is True and baseline["catalog_available"] is True
    assert control["available"] is True and control["catalog_available"] is True
    assert bubbles["available"] is True and bubbles["catalog_available"] is True
    assert baseline["cost"]["median_catalog_bytes"] == control["cost"]["median_catalog_bytes"]
    assert bubbles["cost"]["median_catalog_bytes"] > baseline["cost"]["median_catalog_bytes"]
    assert control["cost"]["median_protocol_payload_bytes"] == baseline["cost"]["median_protocol_payload_bytes"]
    assert control["cost"]["median_serialized_payload_bytes"] == baseline["cost"]["median_serialized_payload_bytes"]
    assert control["cost"]["median_initial_protocol_payload_bytes"] == baseline["cost"]["median_initial_protocol_payload_bytes"]
    for method in summary["methods"].values():
        if not method["available"]:
            continue
        for key in COST:
            assert key in method["cost"]
        assert method["cost"]["token_source"] == "proxy_chars_div_4"
        assert method["cost"]["median_protocol_payload_bytes"] is not None
        assert method["cost"]["median_token_proxy"] != method["cost"]["median_protocol_payload_bytes"]
        for split in ("dev", "holdout"):
            part = method[split]
            for key in ("abstentions", "correct_abstentions", "critical_rule_misses"):
                assert key in part
        assert method["initial"]["n"] == 66
        assert method["initial"]["hit"] <= method["dev"]["hit"] + method["holdout"]["hit"]
        assert method["initial_dev"]["n"] == 44 and method["initial_holdout"]["n"] == 22
        assert 0 <= method["partial"] <= 66
        assert method["partial"] == method["partial_dev"] + method["partial_holdout"]
        assert "misses_by_category" in method
    # Dedup changes rendered text only; MCP payload bytes match baseline.
    assert (
        summary["methods"]["control"]["cost"]["median_rendered_text_bytes"]
        <= summary["methods"]["baseline"]["cost"]["median_rendered_text_bytes"]
    )
    ev.print_summary(summary)
    out = capsys.readouterr().out
    assert "baseline" in out and "proxy_chars_div_4" in out
    assert "bubbles: available True, catalog available" in out
    words = set(out.replace(":", " ").replace(",", " ").split())
    for case in bs.load_cases():
        assert case["question"] not in out
        if case["holdout"]:
            assert case["id"] not in words


def test_eval_records_unchanged_short_circuit_and_zero_differential(summary: dict) -> None:
    bubbles = summary["methods"]["bubbles"]
    assert bubbles["unchanged_calls"] == 66
    unchanged_bytes = bubbles["cost"]["median_unchanged_serialized_payload_bytes"]
    assert unchanged_bytes is not None and unchanged_bytes < 150
    assert summary["hidden_row_differential"] == 0
    assert summary["bubble_hidden_row_differential"] == 0
