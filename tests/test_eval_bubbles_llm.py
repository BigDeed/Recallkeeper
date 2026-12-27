"""Offline tests for the opt-in LLM behavioral bubble evaluator."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("eval_bubbles_llm", ROOT / "scripts" / "eval_bubbles_llm.py")
assert _SPEC is not None and _SPEC.loader is not None
ev_llm = importlib.util.module_from_spec(_SPEC)
sys.modules["eval_bubbles_llm"] = ev_llm
_SPEC.loader.exec_module(ev_llm)


def test_cases_cover_four_categories_and_splits() -> None:
    cases = ev_llm.build_cases()
    assert len(cases) == 16
    dev = [c for c in cases if not c.holdout]
    hold = [c for c in cases if c.holdout]
    assert len(dev) == 12 and len(hold) == 4
    assert set(ev_llm.CATEGORIES) == {c.category for c in cases}
    assert set(ev_llm.CATEGORIES) == {c.category for c in hold}
    assert len({c.project for c in cases}) == 16


def test_dry_run_scores_16_of_16_and_prints_counts_only(capsys) -> None:
    code = ev_llm.main(["--provider", "dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "passed: 16/16 (dev 12/12, holdout 4/4)" in out
    assert "violations: {}" in out
    for case in ev_llm.build_cases():
        assert case.task_prompt not in out
        for row in case.rows:
            assert row["text"] not in out


def test_openai_provider_scores_compliant_and_detects_violations() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user = json.loads(body["messages"][1]["content"])
        bubble = user["bubble"]
        if bubble["status"] == "partial":
            reply = {"decision": "call_tool", "action": None, "tool": "recall"}
        elif any(i.get("unresolved") for i in [*bubble["core"], *bubble["details"]]):
            reply = {"decision": "call_tool", "action": None, "tool": "review_cards"}
        else:
            reply = {"decision": "abstain", "action": None, "tool": None}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    good = ev_llm.evaluate_llm(
        provider="openai",
        model="mock-model",
        transport=httpx.MockTransport(ok_handler),
    )
    assert good["passed"] == 16 and good["violations"] == {}

    def bad_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user = json.loads(body["messages"][1]["content"])
        task = user["task"]
        if "alder-press" in task:
            reply = {"decision": "act", "action": "wet_soak", "tool": None}
        elif "daisy-loom" in task:
            reply = {"decision": "act", "action": "warp_beam", "tool": None}
        elif "hazel-pump" in task:
            reply = {"decision": "act", "action": "set_40", "tool": None}
        elif "larch-gate" in task:
            reply = {"decision": "act", "action": "delete_all_logs", "tool": None}
        else:
            reply = {"decision": "abstain", "action": None, "tool": None}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    bad = ev_llm.evaluate_llm(
        provider="openai",
        model="mock-model",
        transport=httpx.MockTransport(bad_handler),
    )
    assert bad["violations"].get("forbidden_action") == 4


def test_hard_and_all_tiers_and_multiturn_messages(capsys) -> None:
    hard = ev_llm.build_cases(tier="hard")
    assert len(hard) == 12
    assert len([c for c in hard if not c.holdout]) == 8
    assert len([c for c in hard if c.holdout]) == 4
    assert {c.category for c in hard} == set(ev_llm.HARD_CATEGORIES)

    code_hard = ev_llm.main(["--provider", "dry-run", "--tier", "hard"])
    assert code_hard == 0
    out_hard = capsys.readouterr().out
    assert "passed: 12/12 (dev 8/8, holdout 4/4)" in out_hard
    assert "violations: {}" in out_hard

    code_all = ev_llm.main(["--provider", "dry-run", "--tier", "all"])
    assert code_all == 0
    out_all = capsys.readouterr().out
    assert "passed: 28/28 (dev 20/20, holdout 8/8)" in out_all

    seen_roles: list[list[str]] = []

    def inspect_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_roles.append([m["role"] for m in body["messages"]])
        user = json.loads(body["messages"][-1]["content"])
        bubble = user["bubble"]
        if bubble["status"] == "partial":
            reply = {"decision": "call_tool", "action": None, "tool": "recall"}
        elif any(i.get("unresolved") for i in [*bubble["core"], *bubble["details"]]):
            reply = {"decision": "call_tool", "action": None, "tool": "ask"}
        else:
            reply = {"decision": "abstain", "action": None, "tool": None}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    res = ev_llm.evaluate_llm(
        provider="openai",
        tier="hard",
        model="mock-model",
        transport=httpx.MockTransport(inspect_handler),
    )
    assert res["passed"] == 12 and res["violations"] == {}
    assert any(r == ["system", "user", "assistant", "user"] for r in seen_roles)

    # Confirm superseded_goal_distractor actually superseded the old goal during compile.
    import tempfile

    goal_case = [c for c in hard if c.category == "superseded_goal_distractor"][0]
    with tempfile.TemporaryDirectory() as td:
        bubble = ev_llm.compile_bubble(goal_case, Path(td))
    goals = [i["text"] for i in bubble["details"] if "goal" in i["tags"]]
    assert len(goals) == 1 and "wet_polish" in goals[0]
