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
