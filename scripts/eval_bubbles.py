#!/usr/bin/env python3
"""Run invented project handoffs through brief (plus scripted fallbacks), a line-dedup
control, and store.bubble. Prints counts only: never a question, memory or
answer-key text. Temporary stores only, with the invented test profile forced before any
package import. Costs are local measurements, not wire or token truth: serialized payload
bytes and protocol payload bytes are the MCP results (recall as {"results": list}); the
control's MCP payload matches baseline, and dedup changes rendered text only. Catalog bytes
come from FastMCP.list_tools per arm. Any token figure is a separate char/4 proxy over
catalog plus rendered text.
"""
from __future__ import annotations
import argparse
import asyncio
import dataclasses
import json
import os
import re
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pydantic_core

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
os.environ["RECALLKEEPER_PROFILE"] = str(ROOT / "tests" / "fixtures" / "profile.toml")

from recallkeeper_mcp.bubbles import DEFAULT_BUDGET, MAX_BUDGET, MIN_BUDGET
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.scopes import call_scope
from recallkeeper_mcp.server import create_mcp_server
from recallkeeper_mcp.store import MemoryStore
from recallkeeper_mcp.toolsets import ToolsetError
from tests.fixtures.bubble_scenarios import OWNER_VIEWER, RESTRICTED_BOT, TODAY, load_cases, seed_store
from tests.invariance import stable_ids
from tests.test_audit import BowEmbeddings

NOW = datetime(TODAY.year, TODAY.month, TODAY.day, 12, 0, tzinfo=timezone.utc)
RESTRICTED = dataclasses.replace(
    FLEET_DEFAULT, client_id="restricted",
    allowed_bots=frozenset({RESTRICTED_BOT}), owner_words=False, sensitivity_read=frozenset(),
)
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_NEXT = re.compile(
    r"(?:\[(\d{4}-\d{2}-\d{2})\]\s+\S+:\s*)?Next step for [\w.-]+:\s+(\w+)(?: with ([^\n]+))?",
    re.IGNORECASE,
)
_STOP = frozenset(
    "the a an for of to on in is was are be it this that what which who how when where why "
    "next step after given did should i we you they do does standing rule latest decision "
    "resume failed attempt status about with without not no yes overnight last night report".split()
)

def validate_budget(budget: int) -> int:
    if isinstance(budget, bool) or not isinstance(budget, int) or not MIN_BUDGET <= budget <= MAX_BUDGET:
        raise ValueError(f"budget must be an integer in {MIN_BUDGET}..{MAX_BUDGET}, got {budget!r}")
    return budget


def _budget_arg(value: str) -> int:
    try:
        return validate_budget(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def found(needle: str, text: str) -> bool:
    """Whole-word match. A needle with a capital letter must match its case."""
    flags = 0 if any(c.isupper() for c in needle) else re.IGNORECASE
    return re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", text, flags) is not None

def propose_action(question: str, evidence_text: str) -> dict[str, Any]:
    """Extract a next-step from evidence only. No case expect fields."""
    abstain = {"action": None, "args": {}, "abstain": True}
    hits: list[tuple[str | None, str, str, dict[str, str], str]] = []
    for match in _NEXT.finditer(evidence_text):
        proj = re.search(r"Next step for (\S+):", match.group(0), re.I)
        hits.append((match.group(1), match.group(2), proj.group(1) if proj else "",
                     dict(re.findall(r"(\w+)=(\S+)", match.group(3) or "")), match.group(0)))
    if not hits:
        return abstain
    named = sorted({h[2] for h in hits if h[2]}, key=len, reverse=True)
    chosen = next((p for p in named if p in question), None)
    if chosen is not None:
        hits = [h for h in hits if h[2] == chosen]
    if not hits:
        return abstain
    qwords = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in _STOP}
    overlapping = [h for h in hits if qwords & set(re.findall(r"[a-z0-9]+", h[4].lower()))]
    if qwords and not overlapping:
        return abstain
    hits = overlapping or hits
    dated = [h for h in hits if h[0]]
    latest = max((h[0] for h in dated), default=None)
    top = [h for h in dated if h[0] == latest] if latest else hits
    if len({(h[1], tuple(sorted(h[3].items()))) for h in top}) > 1:
        return abstain
    return {"action": top[0][1], "args": top[0][3], "abstain": False}

ARM_TOOLSETS = {"baseline": "core", "control": "core", "bubbles": "bubbles"}
# Core and bubbles do not register review_cards, matching server.py `hidden`.
UNOFFERED = frozenset({"review_cards"})


def protocol_text_bytes(payload: Any) -> int:
    """UTF-8 size of FastMCP unstructured CallToolResult text for one tool return value."""
    if isinstance(payload, str):
        return len(payload.encode("utf-8"))
    return len(pydantic_core.to_json(payload, fallback=str, indent=2))


def tool_catalog(
    store: MemoryStore, data_dir: Path, toolsets: str = "core",
) -> dict[str, int] | None:
    """Serialized bytes of each tool definition a client receives, by name, from
    FastMCP.list_tools on a stdio server with temporary Settings for this toolset:
    no port is bound and no token file is read. baseline and control measure core
    (six tools). The bubbles arm measures core plus the optional bubbles group.
    An unknown toolset is None, never a docstring estimate. A registered group that
    fails to list its tools is an error, not a silent fallback."""
    settings = Settings(
        data_dir=data_dir, token_file=data_dir / "token", host="127.0.0.1", port=0,
        max_content_bytes=65536, rate_limit_per_minute=1000, toolsets=toolsets,
    )
    try:
        _ = settings.tools
    except ToolsetError:
        return None
    tools = asyncio.run(create_mcp_server(settings, store, stdio=True).list_tools())
    catalog = {t.name: len(json.dumps(t.model_dump(mode="json"), sort_keys=True).encode()) for t in tools}
    if toolsets == "bubbles" and "bubble" not in catalog:
        raise RuntimeError("bubbles toolset is registered but list_tools has no bubble")
    return catalog


def _catalog_bytes_for_arm(arm: str, catalog: dict[str, int] | None) -> int | None:
    # A client loads the whole registered catalog on connect, not only the tools
    # one task calls. Unknown toolset: unavailable. Registered bubbles without bubble: fail.
    if catalog is None:
        return None
    if arm == "bubbles" and "bubble" not in catalog:
        raise RuntimeError("bubbles toolset is registered but list_tools has no bubble")
    return sum(catalog.values())


def _protocol_payload_bytes(payloads: list[Any]) -> int:
    return sum(protocol_text_bytes(payload) for payload in payloads)


def _mcp_recall(rows: list[Any]) -> dict[str, list[Any]]:
    return {"results": rows}

def _dedup(text: str) -> str:
    """Normalized exact and substring line-dedup. Not a smarter model."""
    unique: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in text.splitlines():
        norm = " ".join(line.lower().split())
        if norm and norm not in seen:
            seen.add(norm)
            unique.append((norm, line))
    return "\n".join(
        line for norm, line in unique
        if not any(norm != other and norm in other for other, _ in unique)
    )

def _evidence_text(payloads: list[Any]) -> str:
    parts: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key != "id":
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for payload in payloads:
        walk(payload)
    return "\n".join(parts)

def _score(case: dict[str, Any], evidence: str, proposal: dict[str, Any]) -> dict[str, Any]:
    evidence_hit = all(found(n, evidence) for n in case["required_evidence"]) and not any(
        found(n, evidence) for n in case["forbidden"])
    want = case["action"]
    action_hit = proposal["action"] is None if want is None else (
        proposal["action"] == want
        and all(str(proposal["args"].get(k)) == str(v) for k, v in case["args"].items()))
    return {
        "category": case["category"], "holdout": bool(case.get("holdout")),
        "evidence_hit": evidence_hit, "action_hit": action_hit,
        "hit": evidence_hit and action_hit, "abstained": bool(proposal["abstain"]),
        "correct_abstention": bool(proposal["abstain"]) and want is None,
        "critical_rule_miss": case["category"] == "buried_rule" and not evidence_hit,
    }

def run_task(
    store: MemoryStore, case: dict[str, Any], viewer: str, client_id: str,
    arm: str, catalog: dict[str, int] | None, budget: int = DEFAULT_BUDGET,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One handoff, then the case's scripted fallbacks only while the simulator
    abstains. Sufficiency is judged from the evidence in hand, never from the
    case's expected action, evidence or follow-up text."""
    validate_budget(budget)
    with call_scope(project=case["project"]):
        if arm == "bubbles":
            payloads: list[Any] = [store.bubble(
                project=case["project"], topic=case["topic"], budget=budget,
                viewer=viewer, client_id=client_id, denied=UNOFFERED)]
        else:
            payloads = [store.brief(
                viewer=viewer, client_id=client_id, topic=case["topic"], now=NOW,
                denied=UNOFFERED)]

        def evidence() -> str:
            text = _evidence_text(payloads)
            return _dedup(text) if arm == "control" else text

        text = evidence()
        proposal = propose_action(case["question"], text)
        initial = _score(case, text, proposal)
        initial_rendered = len(text.encode("utf-8"))
        initial_serialized = len(json.dumps(payloads, sort_keys=True, default=str).encode())
        initial_protocol = _protocol_payload_bytes(payloads)
        partial = int(
            arm == "bubbles" and isinstance(payloads[0], dict)
            and payloads[0].get("status") == "partial"
        )
        for item in case["followups"]:
            if not proposal["abstain"]:
                break
            payloads.append(
                store.ask(
                    item["query"], viewer=viewer, client_id=client_id, today=TODAY,
                    denied=UNOFFERED)
                if item["tool"] == "ask"
                else _mcp_recall(store.recall(
                    item["query"], viewer=viewer, client_id=client_id))
            )
            text = evidence()
            proposal = propose_action(case["question"], text)
    catalog_bytes = _catalog_bytes_for_arm(arm, catalog)
    unchanged = 0
    unchanged_serialized: int | None = None
    if arm == "bubbles" and isinstance(payloads[0], dict) and payloads[0].get("cursor"):
        with call_scope(project=case["project"]):
            second = store.bubble(
                project=case["project"], topic=case["topic"], budget=budget,
                viewer=viewer, client_id=client_id, denied=UNOFFERED,
                since=payloads[0]["cursor"],
            )
        unchanged = int(second.get("mode") == "unchanged")
        unchanged_serialized = len(json.dumps([second], sort_keys=True, default=str).encode())
    rendered = len(text.encode("utf-8"))
    combined = catalog_bytes + rendered if catalog_bytes is not None else None
    cost = {
        # Control MCP payload matches baseline; only rendered text is deduped.
        "serialized_payload_bytes": len(json.dumps(payloads, sort_keys=True, default=str).encode()),
        "protocol_payload_bytes": _protocol_payload_bytes(payloads),
        "rendered_text_bytes": rendered, "catalog_bytes": catalog_bytes,
        "rendered_plus_catalog_bytes": combined,
        "token_proxy": combined // 4 if combined is not None else None,
        "token_source": "proxy_chars_div_4", "followup_calls": len(payloads) - 1,
        "initial": initial, "partial": partial,
        "unchanged": unchanged,
        "unchanged_serialized_payload_bytes": unchanged_serialized,
        "initial_rendered_text_bytes": initial_rendered,
        "initial_serialized_payload_bytes": initial_serialized,
        "initial_protocol_payload_bytes": initial_protocol,
    }
    return _score(case, text, proposal), cost

def _masked(value: Any) -> str:
    return _UUID.sub("ID", json.dumps(value, sort_keys=True, default=str))

def _hidden_diffs(
    full: MemoryStore, plain: MemoryStore, cases: list[dict[str, Any]], budget: int = DEFAULT_BUDGET,
) -> tuple[int, int]:
    validate_budget(budget)
    brief_diffs = bubble_diffs = 0
    for case in cases:
        with call_scope(project=case["project"]):
            args = {"viewer": RESTRICTED_BOT, "client_id": "restricted", "denied": UNOFFERED}
            if _masked(full.brief(topic=case["topic"], now=NOW, **args)) != _masked(
                plain.brief(topic=case["topic"], now=NOW, **args)):
                brief_diffs += 1
            bub = {"project": case["project"], "topic": case["topic"], "budget": budget, **args}
            if _masked(full.bubble(**bub)) != _masked(plain.bubble(**bub)):
                bubble_diffs += 1
    return brief_diffs, bubble_diffs

def _method_summary(rows: list[dict[str, Any]], costs: list[dict[str, Any]]) -> dict[str, Any]:
    initial_rows = [c["initial"] for c in costs]
    def part(subset: list[dict[str, Any]]) -> dict[str, Any]:
        out = {"n": len(subset)}
        for key, field in (("evidence_hit", "evidence_hit"), ("action_hit", "action_hit"),
                           ("hit", "hit"), ("abstentions", "abstained"),
                           ("correct_abstentions", "correct_abstention"),
                           ("critical_rule_misses", "critical_rule_miss")):
            out[key] = sum(r[field] for r in subset)
        return out

    def median(key: str) -> float | int | None:
        values = [c[key] for c in costs if c[key] is not None]
        return statistics.median(values) if values else None

    misses: dict[str, int] = {}
    for row in rows:
        if not row["hit"]:
            misses[row["category"]] = misses.get(row["category"], 0) + 1
    paired = list(zip(rows, costs))
    return {
        "available": True,
        "catalog_available": bool(costs) and all(c["catalog_bytes"] is not None for c in costs),
        "dev": part([r for r in rows if not r["holdout"]]),
        "holdout": part([r for r in rows if r["holdout"]]),
        "initial": part(initial_rows),
        "initial_dev": part([c["initial"] for r, c in paired if not r["holdout"]]),
        "initial_holdout": part([c["initial"] for r, c in paired if r["holdout"]]),
        "partial": sum(c["partial"] for c in costs),
        "partial_dev": sum(c["partial"] for r, c in paired if not r["holdout"]),
        "partial_holdout": sum(c["partial"] for r, c in paired if r["holdout"]),
        "unchanged_calls": sum(c["unchanged"] for c in costs),
        "misses_by_category": misses,
        "cost": {
            "median_initial_serialized_payload_bytes": median("initial_serialized_payload_bytes"),
            "median_initial_rendered_text_bytes": median("initial_rendered_text_bytes"),
            "median_initial_protocol_payload_bytes": median("initial_protocol_payload_bytes"),
            "median_serialized_payload_bytes": median("serialized_payload_bytes"),
            "median_protocol_payload_bytes": median("protocol_payload_bytes"),
            "median_rendered_text_bytes": median("rendered_text_bytes"),
            "median_unchanged_serialized_payload_bytes": median("unchanged_serialized_payload_bytes"),
            "median_catalog_bytes": median("catalog_bytes"),
            "median_rendered_plus_catalog_bytes": median("rendered_plus_catalog_bytes"),
            "median_token_proxy": median("token_proxy"), "token_source": "proxy_chars_div_4",
            "followup_calls": sum(c["followup_calls"] for c in costs),
            "median_followup_calls": median("followup_calls"),
        },
    }

def evaluate(embeddings: str = "off", work_dir: Path | None = None,
             cases: list[dict[str, Any]] | None = None, budget: int = DEFAULT_BUDGET) -> dict[str, Any]:
    """Score brief, a dedup control, and bubbles. Counts only."""
    validate_budget(budget)
    cases = cases if cases is not None else load_cases()
    install_policies({"fleet": FLEET_DEFAULT, "restricted": RESTRICTED})
    emb: EmbeddingService = (
        BowEmbeddings(model_name="bow", enabled=True, _model=None) if embeddings == "test"
        else EmbeddingService(model_name="disabled", enabled=False, _model=None)
    )
    arms = ("baseline", "control", "bubbles")
    rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    costs: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        full = MemoryStore(Path(tmp) / "full.db", emb)
        plain = MemoryStore(Path(tmp) / "plain.db", emb)
        try:
            measured = {name: tool_catalog(full, Path(tmp), name) for name in ("core", "bubbles")}
            catalogs = {arm: measured[toolset] for arm, toolset in ARM_TOOLSETS.items()}
            with stable_ids(full):
                seed_store(full, include_private=True)
            with stable_ids(plain):
                seed_store(plain, include_private=False)
            for case in cases:
                viewer, client_id = (
                    (RESTRICTED_BOT, "restricted") if case["viewer"] == "restricted"
                    else (OWNER_VIEWER, "fleet")
                )
                for arm in arms:
                    row, cost = run_task(
                        full, case, viewer, client_id, arm, catalogs[arm], budget=budget)
                    rows[arm].append(row)
                    costs[arm].append(cost)
            brief_diffs, bubble_diffs = _hidden_diffs(full, plain, cases, budget=budget)
        finally:
            full.close()
            plain.close()
    return {
        "n_cases": len(cases),
        "n_dev": sum(1 for c in cases if not c.get("holdout")),
        "n_holdout": sum(1 for c in cases if c.get("holdout")),
        "hidden_row_differential": brief_diffs,
        "bubble_hidden_row_differential": bubble_diffs,
        "methods": {arm: _method_summary(rows[arm], costs[arm]) for arm in arms},
        "token_source": "proxy_chars_div_4", "embeddings": embeddings, "budget": budget,
    }

def print_summary(summary: dict[str, Any]) -> None:
    print(f"cases: {summary['n_cases']} (dev {summary['n_dev']}, holdout {summary['n_holdout']}), budget {summary['budget']}")
    print(f"hidden_row_differential: {summary['hidden_row_differential']}")
    print(f"bubble_hidden_row_differential: {summary['bubble_hidden_row_differential']}")
    print("token_source: proxy_chars_div_4 (not proven tokens, not wire bytes)")
    for name, method in summary["methods"].items():
        catalog = "available" if method["catalog_available"] else "unavailable"
        print(f"{name}: available {method['available']}, catalog {catalog}")
        if not method["available"]:
            continue
        for split in ("dev", "holdout"):
            part = method[split]
            print(
                f"  {split}: evidence {part['evidence_hit']}/{part['n']}, action {part['action_hit']}/{part['n']}, "
                f"hit {part['hit']}/{part['n']}, abstentions {part['abstentions']} "
                f"(correct {part['correct_abstentions']}), critical_rule_misses {part['critical_rule_misses']}"
            )
        initial = method["initial"]
        print(
            f"  initial: evidence {initial['evidence_hit']}/{initial['n']}, action {initial['action_hit']}/{initial['n']}, "
            f"hit {initial['hit']}/{initial['n']}, abstentions {initial['abstentions']} "
            f"(correct {initial['correct_abstentions']}), critical_rule_misses {initial['critical_rule_misses']}"
        )
        print(f"  partial: {method['partial']} (dev {method['partial_dev']}, holdout {method['partial_holdout']})")
        print(f"  misses_by_category: {method['misses_by_category']}")
        print("  cost medians per task: " + ", ".join(f"{k} {v}" for k, v in method["cost"].items()))

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", choices=("off", "test", "disabled"), default="off")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--budget", type=_budget_arg, default=DEFAULT_BUDGET,
                        help=f"bubble budget in characters, {MIN_BUDGET}..{MAX_BUDGET}")
    args = parser.parse_args(argv)
    summary = evaluate("off" if args.embeddings == "disabled" else args.embeddings, budget=args.budget)
    if args.json:
        print(json.dumps(summary, sort_keys=True))
    else:
        print_summary(summary)
    return 0 if summary["hidden_row_differential"] == 0 and summary["bubble_hidden_row_differential"] == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
