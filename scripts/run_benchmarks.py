#!/usr/bin/env python3
"""Run Recallkeeper's deterministic multi-axis benchmark suite."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not os.environ.get("RECALLKEEPER_PROFILE"):
    os.environ["RECALLKEEPER_PROFILE"] = str(ROOT / "tests" / "fixtures" / "profile.toml")

from recallkeeper_mcp.benchmarks import format_markdown_scorecard, run_all_benchmarks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Recallkeeper deterministic benchmarks.")
    parser.add_argument("--quick", action="store_true", help="Run the compact fast corpus.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")
    parser.add_argument("--output", type=Path, default=None, help="Optional file path to write output.")
    args = parser.parse_args(argv)

    report = run_all_benchmarks(quick=bool(args.quick))
    rendered = (
        json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.as_json
        else format_markdown_scorecard(report)
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)

    summary = report["summary"]
    ok = (
        float(summary["security_survival_rate"]) >= 1.0
        and float(summary["cross_tenant_leak_rate"]) <= 0.0
        and float(summary["overall_accuracy"]) >= 0.75
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
