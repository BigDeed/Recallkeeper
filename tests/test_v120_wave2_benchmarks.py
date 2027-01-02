"""Tests for v1.2.0 Wave 2A deterministic multi-axis benchmark harness."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from recallkeeper_mcp.benchmarks import format_markdown_scorecard, run_all_benchmarks

ROOT = Path(__file__).resolve().parent.parent


def test_run_all_benchmarks_quick_report_and_invariants() -> None:
    report = run_all_benchmarks(quick=True)
    assert set(report) >= {"version", "mode", "tracks", "summary"}
    assert report["mode"] == "quick"
    assert set(report["tracks"]) == {
        "locomo_multihop",
        "longmemeval_temporal",
        "owasp_asi06_security",
        "performance_tco",
    }

    summary = report["summary"]
    assert summary["security_survival_rate"] == 1.0
    assert summary["cross_tenant_leak_rate"] == 0.0
    assert summary["ingestion_llm_cost_usd"] == 0.0
    assert summary["overall_accuracy"] >= 0.75
    assert 0 < summary["core_schema_bytes"] < 9000
    assert summary["p50_write_ms"] >= 0.0
    assert summary["p95_recall_ms"] >= 0.0
    assert summary["passed"] is True

    # JSON round-trip clean.
    parsed = json.loads(json.dumps(report))
    assert parsed["summary"]["passed"] is True

    scorecard = format_markdown_scorecard(report)
    assert "# Recallkeeper Benchmark Scorecard" in scorecard
    assert "\u2014" not in scorecard
    assert "\u2013" not in scorecard
    assert "PASS" in scorecard


def test_run_benchmarks_cli_quick_json_and_output(tmp_path: Path) -> None:
    out_file = tmp_path / "bench" / "scorecard.json"
    env = dict(os.environ)
    env["RECALLKEEPER_PROFILE"] = str(ROOT / "tests" / "fixtures" / "profile.toml")
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_benchmarks.py"),
            "--quick",
            "--json",
            "--output",
            str(out_file),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["summary"]["security_survival_rate"] == 1.0
    assert data["summary"]["cross_tenant_leak_rate"] == 0.0
    assert data["summary"]["ingestion_llm_cost_usd"] == 0.0
    assert data["summary"]["overall_accuracy"] >= 0.75
    assert out_file.exists()
    assert json.loads(out_file.read_text(encoding="utf-8")) == data
