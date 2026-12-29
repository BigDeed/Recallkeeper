#!/usr/bin/env python3
"""Run a set of questions through ask and count how many get the expected answer.

Each line of the cases file is a JSON object:

  {"question": "...", "must_contain": "...", "min_confidence": "fairly sure"}

must_contain is optional text that the answer must contain (case does not matter).
min_confidence is optional: don't know, not sure, fairly sure or sure. A case passes when
both hold. A case with neither field passes when ask answers at all.

The script never reads the live data. It refuses any path inside the default data dir or the
dir in RECALLKEEPER_DATA_DIR (backups there included), and it never migrates the copy. Copy the
database into a directory of its own first, read-only:

  mkdir -p /tmp/ask-eval
  sqlite3 'file:LIVE_DB?mode=ro' ".backup /tmp/ask-eval/copy.db"

and pass the copy with --store. It prints counts only, never a question, an answer or memory
text.

Usage: .venv/bin/python scripts/eval_ask.py CASES.jsonl --store COPY.db [--as-bot robin]
       [--no-embeddings] [--today YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

from recallkeeper_mcp.ask import CONFIDENCE_LEVELS
from recallkeeper_mcp.config import (
    LEGACY_DEFAULT_DATA_DIR,
    default_data_dir,
    env as config_env,
)
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore

DB_NAME = "recallkeeper.db"


def live_dirs() -> set[Path]:
    """Data dirs that belong to the live service."""
    dirs = {
        Path("~/.local/share/recallkeeper-mcp").expanduser(),
        Path(LEGACY_DEFAULT_DATA_DIR).expanduser(),
        default_data_dir(),
    }
    for raw in (
        config_env("DATA_DIR"),
        os.environ.get("RECALLKEEPER_DATA_DIR"),
        os.environ.get("NEURALINK_DATA_DIR"),
    ):
        if raw and raw.strip():
            dirs.add(Path(raw).expanduser())
    return {d.resolve() for d in dirs}


def is_live(path: Path) -> bool:
    """The path is inside a live data dir, at any depth."""
    resolved = path.expanduser().resolve()
    return any(d == resolved or d in resolved.parents for d in live_dirs())


def load_cases(path: Path) -> list[dict]:
    cases = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        case = json.loads(line)
        if not isinstance(case, dict) or not str(case.get("question", "")).strip():
            raise SystemExit(f"line {n}: each case needs a question")
        level = case.get("min_confidence")
        if level is not None and level not in CONFIDENCE_LEVELS:
            raise SystemExit(f"line {n}: min_confidence must be one of {', '.join(CONFIDENCE_LEVELS)}")
        cases.append(case)
    return cases


def check(case: dict, out: dict) -> tuple[bool, bool]:
    """(answer ok, confidence ok) for one case."""
    want = case.get("must_contain")
    # The quoted memory, not the answer sentence, which also names earlier values (R3-a).
    answer = (out.get("current") or {}).get("text") or ""
    if want is not None:
        text_ok = str(want).lower() in answer.lower()
    else:
        text_ok = case.get("min_confidence") is not None or bool(answer)
    level = case.get("min_confidence")
    conf_ok = level is None or (
        out["confidence"] in CONFIDENCE_LEVELS  # "unavailable" is never ok
        and CONFIDENCE_LEVELS.index(out["confidence"]) >= CONFIDENCE_LEVELS.index(level)
    )
    return text_ok, conf_ok


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cases", type=Path, help="JSONL file of cases")
    parser.add_argument("--store", type=Path, default=None, help="a COPY of the database")
    parser.add_argument("--as-bot", default=None, help="viewer, for example robin")
    parser.add_argument("--no-embeddings", action="store_true", help="keyword search only")
    parser.add_argument("--today", default=None, help="YYYY-MM-DD for date phrases")
    args = parser.parse_args(argv)

    store_path = args.store or (Path("~/.local/share/recallkeeper-mcp").expanduser() / DB_NAME)
    if is_live(store_path):
        print("Refusing to read inside the live data directory. Copy the database (see --help) and pass the copy with --store.")
        return 2
    if not store_path.is_file():
        print("No database file at the --store path.")
        return 2
    cases = load_cases(args.cases)
    if args.no_embeddings:
        emb = EmbeddingService(model_name="disabled", enabled=False, _model=None)
    else:
        emb = EmbeddingService.create(allow_download=False)
    today = date.fromisoformat(args.today) if args.today else None
    # migrate=False: a copy at an older schema fails instead of being rewritten.
    store = MemoryStore(store_path, emb, migrate=False)
    passed = text_fail = conf_fail = 0
    try:
        for case in cases:
            out = store.ask(case["question"], viewer=args.as_bot, today=today)
            text_ok, conf_ok = check(case, out)
            passed += text_ok and conf_ok
            text_fail += not text_ok
            conf_fail += not conf_ok
    finally:
        store.close()
    print(f"cases: {len(cases)}")
    print(f"passed: {passed}")
    print(f"failed on answer text: {text_fail}")
    print(f"failed on confidence: {conf_fail}")
    print(f"embeddings: {'on' if emb.enabled else 'off'}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(run())
