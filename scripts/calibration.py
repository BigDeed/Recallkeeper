#!/usr/bin/env python3
"""Calibration counts from the feedback table (R3-b): per confidence level, how many answers
bots rated right, wrong or unclear, with n. Counts only: no note, memory id or bot is printed.

Opens the database read-only (`file:...?mode=ro`) and never writes.

Usage: .venv/bin/python scripts/calibration.py --db PATH [--about ask|recall|brief|other] [--json]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import urllib.parse
from pathlib import Path

LEVELS = ("sure", "fairly sure", "not sure", "don't know", "unavailable", None)
RATINGS = ("right", "wrong", "unclear")


def counts(db: Path, about: str | None = None) -> list[dict[str, object]]:
    uri = "file:" + urllib.parse.quote(str(db.resolve())) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        sql = "SELECT confidence, rating, COUNT(*) FROM feedback"
        params: list[str] = []
        if about:
            sql += " WHERE about = ?"
            params.append(about)
        rows = conn.execute(sql + " GROUP BY confidence, rating", params).fetchall()
    finally:
        conn.close()
    table: dict[object, dict[str, int]] = {}
    for confidence, rating, n in rows:
        table.setdefault(confidence, {r: 0 for r in RATINGS})[rating] = int(n)
    out = []
    for level in LEVELS:
        if level not in table:
            continue
        c = table[level]
        n = sum(c.values())
        out.append({
            "confidence": level if level is not None else "none given",
            "n": n,
            **c,
            "right_share": round(c["right"] / n, 3) if n else None,
        })
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--about", choices=("ask", "recall", "brief", "other"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.db.exists():
        print(f"No database at {args.db}", file=sys.stderr)
        return 2
    result = counts(args.db, args.about)
    if args.json:
        print(json.dumps(result))
        return 0
    if not result:
        print("No feedback yet.")
        return 0
    for row in result:
        share = "-" if row["right_share"] is None else f"{row['right_share']:.0%}"
        print(
            f"{row['confidence']:<12} n={row['n']:<5} right {row['right']:<5} wrong {row['wrong']:<5} "
            f"unclear {row['unclear']:<5} right share {share}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
