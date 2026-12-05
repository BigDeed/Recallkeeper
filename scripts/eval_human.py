#!/usr/bin/env python3
"""Run the human-style questions (tests/fixtures/human_questions.jsonl) through store.ask on the
invented household (tests/fixtures/household.py) and print counts and timings.

It never prints a question, an answer or memory text: only question ids, counts, reason codes
and milliseconds. The store is built in a new temp dir; no live data is read.

Scoring, per question line. Strings are matched against the quoted memory text
(`current.text`, plus the `related` texts when `where` lists "related"), so the "Juno noted on
Oct 1" prefix of the answer cannot match by accident. A string matches as whole words only
("Ace" never matches "place"). A string with a capital letter matches only with the same case
(a proper name); an all-lowercase string matches any case.

  hit             the first ask call is right: for a dont_know line the confidence is
                  "don't know"; otherwise one acceptable answer holds (`accept`: a list of
                  {contains: [any-of strings], source: optional}; without `accept`,
                  answer_contains and source give the one acceptable answer), at least
                  `min_found` of its strings are found (default 1), none of forbidden is found,
                  the confidence is in [min_confidence, max_confidence], the dispute is flagged
                  when `disputed` is set, and `earlier_total` is at least 1 when
                  `shows_earlier` is set (the answer names an older value as earlier).
  confident wrong "fairly sure" or "sure" while the text holds a forbidden string, holds none of
                  the acceptable strings, the line expects don't know, or the confidence is
                  above max_confidence. MUST be 0.
  honest miss     (only lines whose truth is unknown or contested: dont_know, disputed, or
                  max_confidence "not sure") ask said don't know or not sure, or flagged a
                  dispute.
  quiet miss      anything else (for example the right text at "not sure", or an old value
                  at "not sure").

Hidden-row differential: every line is also asked as the restricted client on the full store
and on a store built without the private rows. The two outputs (memory ids masked) must be
identical. MUST be 0.

Lines with `needs` (a feature that does not exist yet) are scored but reported apart and left
out of the rates. Lines with `"holdout": true` are a held-out set: they are reported as their
own rates (HOLD-OUT) next to the others (DEV). Do not tune code on the hold-out lines.

Usage: .venv/bin/python scripts/eval_human.py [--embeddings test|model] [--json]
  test  = the bag-of-words test embedder from tests/test_audit.py (default)
  model = the real fastembed model, local files only (set FASTEMBED_CACHE_PATH to a COPY of
          the model cache and HF_HUB_OFFLINE=1)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import statistics
import sys
import tempfile
import time
from datetime import timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The household fixture writes as the invented bots of the suite's profile, and the profile is
# read when the package is first imported.
import os  # noqa: E402

os.environ.setdefault("RECALLKEEPER_PROFILE", str(ROOT / "tests" / "fixtures" / "profile.toml"))

from recallkeeper_mcp.ask import CONFIDENCE_LEVELS  # noqa: E402
from recallkeeper_mcp.client_policy import FLEET_DEFAULT, install_policies  # noqa: E402
from recallkeeper_mcp.embeddings import EmbeddingService  # noqa: E402
from recallkeeper_mcp.store import MemoryStore  # noqa: E402
from tests.fixtures.household import RESTRICTED_BOT, TODAY, build_household  # noqa: E402

QUESTIONS = ROOT / "tests" / "fixtures" / "human_questions.jsonl"
GROUPS = ("A", "B", "C", "D", "E", "F", "G")
OWNER_VIEWER = "robin"  # the owner in tests/fixtures/profile.toml
RESTRICTED = dataclasses.replace(
    FLEET_DEFAULT,
    client_id="restricted",
    allowed_bots=frozenset({RESTRICTED_BOT}),
    owner_words=False,
    sensitivity_read=frozenset(),
)
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_RANK = {level: i for i, level in enumerate(CONFIDENCE_LEVELS)}
_EXPECT_KEYS = {"answer_contains", "forbidden", "min_confidence", "max_confidence", "disputed",
                "dont_know", "source", "accept", "min_found", "where", "shows_earlier"}


def found(needle: str, text: str) -> bool:
    """Whole-word match. A needle with a capital letter must match its case."""
    flags = 0 if any(c.isupper() for c in needle) else re.IGNORECASE
    return re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", text, flags) is not None


def acceptable(expect: dict[str, Any]) -> list[dict[str, Any]]:
    """The acceptable answers of a line: `accept`, else one made of answer_contains and source."""
    if "accept" in expect:
        return expect["accept"]
    alt: dict[str, Any] = {"contains": expect.get("answer_contains", [])}
    if "source" in expect:
        alt["source"] = expect["source"]
    return [alt]


def load_questions(path: Path = QUESTIONS) -> list[dict[str, Any]]:
    """Read and check the question lines. Raises ValueError on a bad line."""
    out = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        q = json.loads(line)
        for key in ("id", "group", "question", "viewer", "expect"):
            if key not in q:
                raise ValueError(f"line {n}: missing {key}")
        if q["id"] in seen:
            raise ValueError(f"line {n}: duplicate id")
        seen.add(q["id"])
        if q["group"] not in GROUPS or q["viewer"] not in ("owner", "restricted"):
            raise ValueError(f"line {n}: bad group or viewer")
        e = q["expect"]
        if set(e) - _EXPECT_KEYS:
            raise ValueError(f"line {n}: unknown expect keys")
        for key in ("min_confidence", "max_confidence"):
            if key in e and e[key] not in _RANK:
                raise ValueError(f"line {n}: bad {key}")
        if not e.get("dont_know") and not (e.get("answer_contains") or e.get("accept")):
            raise ValueError(f"line {n}: needs answer_contains, accept or dont_know")
        for alt in e.get("accept", []):
            if not isinstance(alt, dict) or not alt.get("contains") or set(alt) - {"contains", "source"}:
                raise ValueError(f"line {n}: each accept item needs contains (and may have source)")
        if set(e.get("where", ["current"])) - {"current", "related"}:
            raise ValueError(f"line {n}: where lists current and related only")
        if not isinstance(q.get("holdout", False), bool):
            raise ValueError(f"line {n}: holdout must be true or false")
        if not isinstance(q.get("needs", []), list):
            raise ValueError(f"line {n}: needs must be a list")
        out.append(q)
    return out


def uncertain(q: dict[str, Any]) -> bool:
    """The truth is unknown or contested, so an honest answer is not sure or don't know."""
    e = q["expect"]
    return bool(e.get("dont_know") or e.get("disputed") or e.get("max_confidence") == "not sure")


def score(q: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    """Classify one ask result. Returns flags and a short reason code (no text)."""
    e = q["expect"]
    parts = [(out.get("current") or {}).get("text") or ""]
    if "related" in e.get("where", []):
        parts += [r.get("text") or "" for r in out.get("related") or []]
    text = "\n".join(parts)
    conf = out["confidence"]
    rank = _RANK[conf]
    need = e.get("min_found", 1)
    alts = acceptable(e)
    text_ok = [alt for alt in alts if sum(found(s, text) for s in alt["contains"]) >= need]
    has = bool(text_ok)
    source_ok = any("source" not in alt or out.get("source") == alt["source"] for alt in text_ok)
    bad = any(found(s, text) for s in e.get("forbidden", []))
    confident = conf in ("fairly sure", "sure")
    too_high = "max_confidence" in e and rank > _RANK[e["max_confidence"]]
    honest = conf in ("don't know", "not sure") or bool(out.get("disputed"))
    earlier_ok = not e.get("shows_earlier") or (out.get("earlier_total") or 0) >= 1

    if e.get("dont_know"):
        hit = conf == "don't know"
        wrong = confident
    else:
        conf_ok = rank >= _RANK[e.get("min_confidence", "fairly sure")] and not too_high
        dispute_ok = not e.get("disputed") or bool(out.get("disputed"))
        hit = has and source_ok and not bad and conf_ok and dispute_ok and earlier_ok
        wrong = confident and (bad or not has or too_high)

    if wrong:
        bucket = "confident_wrong"
    elif hit:
        bucket = "hit"
    elif uncertain(q) and honest:
        bucket = "honest_miss"
    else:
        bucket = "quiet_miss"

    if hit:
        reason = "ok"
    elif e.get("dont_know"):
        reason = f"expected don't know, got {conf}" + (" with a forbidden value" if bad else "")
    elif conf == "don't know":
        reason = "said don't know, but the answer is stored"
    elif bad:
        reason = f"forbidden value (decoy or old value) quoted at {conf}"
    elif not has:
        reason = f"other memory quoted at {conf}"
    elif too_high:
        reason = f"right text but {conf}, above max {e['max_confidence']}"
    elif e.get("disputed") and not out.get("disputed"):
        reason = f"right text at {conf}, dispute not flagged"
    elif not source_ok:
        reason = f"right text at {conf}, wrong source"
    elif rank < _RANK[e.get("min_confidence", "fairly sure")]:
        reason = f"right text, confidence {conf} below {e.get('min_confidence', 'fairly sure')}"
    else:
        reason = f"right text at {conf}, older value not shown as earlier"
    return {
        "hit": hit, "confident_wrong": wrong, "honest": honest and uncertain(q),
        "bucket": bucket, "reason": reason, "confidence": conf,
    }


def masked(out: dict[str, Any]) -> str:
    return _UUID.sub("ID", json.dumps(out, sort_keys=True, default=str))


def differs_where(a: dict[str, Any], b: dict[str, Any]) -> str:
    """Which part of two ask outputs differs (key names only)."""
    keys = [k for k in sorted(set(a) | set(b)) if masked({k: a.get(k)}) != masked({k: b.get(k)})]
    return ",".join(keys) or "order"


def make_embeddings(kind: str) -> EmbeddingService:
    if kind == "test":
        from tests.test_audit import BowEmbeddings

        return BowEmbeddings(model_name="bow", enabled=True, _model=None)
    if kind == "model":
        emb = EmbeddingService.create(allow_download=False)
        if not emb.enabled:
            raise RuntimeError("Embedding model unavailable: set FASTEMBED_CACHE_PATH to a copy of the model cache")
        return emb
    raise ValueError("embeddings must be test or model")


def _ask(store: MemoryStore, question: str, viewer: str) -> dict[str, Any]:
    if viewer == "owner":
        return store.ask(question, viewer=OWNER_VIEWER, today=TODAY, tz=timezone.utc)
    return store.ask(question, viewer=RESTRICTED_BOT, client_id="restricted", today=TODAY, tz=timezone.utc)


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(p / 100 * len(ordered) + 0.5) - 1))
    return ordered[k]


def evaluate(embeddings: str = "test", questions: list[dict[str, Any]] | None = None,
             work_dir: Path | None = None) -> dict[str, Any]:
    """Build both stores, ask every question, return the summary (counts, ids, timings only)."""
    questions = questions if questions is not None else load_questions()
    install_policies({"fleet": FLEET_DEFAULT, "restricted": RESTRICTED})
    emb = make_embeddings(embeddings)
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        full = MemoryStore(Path(tmp) / "full.db", emb)
        plain = MemoryStore(Path(tmp) / "plain.db", emb)
        try:
            t0 = time.perf_counter()
            built = build_household(full)
            plain_info = build_household(plain, include_private=False)
            build_s = time.perf_counter() - t0
            # Warm the caches once so the first timing is not the cold start.
            _ask(full, "warm up", "owner")
            results = []
            times_ms = []
            hidden_diff = []
            for q in questions:
                t = time.perf_counter()
                out = _ask(full, q["question"], q["viewer"])
                times_ms.append((time.perf_counter() - t) * 1000)
                s = score(q, out)
                s["id"], s["group"], s["needs"] = q["id"], q["group"], q.get("needs", [])
                results.append(s)
                a = _ask(full, q["question"], "restricted")
                b = _ask(plain, q["question"], "restricted")
                if masked(a) != masked(b):
                    hidden_diff.append({"id": q["id"], "parts": differs_where(a, b)})
        finally:
            full.close()
            plain.close()

    for r, q in zip(results, questions):
        r["holdout"] = bool(q.get("holdout"))
        r["uncertain"] = uncertain(q)
    times = dict(zip((q["id"] for q in questions), times_ms))
    diff_ids = {d["id"] for d in hidden_diff}
    dev = _part([r for r in results if not r["holdout"]], times, diff_ids, with_ids=True)
    hold = _part([r for r in results if r["holdout"]], times, diff_ids, with_ids=False)
    return {
        "embeddings": embeddings,
        "rows": len(built["ids"]),
        "rows_without_private": len(plain_info["ids"]),
        "flags_added": len(built["flags_added"]),
        "build_seconds": round(build_s, 1),
        "lines": len(results),
        # Totals over both sets, for the goal tests (counts only).
        "confident_wrong": dev["confident_wrong"] + hold["confident_wrong"],
        "hidden_row_differential": len(hidden_diff),
        "dev": dev,
        "holdout": hold,
        "ask_ms": _ms(times_ms),
    }


def _ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "max": 0.0}
    return {"p50": round(statistics.median(values), 1), "p95": round(_pct(values, 95), 1),
            "max": round(max(values), 1)}


def _part(results: list[dict[str, Any]], times: dict[str, float], diff_ids: set[str],
          *, with_ids: bool) -> dict[str, Any]:
    """Metrics of one set of lines. The hold-out set is reported with counts only: no ids."""
    scored = [r for r in results if not r["needs"]]
    later = [r for r in results if r["needs"]]
    unc = [r for r in scored if r["uncertain"]]

    def rate(n: int, d: int) -> float:
        return round(n / d, 3) if d else 0.0

    hits = sum(r["hit"] for r in scored)
    wrong = [r for r in results if r["confident_wrong"]]
    honest = sum(r["honest"] for r in unc)
    groups = {}
    for g in GROUPS:
        rs = [r for r in scored if r["group"] == g]
        groups[g] = {
            "questions": len(rs),
            "hit": sum(r["hit"] for r in rs),
            "confident_wrong": sum(r["confident_wrong"] for r in rs),
            "honest_miss": sum(r["bucket"] == "honest_miss" for r in rs),
            "quiet_miss": sum(r["bucket"] == "quiet_miss" for r in rs),
        }
    diffs = [r for r in results if r["id"] in diff_ids]
    out: dict[str, Any] = {
        "lines": len(results),
        "scored": len(scored),
        "hit": hits,
        "hit_rate": rate(hits, len(scored)),
        "uncertain": len(unc),
        "honest": honest,
        "honest_miss_rate": rate(honest, len(unc)),
        "confident_wrong": len(wrong),
        "confident_wrong_rate": rate(len(wrong), len(results)),
        "hidden_row_differential": len(diffs),
        "buckets": {b: sum(r["bucket"] == b for r in scored)
                    for b in ("hit", "honest_miss", "quiet_miss", "confident_wrong")},
        "groups": groups,
        "needs": {
            "questions": len(later),
            "hit": sum(r["hit"] for r in later),
            "confident_wrong": sum(r["confident_wrong"] for r in later),
        },
        "ask_ms": _ms([times[r["id"]] for r in results]),
    }
    if with_ids:
        out["confident_wrong_ids"] = [r["id"] for r in wrong]
        out["hidden_row_diff_ids"] = [r["id"] for r in diffs]
        out["needs"]["ids"] = [
            {"id": r["id"], "needs": r["needs"], "hit": r["hit"], "reason": r["reason"]} for r in later
        ]
        out["failed"] = [{"id": r["id"], "bucket": r["bucket"], "reason": r["reason"]}
                         for r in scored if not r["hit"]]
    return out


def _print_part(name: str, p: dict[str, Any]) -> None:
    print(f"{name}: {p['lines']} lines (scored {p['scored']}, marked needs {p['needs']['questions']})")
    print(f"  one-call hit rate: {p['hit']}/{p['scored']} = {p['hit_rate']}")
    print(f"  honest-miss rate: {p['honest']}/{p['uncertain']} = {p['honest_miss_rate']}")
    ids = f" {p['confident_wrong_ids']}" if "confident_wrong_ids" in p else ""
    print(f"  confident-wrong: {p['confident_wrong']} (must be 0){ids}")
    ids = f" {p['hidden_row_diff_ids']}" if "hidden_row_diff_ids" in p else ""
    print(f"  hidden-row differential: {p['hidden_row_differential']} (must be 0){ids}")
    print("  buckets: " + ", ".join(f"{k} {v}" for k, v in p["buckets"].items()))
    for g, c in p["groups"].items():
        print(f"  group {g}: {c['hit']}/{c['questions']} hit, {c['confident_wrong']} confident wrong, "
              f"{c['honest_miss']} honest miss, {c['quiet_miss']} quiet miss")
    n = p["needs"]
    print(f"  needs (reported apart): {n['hit']}/{n['questions']} hit, {n['confident_wrong']} confident wrong")
    for r in n.get("ids", []):
        print(f"    {r['id']} needs {','.join(r['needs'])}: {r['reason']}")
    if "failed" in p:
        print("  failed:")
        for f in p["failed"]:
            print(f"    {f['id']} {f['bucket']}: {f['reason']}")
    print(f"  ask ms: p50 {p['ask_ms']['p50']}, p95 {p['ask_ms']['p95']}, max {p['ask_ms']['max']}")


def print_summary(s: dict[str, Any]) -> None:
    print(f"embeddings: {s['embeddings']}")
    print(f"rows: {s['rows']} (without private rows: {s['rows_without_private']}), "
          f"flags added by the fixture: {s['flags_added']}, build {s['build_seconds']} s")
    print(f"question lines: {s['lines']}; confident-wrong total {s['confident_wrong']}, "
          f"hidden-row differential total {s['hidden_row_differential']}")
    _print_part("DEV", s["dev"])
    _print_part("HOLD-OUT (counts only)", s["holdout"])
    print(f"ask ms, all lines: p50 {s['ask_ms']['p50']}, p95 {s['ask_ms']['p95']}, max {s['ask_ms']['max']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", choices=("test", "model"), default="test")
    parser.add_argument("--json", action="store_true", help="print a machine summary")
    args = parser.parse_args(argv)
    summary = evaluate(args.embeddings)
    if args.json:
        print(json.dumps(summary, sort_keys=True))
    else:
        print_summary(summary)
    return 0 if summary["confident_wrong"] == 0 and summary["hidden_row_differential"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
