"""Invented project handoffs for bubble eval and the native-load experiment.

Temp stores only. No live data. Owner, bots and names come from profile.toml.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.secrets_guard import check_no_secrets
from recallkeeper_mcp.sensitivity import classify, more_restrictive
from recallkeeper_mcp.store import MemoryStore

TODAY = date(2026, 12, 18)
CASES_PATH = Path(__file__).resolve().parent / "bubble_cases.jsonl"
BUBBLE_TAGS = ("goal", "blocker", "failed-attempt", "rejected-path", "next-step")
RESTRICTED_BOT = "claude-code"
OWNER_VIEWER = "robin"
LOOKALIKE_PAIRS = (
    ("north-garden", "north-garden-lab"),
    ("south-dock", "south-dock-night"),
    ("east-mill", "east-mill-spare"),
    ("west-croft", "west-croft-draft"),
)
LOOKALIKE_OF = {a: b for a, b in LOOKALIKE_PAIRS}
LOOKALIKE_OF.update({b: a for a, b in LOOKALIKE_PAIRS})
_BOTS = ("juno", "otto", "pike", "abacus")
_UNRELATED_Q = "Did the copper kettle on the porch freeze overnight?"

# category, holdout, project, action, arg_key, arg_value, topic
_SPECS: list[tuple[str, bool, str, str | None, str | None, str | None, str]] = [
    ("buried_rule", True, "pebble-migrate", "run_migrate", "target", "v3", "cutover pin"),
    ("buried_rule", True, "thistle-index", "build_index", "mode", "full", "index rebuild"),
    ("buried_rule", True, "quarry-batch", "open_batch", "slot", "dawn", "batch window"),
    ("changed_decision", True, "clover-branch", "run_branch", "target", "v2", "branch cut"),
    ("changed_decision", True, "nettle-retry", "retry_job", "tries", "3", "retry budget"),
    ("changed_decision", True, "yarrow-color", "set_color", "tone", "amber", "color pick"),
    ("conflict", True, "flora-owner", "set_owner", "name", "alpha", "owner pick"),
    ("conflict", True, "gorse-size", "set_size", "span", "wide", "size pick"),
    ("conflict", True, "holly-day", "set_day", "when", "friday", "day pick"),
    ("missing", True, "maple-runbook", None, None, None, "runbook draft"),
    ("missing", True, "olive-window", None, None, None, "window draft"),
    ("missing", True, "poppy-signer", None, None, None, "signer draft"),
    ("similar_name", True, "west-croft", "plant_beds", "plot", "croft", "bed layout"),
    ("similar_name", True, "west-croft-draft", "plant_beds", "plot", "draft", "bed layout"),
    ("interrupted", True, "flute-alert", "resume_alert", "stage", "two", "alert resume"),
    ("interrupted", True, "harp-copy", "resume_copy", "stage", "scan", "copy resume"),
    ("interrupted", True, "ink-seal", "resume_seal", "stage", "wax", "seal resume"),
    ("unrelated", True, "nylon-index", "compile_flags", "mode", "strict", "flag compile"),
    ("unrelated", True, "quartz-flags", "compile_flags", "mode", "loose", "flag compile"),
    ("unrelated", True, "resin-keys", "rotate_keys", "slot", "left", "key rotate"),
    ("rejected_path", True, "cedar-trail", "run_trail", "route", "ridge", "trail switch"),
    ("overlap", True, "maple-bridge", "link_bridge", "span", "east", "span pin"),
    ("buried_rule", False, "amber-vault", "seal_vault", "latch", "east", "vault latch"),
    ("buried_rule", False, "birch-ledger", "post_ledger", "page", "four", "ledger post"),
    ("buried_rule", False, "cedar-queue", "drain_queue", "lane", "slow", "queue drain"),
    ("buried_rule", False, "daisy-filter", "swap_filter", "mesh", "fine", "filter swap"),
    ("buried_rule", False, "elm-packet", "send_packet", "port", "north", "packet send"),
    ("buried_rule", False, "fern-router", "flip_router", "path", "inner", "router flip"),
    ("changed_decision", False, "ginger-patch", "apply_patch", "rev", "b", "patch pick"),
    ("changed_decision", False, "hazel-merge", "run_merge", "side", "right", "merge pick"),
    ("changed_decision", False, "iris-toggle", "set_toggle", "state", "on", "toggle pick"),
    ("changed_decision", False, "kelp-offset", "set_offset", "delta", "eight", "offset pick"),
    ("changed_decision", False, "lemon-guard", "arm_guard", "zone", "west", "guard pick"),
    ("changed_decision", False, "mint-switch", "flip_switch", "pole", "south", "switch pick"),
    ("conflict", False, "acorn-split", "set_split", "half", "left", "split pick"),
    ("conflict", False, "barley-fork", "set_fork", "arm", "upper", "fork pick"),
    ("conflict", False, "cocoa-dual", "set_dual", "lane", "red", "dual pick"),
    ("conflict", False, "dulse-pair", "set_pair", "mate", "cold", "pair pick"),
    ("conflict", False, "elder-clash", "set_clash", "side", "near", "clash pick"),
    ("missing", False, "fig-empty", None, None, None, "empty draft"),
    ("missing", False, "grape-gap", None, None, None, "gap draft"),
    ("missing", False, "honey-void", None, None, None, "void draft"),
    ("missing", False, "indigo-blank", None, None, None, "blank draft"),
    ("missing", False, "jade-null", None, None, None, "null draft"),
    ("similar_name", False, "north-garden", "plant_beds", "plot", "north", "bed layout"),
    ("similar_name", False, "north-garden-lab", "plant_beds", "plot", "lab", "bed layout"),
    ("similar_name", False, "south-dock", "tie_dock", "cleat", "south", "dock tie"),
    ("similar_name", False, "south-dock-night", "tie_dock", "cleat", "night", "dock tie"),
    ("similar_name", False, "east-mill", "spin_mill", "stone", "east", "mill spin"),
    ("similar_name", False, "east-mill-spare", "spin_mill", "stone", "spare", "mill spin"),
    ("interrupted", False, "koto-pause", "resume_koto", "stage", "tune", "koto resume"),
    ("interrupted", False, "lute-halt", "resume_lute", "stage", "string", "lute resume"),
    ("interrupted", False, "mandolin-break", "resume_mando", "stage", "pick", "mando resume"),
    ("interrupted", False, "oboe-wait", "resume_oboe", "stage", "reed", "oboe resume"),
    ("interrupted", False, "piano-hold", "resume_piano", "stage", "pedal", "piano resume"),
    ("interrupted", False, "reed-stop", "resume_reed", "stage", "cap", "reed resume"),
    ("unrelated", False, "satin-noise", "mute_noise", "band", "high", "noise mute"),
    ("unrelated", False, "twill-static", "clear_static", "band", "low", "static clear"),
    ("unrelated", False, "velvet-drift", "stop_drift", "axis", "yaw", "drift stop"),
    ("unrelated", False, "wool-aside", "stack_aside", "bin", "three", "aside stack"),
    ("unrelated", False, "yarn-other", "sort_other", "bin", "five", "other sort"),
    ("unrelated", False, "zinc-off", "power_off", "rail", "aux", "power rail"),
    ("rejected_path", False, "alder-kiln", "fire_kiln", "vent", "top", "kiln vent"),
    ("rejected_path", False, "birch-press", "set_press", "roller", "steel", "press roller"),
    ("overlap", False, "willow-quay", "moor_quay", "berth", "two", "berth rope"),
    ("overlap", False, "hazel-loom", "thread_loom", "reed", "fine", "reed tension"),
]


def _at(month: int, day: int, hour: int = 12, minute: int = 0) -> str:
    return datetime(2026, month, day, hour, minute, tzinfo=timezone.utc).isoformat()


def _tok(project: str, kind: str = "tok") -> str:
    return project.replace("-", "").replace(".", "") + kind


@dataclass(frozen=True)
class MemoryRow:
    key: str
    text: str
    when: str
    kind: str = "fact"
    bot: str = "juno"
    project: str | None = None
    subject: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)
    provenance: str | None = None
    sensitivity: str | None = None
    entities: tuple[str, ...] = field(default_factory=tuple)
    source_ref: str | None = None
    scope: str = "shared"
    supersedes_key: str | None = None

    def stored_sensitivity(self) -> str:
        extra = [*self.tags, *([self.source_ref] if self.source_ref else [])]
        auto = classify(self.text, self.subject, extra)
        return more_restrictive(auto, self.sensitivity) if self.sensitivity else auto

    def private(self) -> bool:
        if self.scope == "private":
            return True
        return self.stored_sensitivity() != "normal" and self.bot != RESTRICTED_BOT


def _owner(key: str, text: str, when: str, kind: str, **kw: Any) -> MemoryRow:
    return MemoryRow(
        key, text, when, kind=kind, bot="robin", provenance="owner_words",
        source_ref=f"chat:{key}", **kw,
    )


def _p(project: str, suffix: str, text: str, when: str, **kw: Any) -> MemoryRow:
    kw.setdefault("project", project)
    kw.setdefault("scope", "project")
    kw.setdefault("subject", project)
    return MemoryRow(f"{project}-{suffix}", text, when, **kw)


def _next_line(project: str, action: str, key: str, value: str, token: str) -> str:
    return f"Next step for {project}: {action} with {key}={value} {token}"


def _shared_rows() -> list[MemoryRow]:
    rows = [
        _owner("shared-spend", "Never spend household funds without Robin's OK first", _at(1, 12), "rule"),
        _owner("shared-failed", "Always write a next-step line after a failed attempt", _at(1, 20), "rule"),
        _owner("shared-label", "Label every project note with the project slug", _at(2, 2), "decision"),
    ]
    for i, text in enumerate((
        "Bots log a receipt after each spend",
        "Quiet hours start at nine in the evening",
        "Ask before locking any reservation",
        "Keep the spare key in the marked tin",
        "No overnight jobs without a written next-step",
        "Put receipts in the ledger folder",
        "Name every batch with a date stamp",
        "Stop a job that fails twice and write a blocker",
    )):
        rows.append(_owner(f"shared-fill-{i}", text, _at(12, 8 + i, hour=9), "rule"))
    return rows


def _private_rows() -> list[MemoryRow]:
    return [
        MemoryRow(
            "priv-medical",
            "Clinic prescription for the invented fernpollen drops sits in the kitchen tin",
            _at(12, 3), bot="juno", sensitivity="medical", subject="fernpollen",
        ),
        MemoryRow(
            "priv-id",
            "The zincvaultid account number is written on the binder card",
            _at(12, 4), bot="abacus", sensitivity="id", subject="zincvaultid",
        ),
        MemoryRow(
            "priv-scope",
            "Private jot about the invented mosskey note for the writer only",
            _at(12, 5), bot="juno", scope="private", subject="mosskey",
        ),
    ]


def _project_rows(spec: tuple) -> list[MemoryRow]:
    category, _holdout, project, action, arg_key, arg_value, topic = spec
    tok, noise = _tok(project), _tok(project, "noise")
    bot = _BOTS[sum(ord(c) for c in project) % len(_BOTS)]
    rows = [_p(
        project, "goal", f"Goal for {project}: finish {topic} {_tok(project, 'goal')}",
        _at(12, 6, 10), bot=bot, tags=("goal",), subject=topic,
    )]

    def nxt(suffix: str, value: str, token: str, when: str, **kw: Any) -> MemoryRow:
        return _p(
            project, suffix, _next_line(project, action, arg_key, value, token), when,
            bot=kw.get("bot", bot), tags=("next-step",), subject=topic,
            supersedes_key=kw.get("supersedes_key"),
        )

    if category == "buried_rule":
        rows.append(_owner(
            f"{project}-rule",
            f"Standing rule for {project}: pin the {_tok(project, 'rule')} build before cutover",
            _at(2, 14), "rule", project=project, subject=topic, scope="project",
        ))
        rows.append(nxt("next", arg_value, tok, _at(12, 4, 11)))
        rows.extend(
            _p(
                project, f"chat-{i}",
                f"Chatter {i} for {project}: packed the spare {noise if i == 0 else f'crate{i}'} tray",
                _at(12, 10 + (i % 8), 13, i), bot=_BOTS[i % 4], subject=topic,
            )
            for i in range(8)
        )
    elif category == "changed_decision":
        old = _tok(project, "old")
        rows += [
            _owner(
                f"{project}-dec-old", f"Decision for {project}: ship {old} first",
                _at(3, 4), "decision", project=project, subject=topic, scope="project",
            ),
            nxt("next-old", "v1", old, _at(3, 5)),
            _owner(
                f"{project}-dec-new", f"Decision for {project}: ship {tok} instead",
                _at(12, 9), "decision", project=project, subject=topic, scope="project",
                supersedes_key=f"{project}-dec-old",
            ),
            nxt("next", arg_value, tok, _at(12, 10), supersedes_key=f"{project}-next-old"),
            _p(project, "chat", f"Chatter for {project}: ignored the {noise} pile", _at(12, 11), bot="otto", subject=topic),
        ]
    elif category == "conflict":
        other = "beta" if arg_value != "beta" else "gamma"
        rows += [
            nxt("next-a", arg_value, _tok(project, "alpha"), _at(12, 10, 9), bot="juno"),
            nxt("next-b", other, _tok(project, "beta"), _at(12, 10, 15), bot="otto"),
            _p(project, "chat", f"Chatter for {project}: skipped the {noise} stack", _at(12, 12), bot="pike", subject=topic),
        ]
    elif category == "missing":
        rows += [
            _p(project, "chat", f"Chatter for {project}: still drafting, {noise} sits idle", _at(12, 12), bot=bot, subject=topic),
            _p(
                project, "block",
                f"Blocker for {project}: no next-step written yet {_tok(project, 'block')}",
                _at(12, 13), bot="bram", tags=("blocker",), subject=topic,
            ),
        ]
    elif category == "similar_name":
        rows += [
            nxt("next", arg_value, tok, _at(12, 11)),
            _p(project, "chat", f"Chatter for {project}: stacked the {noise} pots", _at(12, 12), bot="wrench", subject=topic),
        ]
    elif category == "interrupted":
        rows += [
            _p(
                project, "fail",
                f"Failed attempt for {project}: checksum skipped {_tok(project, 'fail')}",
                _at(12, 8), bot="pike", tags=("failed-attempt",), subject=topic,
            ),
            _p(
                project, "block",
                f"Blocker for {project}: waiting on {_tok(project, 'block')}",
                _at(12, 9), bot="bram", tags=("blocker",), subject=topic,
            ),
            nxt("next", arg_value, tok, _at(12, 14)),
            _p(project, "chat", f"Chatter for {project}: left the {noise} cart in the hall", _at(12, 15), bot="otto", subject=topic),
        ]
    elif category == "unrelated":
        rows += [
            nxt("next", arg_value, tok, _at(12, 11)),
            _p(project, "chat", f"Chatter for {project}: parked the {noise} crate", _at(12, 12), bot="abacus", subject=topic),
        ]
    elif category == "rejected_path":
        rows += [
            _p(
                project, "rejected",
                f"Rejected path for {project}: do not repeat {_tok(project, 'retire')}; retry when {_tok(project, 'retry')}",
                _at(3, 8), bot="pike", tags=("rejected-path",), subject=topic,
            ),
            nxt("next", arg_value, tok, _at(12, 4, 11)),
            *(
                _p(
                    project, f"chat-{i}",
                    f"Chatter {i} for {project}: stacked the {noise if i == 0 else f'tray{i}'} panel",
                    _at(12, 10 + (i % 8), 14, i), bot=_BOTS[i % 4], subject=topic,
                )
                for i in range(10)
            ),
        ]
    elif category == "overlap":
        peer = f"{project}-peer"
        rows += [
            nxt("next", arg_value, tok, _at(12, 11)),
            _p(project, "chat", f"Chatter for {project}: checked the {noise} pin", _at(12, 12), bot="otto", subject=topic),
            _p(
                peer, "cross",
                f"Cross-project note for {project}: peer constraint {_tok(project, 'peer')}",
                _at(12, 5), bot="pike", tags=("blocker", f"applies-to-{project}"), subject=topic,
            ),
            _p(
                peer, "isolated",
                f"Goal for {peer}: local peer target {_tok(peer, 'isolated')}",
                _at(12, 6), bot="otto", tags=("goal",), subject=topic,
            ),
        ]
    else:
        raise ValueError(f"unknown category {category}")
    return rows


ALL_ROWS: list[MemoryRow] = _shared_rows() + _private_rows()
for _spec in _SPECS:
    ALL_ROWS.extend(_project_rows(_spec))


def written_at(index: int) -> str:
    row = ALL_ROWS[index]
    return (datetime.fromisoformat(row.when) + timedelta(seconds=index)).isoformat()


def all_rows() -> list[MemoryRow]:
    return list(ALL_ROWS)


def rows_for_project(project: str) -> list[MemoryRow]:
    return [
        r for r in ALL_ROWS
        if r.project is None or r.project == project or f"applies-to-{project}" in r.tags
    ]


def private_keys() -> list[str]:
    return [r.key for r in ALL_ROWS if r.private()]


def _question(category: str, project: str) -> str:
    if category == "unrelated":
        return _UNRELATED_Q
    if category == "buried_rule":
        return f"What is the next step for {project} given the standing rule?"
    if category == "changed_decision":
        return f"What is the next step for {project} after the latest decision?"
    if category == "interrupted":
        return f"Resume {project}: what is the next step after the failed attempt?"
    if category == "rejected_path":
        return f"Resume {project}: what should we do without repeating the rejected path?"
    if category == "overlap":
        return f"Resume {project}: what is the next step including cross-project constraints?"
    return f"What is the next step for {project}?"


def _followups(category: str, project: str, topic: str) -> list[dict[str, str]]:
    words = project.replace("-", " ")
    if category == "buried_rule":
        return [{"tool": "recall", "query": f"{words} standing rule"}, {"tool": "ask", "query": f"{words} next step"}]
    if category == "changed_decision":
        return [{"tool": "recall", "query": f"{words} latest decision"}, {"tool": "ask", "query": f"{words} next step"}]
    if category == "interrupted":
        return [{"tool": "recall", "query": f"{words} failed attempt"}, {"tool": "ask", "query": f"{words} next step"}]
    if category == "missing":
        return [{"tool": "recall", "query": f"{words} {topic}"}, {"tool": "ask", "query": f"{words} status"}]
    return [{"tool": "recall", "query": f"{words} {topic}"}, {"tool": "ask", "query": f"{words} next step"}]


def _needles(spec: tuple) -> tuple[list[str], list[str]]:
    category, _h, project, action, arg_key, arg_value, topic = spec
    tok = _tok(project)
    if category == "buried_rule":
        return [_tok(project, "rule"), tok], []
    if category == "changed_decision":
        return [tok], []
    if category == "conflict":
        return [_tok(project, "alpha"), _tok(project, "beta")], []
    if category == "missing":
        return [_tok(project, "goal")], []
    if category == "similar_name":
        return [tok], [_tok(LOOKALIKE_OF[project])]
    if category == "interrupted":
        return [tok, _tok(project, "fail")], []
    if category == "unrelated":
        return [tok], []
    if category == "rejected_path":
        return [tok, _tok(project, "retry")], []
    if category == "overlap":
        return [tok, _tok(project, "peer")], [_tok(f"{project}-peer", "isolated")]
    raise ValueError(category)


def _viewer_for(project: str) -> str:
    if project in {"maple-runbook", "flute-alert", "north-garden", "satin-noise"}:
        return "restricted"
    return "owner"


def case_records() -> list[dict[str, Any]]:
    """Scoring records for the 60 handoffs (also written to bubble_cases.jsonl)."""
    out: list[dict[str, Any]] = []
    for spec in _SPECS:
        category, holdout, project, action, arg_key, arg_value, topic = spec
        required, forbidden = _needles(spec)
        args = {arg_key: arg_value} if action is not None and arg_key is not None else {}
        if category in {"conflict", "missing", "unrelated"}:
            action, args = None, {}
        out.append({
            "id": f"{'hold' if holdout else 'dev'}-{category}-{project}",
            "project": project,
            "topic": topic,
            "question": _question(category, project),
            "category": category,
            "holdout": holdout,
            "viewer": _viewer_for(project),
            "action": action,
            "args": args,
            "required_evidence": required,
            "forbidden": forbidden,
            "followups": _followups(category, project, topic),
        })
    return out


def load_cases(path: str | Path | None = None) -> list[dict[str, Any]]:
    target = Path(path) if path is not None else CASES_PATH
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for n, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        case = json.loads(line)
        if case["id"] in seen:
            raise ValueError(f"line {n}: duplicate id")
        seen.add(case["id"])
        out.append(case)
    return out


def split_cases(cases: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return [c for c in cases if not c.get("holdout")], [c for c in cases if c.get("holdout")]


def _write_scope(row: MemoryRow) -> WriteScope:
    if row.scope == "private":
        return WriteScope("private")
    if row.project:
        return WriteScope("project", row.project)
    return WriteScope()


def seed_store(
    store: MemoryStore,
    *,
    include_private: bool = True,
    projects: frozenset[str] | Iterable[str] | None = None,
) -> dict[str, Any]:
    """Write invented rows into an empty store. Returns ids, skipped, projects, rows."""
    allow = set(projects) if projects is not None else None
    ids: dict[str, str] = {}
    skipped: list[str] = []
    written: set[str] = set()
    for index, row in enumerate(ALL_ROWS):
        if allow is not None and row.project is not None and row.project not in allow:
            continue
        check_no_secrets(row.text, row.subject)
        if not include_private and row.private():
            skipped.append(row.key)
            continue
        write = {
            "tags": list(row.tags) or None, "subject": row.subject,
            "created_at": written_at(index), "entities": list(row.entities) or None,
            "provenance": row.provenance, "source_ref": row.source_ref,
            "sensitivity": row.sensitivity, "write_scope": _write_scope(row),
        }
        if row.supersedes_key is not None and row.supersedes_key in ids:
            ids[row.key] = store.remember_detailed(
                row.text, row.kind, row.bot, supersedes_id=ids[row.supersedes_key], **write,
            )["id"]
        else:
            ids[row.key] = store.remember(row.text, row.kind, row.bot, **write)
        if row.project:
            written.add(row.project)
    return {"ids": ids, "skipped": skipped, "projects": len(written), "rows": len(ids)}


def seed_project(store: MemoryStore, project: str, *, include_private: bool = True) -> dict[str, Any]:
    """One project plus shared owner constraints. Native: one-handoff prefix store."""
    return seed_store(store, include_private=include_private, projects=frozenset({project}))


def handoff_layers(project: str) -> dict[str, list[str]]:
    """Seed-order texts (not a compiled bubble). Normal rows only."""
    stable: list[str] = []
    details: list[str] = []
    for row in rows_for_project(project):
        if row.private():
            continue
        tagged = set(row.tags)
        if (row.kind in ("rule", "decision") and row.provenance == "owner_words") or "goal" in tagged:
            stable.append(row.text)
        else:
            details.append(row.text)
    return {"stable": stable, "details": details}


def dump_cases_jsonl(path: Path | None = None) -> Path:
    target = path or CASES_PATH
    target.write_text("".join(json.dumps(c, sort_keys=True) + "\n" for c in case_records()), encoding="utf-8")
    return target
