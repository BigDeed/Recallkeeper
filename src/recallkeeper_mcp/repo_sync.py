"""Repository connector: sync ADRs and agent rulebooks into Recallkeeper.

Reads a local repository checkout in sorted deterministic order:
  - ADRs / decisions: ``docs/adr/*.md``, ``docs/decisions/*.md``, ``adr/*.md``
  - Agent rulebooks: ``CLAUDE.md``, ``AGENTS.md``, ``.cursor/rules/*.mdc``

Security invariants:
  - Symlinks (files or intermediate directories) and paths resolving outside
    ``repo_path`` are rejected without reading their targets.
  - Files larger than ``MAX_FILE_BYTES`` (256 KiB) are skipped and recorded as errors.
  - Every extracted entry is screened with ``secrets_guard.check_no_secrets`` before
    writing (and during ``dry_run``); blocked secrets are never echoed.
  - Stable ``source_ref`` keys (``repo:<rel_posix>`` or ``repo:<rel_posix>#<slug>``)
    make re-syncs idempotent: unchanged entries are skipped, changed entries supersede,
    and deprecated/superseded/rejected ADRs retire the active row (unless under legal hold).
"""

from __future__ import annotations

import contextlib
import errno
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recallkeeper_mcp.ingest import value_change
from recallkeeper_mcp.scopes import WriteScope, parse_project, parse_team
from recallkeeper_mcp.secrets_guard import SecretFound, check_no_secrets
from recallkeeper_mcp.store import content_hash

MAX_FILE_BYTES = 256 * 1024
MAX_ENTRY_CHARS = 4000
ADR_DIRS = ("docs/adr", "docs/decisions", "adr")
RULE_FILES = ("CLAUDE.md", "AGENTS.md")
CURSOR_RULES_DIR = ".cursor/rules"

_ACCEPTED_STATUSES = frozenset({"accepted", "approved", "active", "implemented"})
_RETIRED_STATUSES = frozenset({
    "superseded", "deprecated", "rejected", "obsolete", "withdrawn", "retired",
})
_RETIRED_MARKER_RE = re.compile(
    r"(?<!not\s)(?<!never\s)\b(superseded|deprecated|obsolete|withdrawn|rejected|retired)\b"
)
_HEADING_RE = re.compile(r"^#\s+(.+?)\s*$")
_H2_RE = re.compile(r"^##\s+(.+?)\s*$")
_STATUS_LINE_RE = re.compile(r"^\s*(?:\*{1,2})?status(?:\*{1,2})?\s*:\s*(.+?)\s*$", re.IGNORECASE)
_ADR_NUM_RE = re.compile(r"^(?:adr[-_\s]*)?0*(\d+)(?:\b|[-_\s:])", re.IGNORECASE)
_SLUG_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_SUPPORTS_DIR_FD = (
    os.name != "nt"
    and hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
    and os.open in os.supports_dir_fd
)


@dataclass(frozen=True)
class _RepoEntry:
    file: str
    source_ref: str
    action: str  # "upsert" or "retire"
    kind: str  # "decision", "rule", "note"
    provenance: str  # "owner_words" or "imported"
    subject: str | None
    content: str
    tags: list[str]
    status: str = ""
    raw_pieces: tuple[str, ...] = ()


def _slugify(value: str, fallback: str = "section") -> str:
    slug = _SLUG_NON_ALNUM.sub("-", value.strip().lower()).strip("-")
    return (slug[:64].rstrip("-")) or fallback


def _has_symlink_component(root: Path, target: Path) -> bool:
    rel = target.relative_to(root)
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def _read_safe_utf8(root: Path, resolved_root: Path, path: Path) -> tuple[str | None, str | None]:
    """Read a regular non-symlink UTF-8 file under ``root``, capped at ``MAX_FILE_BYTES``.

    Returns ``(text, error_reason)``.
    """
    if path.is_symlink() or _has_symlink_component(root, path):
        return None, "symlink_rejected"
    try:
        resolved = path.resolve()
    except OSError:
        return None, "unresolvable_path"
    if not resolved.is_relative_to(resolved_root):
        return None, "path_escape_rejected"
    if _SUPPORTS_DIR_FD:
        rel = path.relative_to(root)
        parts = rel.parts
        if not parts:
            return None, "not_regular_file"
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        dir_fd = -1
        fd = -1
        try:
            dir_fd = os.open(str(resolved_root), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            for part in parts[:-1]:
                if part in ("", ".", ".."):
                    return None, "path_escape_rejected"
                next_fd = os.open(part, dir_flags, dir_fd=dir_fd)
                os.close(dir_fd)
                dir_fd = next_fd
            leaf = parts[-1]
            if leaf in ("", ".", ".."):
                return None, "path_escape_rejected"
            fd = os.open(leaf, file_flags, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                return None, "symlink_rejected"
            return None, f"open_failed:{type(exc).__name__}"
        finally:
            if dir_fd >= 0:
                os.close(dir_fd)
    else:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(str(path), flags)
        except OSError as exc:
            return None, f"open_failed:{type(exc).__name__}"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, "not_regular_file"
        if st.st_size > MAX_FILE_BYTES:
            return None, f"file_too_large:{st.st_size}"
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(MAX_FILE_BYTES + 1)
    except OSError as exc:
        return None, f"read_failed:{type(exc).__name__}"
    finally:
        os.close(fd)
    if len(raw) > MAX_FILE_BYTES:
        return None, f"file_too_large:{len(raw)}"
    try:
        return raw.decode("utf-8"), None
    except UnicodeDecodeError:
        return None, "invalid_utf8"


def _strip_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Strip leading YAML frontmatter block and capture simple scalar ``key: value`` pairs."""
    norm = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    first_nl = norm.find("\n")
    if first_nl == -1 or norm[:first_nl].rstrip(" \t") != "---":
        return {}, norm
    content_start = first_nl + 1
    end = norm.find("\n---", first_nl)
    if end == -1:
        return {}, norm
    after_marker = norm.find("\n", end + 4)
    if after_marker == -1:
        fm_block = norm[content_start:end]
        body = ""
    else:
        marker_tail = norm[end + 4 : after_marker]
        if marker_tail.rstrip(" \t"):
            return {}, norm
        fm_block = norm[content_start:end]
        body = norm[after_marker + 1 :]
    meta: dict[str, str] = {}
    for line in fm_block.splitlines():
        if ":" not in line or line.startswith((" ", "\t", "#")):
            continue
        key, val = line.split(":", 1)
        cleaned = val.strip().strip('"').strip("'")
        k = key.strip().lower()
        if k and cleaned:
            meta[k] = cleaned
    return meta, body


def _split_h2_sections(text: str) -> list[tuple[str | None, str]]:
    """Split markdown on ``## `` headings outside fenced code blocks."""
    sections: list[tuple[str | None, str]] = []
    heading: str | None = None
    buf: list[str] = []
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        fm = _FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if fence is None:
                fence = (marker[0], len(marker))
            elif (
                marker[0] == fence[0]
                and len(marker) >= fence[1]
                and not line[fm.end() :].strip()
            ):
                fence = None
            buf.append(line)
            continue
        if fence is None:
            hm = _H2_RE.match(line)
            if hm:
                body = "\n".join(buf).strip()
                if heading is not None or body:
                    sections.append((heading, body))
                heading = hm.group(1).strip()
                buf = []
                continue
        buf.append(line)
    tail = "\n".join(buf).strip()
    if heading is not None or tail:
        sections.append((heading, tail))
    return sections


def _chunk_text(text: str, limit: int = MAX_ENTRY_CHARS) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= limit:
        return [clean]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for para in re.split(r"\n{2,}", clean):
        piece = para.strip()
        if not piece:
            continue
        if len(piece) > limit:
            if cur:
                chunks.append("\n\n".join(cur))
                cur = []
                cur_len = 0
            for start in range(0, len(piece), limit):
                chunks.append(piece[start : start + limit].strip())
            continue
        extra = len(piece) + (2 if cur else 0)
        if cur_len + extra > limit and cur:
            chunks.append("\n\n".join(cur))
            cur = [piece]
            cur_len = len(piece)
        else:
            cur.append(piece)
            cur_len += extra
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def _extract_adr_status(meta: dict[str, str], body: str, sections: list[tuple[str | None, str]]) -> str:
    raw = meta.get("status", "")
    if not raw:
        for heading, content in sections:
            if heading and heading.strip().lower() == "status":
                for line in content.splitlines():
                    stripped = line.strip()
                    if stripped:
                        raw = stripped
                        break
                break
    if not raw:
        for line in body.splitlines():
            m = _STATUS_LINE_RE.match(line)
            if m:
                raw = m.group(1)
                break
    cleaned = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", raw.strip())
    cleaned = re.sub(r"[*_`]+", "", cleaned).strip().lower()
    cleaned = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", cleaned)
    cleaned = re.sub(r"^\[[ x]\]\s*", "", cleaned)
    if not cleaned:
        return "proposed"
    word = re.split(r"[\s,;:()/-]+", cleaned, maxsplit=1)[0]
    if word in _RETIRED_STATUSES:
        return word
    rm = _RETIRED_MARKER_RE.search(cleaned)
    if rm:
        return rm.group(1)
    return word or "proposed"


def _adr_subject(title: str, stem: str) -> str:
    for candidate in (title, stem):
        m = _ADR_NUM_RE.match(candidate.strip())
        if m:
            return f"adr-{int(m.group(1))}"
    return _slugify(title or stem, fallback="adr")


def _parse_adr(
    rel_posix: str,
    stem: str,
    raw_text: str,
    *,
    approve_decisions: bool,
) -> list[_RepoEntry]:
    meta, body = _strip_frontmatter(raw_text)
    sections = _split_h2_sections(body)
    title = ""
    for line in body.splitlines():
        hm = _HEADING_RE.match(line)
        if hm:
            title = hm.group(1).strip()
            break
    if not title:
        title = meta.get("title") or stem.replace("-", " ").replace("_", " ").strip()
    status = _extract_adr_status(meta, body, sections)
    subject = _adr_subject(title, stem)
    tags = ["repo-sync", "adr", f"status:{status}"]
    source_ref = f"repo:{rel_posix}"

    if status in _RETIRED_STATUSES:
        return [
            _RepoEntry(
                file=rel_posix,
                source_ref=source_ref,
                action="retire",
                kind="decision",
                provenance="owner_words" if approve_decisions else "imported",
                subject=subject,
                content=title,
                tags=tags,
                status=status,
                raw_pieces=(title,),
            )
        ]

    summary = ""
    for heading, content in sections:
        if heading and heading.strip().lower() == "decision" and content.strip():
            summary = content.strip()
            break
    if not summary:
        parts = [
            content.strip()
            for heading, content in sections
            if (heading is None or heading.strip().lower() not in ("status",)) and content.strip()
        ]
        summary = "\n\n".join(parts)
    # Remove standalone `# Title` or `Status: ...` lines when falling back to body text.
    filtered_lines = [
        line
        for line in summary.splitlines()
        if not _HEADING_RE.match(line) and not _STATUS_LINE_RE.match(line)
    ]
    summary = "\n".join(filtered_lines).strip()
    if summary:
        combined = f"{title}: {summary}"
    else:
        combined = title
    if len(combined) > MAX_ENTRY_CHARS:
        combined = combined[: MAX_ENTRY_CHARS - 3].rstrip() + "..."

    is_accepted = status in _ACCEPTED_STATUSES
    kind = "decision" if is_accepted else "note"
    provenance = "owner_words" if (is_accepted and approve_decisions) else "imported"
    return [
        _RepoEntry(
            file=rel_posix,
            source_ref=source_ref,
            action="upsert",
            kind=kind,
            provenance=provenance,
            subject=subject,
            content=combined,
            tags=tags,
            status=status,
            raw_pieces=(title, summary),
        )
    ]


def _parse_rules(
    rel_posix: str,
    stem: str,
    raw_text: str,
    *,
    approve_decisions: bool,
) -> list[_RepoEntry]:
    meta, body = _strip_frontmatter(raw_text)
    sections = _split_h2_sections(body)
    provenance = "owner_words" if approve_decisions else "imported"
    tags = ["repo-sync", "rule"]
    entries: list[_RepoEntry] = []

    if len(sections) == 1 and sections[0][0] is None:
        text = sections[0][1].strip()
        if not text:
            return []
        desc = meta.get("description", "").strip()
        if desc and desc not in text:
            text = f"{desc}\n\n{text}"
        chunks = _chunk_text(text)
        base_subject = _slugify(desc or stem, fallback="rule")
        for idx, chunk in enumerate(chunks, start=1):
            suffix = "" if idx == 1 else f"#p{idx}"
            entries.append(
                _RepoEntry(
                    file=rel_posix,
                    source_ref=f"repo:{rel_posix}{suffix}",
                    action="upsert",
                    kind="rule",
                    provenance=provenance,
                    subject=base_subject,
                    content=chunk,
                    tags=tags,
                    raw_pieces=(desc, text) if desc else (text,),
                )
            )
        return entries

    used_slugs: dict[str, int] = {}
    for heading, content in sections:
        text = content.strip()
        if not text:
            continue
        if heading is None and all(
            not ln.strip() or bool(_HEADING_RE.match(ln)) for ln in text.splitlines()
        ):
            continue
        raw_slug = _slugify(heading or "intro", fallback="intro")
        count = used_slugs.get(raw_slug, 0) + 1
        used_slugs[raw_slug] = count
        slug = raw_slug if count == 1 else f"{raw_slug}-{count}"
        full = f"{heading}: {text}" if heading else text
        chunks = _chunk_text(full)
        subject = _slugify(heading or stem, fallback="rule")
        for idx, chunk in enumerate(chunks, start=1):
            piece_suffix = "" if idx == 1 else f"-p{idx}"
            entries.append(
                _RepoEntry(
                    file=rel_posix,
                    source_ref=f"repo:{rel_posix}#{slug}{piece_suffix}",
                    action="upsert",
                    kind="rule",
                    provenance=provenance,
                    subject=subject,
                    content=chunk,
                    tags=tags,
                    raw_pieces=(heading, text) if heading else (text,),
                )
            )
    return entries


def _discover_files(root: Path, resolved_root: Path) -> tuple[list[tuple[Path, str]], list[dict[str, str]]]:
    """Return ``(files, errors)`` as ``(path, kind_tag)`` sorted by POSIX relative path."""
    found: dict[str, tuple[Path, str]] = {}
    errors: list[dict[str, str]] = []

    def _consider_dir(rel_dir: str, pattern: str, fkind: str) -> None:
        d = root / rel_dir
        if d.is_symlink():
            errors.append({"file": rel_dir, "reason": "symlink_rejected"})
            return
        if not d.exists():
            return
        if _has_symlink_component(root, d):
            errors.append({"file": rel_dir, "reason": "symlink_rejected"})
            return
        if not d.is_dir():
            return
        if not d.resolve().is_relative_to(resolved_root):
            errors.append({"file": rel_dir, "reason": "path_escape_rejected"})
            return
        for child in sorted(d.glob(pattern)):
            rel = child.relative_to(root).as_posix()
            if child.is_symlink():
                errors.append({"file": rel, "reason": "symlink_rejected"})
                continue
            found.setdefault(rel, (child, fkind))

    for adr_dir in ADR_DIRS:
        _consider_dir(adr_dir, "*.md", "adr")
    for name in RULE_FILES:
        p = root / name
        if p.is_symlink():
            errors.append({"file": name, "reason": "symlink_rejected"})
            continue
        if p.exists():
            found.setdefault(name, (p, "rule"))
    _consider_dir(CURSOR_RULES_DIR, "*.mdc", "rule")

    return [found[k] for k in sorted(found)], errors


def _is_pg_store(store: Any) -> bool:
    return (
        getattr(store, "db_path", None) is None
        and hasattr(store, "_fetchone")
        and hasattr(store, "_fetchall")
    )


def _find_active_by_source_ref(
    store: Any, source_ref: str, write_scope: WriteScope
) -> dict[str, Any] | None:
    if _is_pg_store(store):
        lock = getattr(store, "_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            row = store._fetchone(
                "SELECT id, content, kind, content_hash, provenance, legal_hold, scope, scope_key "
                "FROM memories "
                "WHERE source_ref = %s AND forgotten_at IS NULL AND superseded_by IS NULL "
                "AND scope = %s AND COALESCE(scope_key, '') = %s "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                [source_ref, write_scope.scope, write_scope.key or ""],
            )
        return dict(row) if row is not None else None
    with store._read_scope():
        row = store._conn.execute(
            "SELECT id, content, kind, content_hash, provenance, legal_hold, scope, scope_key "
            "FROM memories "
            "WHERE source_ref = ? AND forgotten_at IS NULL AND superseded_by IS NULL "
            "AND scope = ? AND COALESCE(scope_key, '') = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1",
            (source_ref, write_scope.scope, write_scope.key or ""),
        ).fetchone()
    return dict(row) if row is not None else None


_CONFLICT_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "onto",
    "always", "never", "use", "using", "must", "should", "shall", "policy",
    "rule", "rules", "note", "notes", "section", "guideline", "guidelines",
    "enable", "enabled", "disable", "disabled", "allow", "allowed",
    "forbid", "forbidden", "require", "required", "keep", "make", "set",
    "all", "any", "not", "are", "was", "were", "will", "can", "may",
    "per", "via", "over", "under", "when", "then", "than", "only", "also",
    "each", "more", "less", "repo", "sync", "adr", "second", "minute",
    "hour", "day", "week", "default", "value", "setting", "config",
})
_TOKEN_RE = re.compile(r"[a-z][a-z0-9]{2,}")


def _stem_token(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es"):
        base = word[:-2]
        if base.endswith(("s", "x", "z", "ch", "sh")):
            return base
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _topic_tokens(text: str) -> frozenset[str]:
    tokens: set[str] = set()
    for raw in _TOKEN_RE.findall(text.lower()):
        stem = _stem_token(raw)
        if stem in _CONFLICT_STOPWORDS or raw in _CONFLICT_STOPWORDS:
            continue
        tokens.add(stem)
    return frozenset(tokens)


def _find_active_by_file_prefix(
    store: Any, rel_posix: str, write_scope: WriteScope
) -> list[dict[str, Any]]:
    prefix = f"repo:{rel_posix}"
    escaped = (prefix + "#").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    if _is_pg_store(store):
        lock = getattr(store, "_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            rows = store._fetchall(
                "SELECT id, content, kind, content_hash, provenance, legal_hold, source_ref "
                "FROM memories "
                "WHERE (source_ref = %s OR source_ref LIKE %s ESCAPE '\\') "
                "AND forgotten_at IS NULL AND superseded_by IS NULL "
                "AND scope = %s AND COALESCE(scope_key, '') = %s "
                "ORDER BY created_at DESC, id DESC",
                [prefix, escaped, write_scope.scope, write_scope.key or ""],
            )
        return [dict(r) for r in rows]
    with store._read_scope():
        rows = store._conn.execute(
            "SELECT id, content, kind, content_hash, provenance, legal_hold, source_ref "
            "FROM memories "
            "WHERE (source_ref = ? OR source_ref LIKE ? ESCAPE '\\') "
            "AND forgotten_at IS NULL AND superseded_by IS NULL "
            "AND scope = ? AND COALESCE(scope_key, '') = ? "
            "ORDER BY created_at DESC, id DESC",
            (prefix, escaped, write_scope.scope, write_scope.key or ""),
        ).fetchall()
    return [dict(r) for r in rows]


def _detect_conflicts(
    store: Any,
    write_scope: WriteScope,
    pending_upserts: dict[str, dict[str, Any]],
    pending_retired_ids: set[str],
) -> list[dict[str, Any]]:
    if _is_pg_store(store):
        lock = getattr(store, "_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            rows = store._fetchall(
                "SELECT id, content, subject, source_ref, kind, note, content_hash "
                "FROM memories "
                "WHERE forgotten_at IS NULL AND superseded_by IS NULL "
                "AND scope = %s AND COALESCE(scope_key, '') = %s "
                "ORDER BY created_at ASC, id ASC",
                [write_scope.scope, write_scope.key or ""],
            )
    else:
        with store._read_scope():
            rows = store._conn.execute(
                "SELECT id, content, subject, source_ref, kind, note, content_hash "
                "FROM memories "
                "WHERE forgotten_at IS NULL AND superseded_by IS NULL "
                "AND scope = ? AND COALESCE(scope_key, '') = ? "
                "ORDER BY created_at ASC, id ASC",
                (write_scope.scope, write_scope.key or ""),
            ).fetchall()
    active: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = dict(row)
        if item["id"] in pending_retired_ids:
            continue
        ref = item.get("source_ref") or ""
        if ref and ref in pending_upserts:
            continue
        active[item["id"]] = item
    for ref, item in pending_upserts.items():
        active[item["id"]] = item

    groups: dict[str, list[dict[str, Any]]] = {}
    for item in active.values():
        subj = (item.get("subject") or "").strip().lower()
        if not subj:
            continue
        groups.setdefault(subj, []).append(item)

    conflicts: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _check_pair(a: dict[str, Any], b: dict[str, Any], label: str) -> None:
        if a.get("content_hash") == b.get("content_hash"):
            return
        aid, bid = str(a["id"]), str(b["id"])
        pair = (aid, bid) if aid <= bid else (bid, aid)
        if pair in seen_pairs:
            return
        reasons = value_change(str(a["content"]), str(b["content"]))
        if reasons:
            seen_pairs.add(pair)
            conflicts.append(
                {
                    "subject": label,
                    "ids": [a["id"], b["id"]],
                    "source_refs": [a.get("source_ref"), b.get("source_ref")],
                    "reasons": reasons,
                }
            )

    for subj, items in sorted(groups.items()):
        if len(items) < 2:
            continue
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                _check_pair(items[i], items[j], subj)

    # Also compare differently titled items sharing a subject token or >=2 content tokens.
    items_list = list(active.values())
    subj_index: dict[str, list[int]] = {}
    body_index: dict[str, list[int]] = {}
    meta: list[tuple[str, frozenset[str], frozenset[str]]] = []
    for idx, item in enumerate(items_list):
        subj = (item.get("subject") or "").strip().lower()
        s_tokens = _topic_tokens(subj)
        b_tokens = _topic_tokens(str(item.get("content") or ""))
        meta.append((subj, s_tokens, b_tokens))
        for tok in s_tokens:
            subj_index.setdefault(tok, []).append(idx)
        for tok in b_tokens:
            body_index.setdefault(tok, []).append(idx)

    candidate_pairs: set[tuple[int, int]] = set()
    for idxs in subj_index.values():
        if 1 < len(idxs) <= 64:
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    candidate_pairs.add((idxs[i], idxs[j]))
    body_shared: dict[tuple[int, int], int] = {}
    for idxs in body_index.values():
        if len(idxs) > 1 and len(idxs) <= 64:
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    p = (idxs[i], idxs[j])
                    body_shared[p] = body_shared.get(p, 0) + 1
    for p, count in body_shared.items():
        if count >= 2:
            candidate_pairs.add(p)

    for i, j in sorted(candidate_pairs):
        sa, _, _ = meta[i]
        sb, _, _ = meta[j]
        if sa and sa == sb:
            continue
        label = " / ".join(sorted(x for x in (sa, sb) if x)) or "rule"
        _check_pair(items_list[i], items_list[j], label)
    return conflicts


def sync_repo(
    store: Any,
    repo_path: str | Path,
    *,
    project: str | None = None,
    team: str | None = None,
    source_bot: str = "system",
    approve_decisions: bool = False,
    dry_run: bool = False,
    check_conflicts: bool = False,
    client_id: str = "fleet",
) -> dict[str, Any]:
    """Sync ADRs and rulebooks from ``repo_path`` into ``store``."""
    if project and team:
        raise ValueError("Pass either project or team, not both.")
    team_slug = parse_team(team)
    project_slug = parse_project(project)
    if team_slug:
        write_scope = WriteScope("team", team_slug)
    elif project_slug:
        write_scope = WriteScope("project", project_slug)
    else:
        write_scope = WriteScope("shared")

    root = Path(repo_path)
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Repository path is not a directory: {repo_path}")
    resolved_root = root.resolve()

    files, errors = _discover_files(root, resolved_root)
    imported = 0
    superseded = 0
    retired = 0
    skipped = 0
    secrets_blocked = 0
    pending_upserts: dict[str, dict[str, Any]] = {}
    pending_retired_ids: set[str] = set()

    for path, fkind in files:
        rel_posix = path.relative_to(root).as_posix()
        text, err = _read_safe_utf8(root, resolved_root, path)
        if err is not None or text is None:
            errors.append({"file": rel_posix, "reason": err or "read_failed"})
            continue
        if fkind == "adr":
            entries = _parse_adr(rel_posix, path.stem, text, approve_decisions=approve_decisions)
        else:
            entries = _parse_rules(rel_posix, path.stem, text, approve_decisions=approve_decisions)

        emitted_refs: set[str] = set()
        file_had_secret_block = False
        for entry in entries:
            emitted_refs.add(entry.source_ref)
            try:
                check_no_secrets(entry.source_ref, cards=False)
                check_no_secrets(entry.content, entry.subject, " ".join(entry.tags))
                for piece in entry.raw_pieces:
                    if piece:
                        check_no_secrets(piece)
                        for line in piece.splitlines():
                            if line.strip():
                                check_no_secrets(line)
            except (SecretFound, ValueError):
                file_had_secret_block = True
                secrets_blocked += 1
                errors.append({"file": rel_posix, "reason": "secret_blocked"})
                continue

            existing = _find_active_by_source_ref(store, entry.source_ref, write_scope)
            if entry.action == "retire":
                if existing is None:
                    skipped += 1
                    continue
                if existing.get("legal_hold"):
                    errors.append({"file": rel_posix, "reason": "legal_hold"})
                    continue
                if not dry_run:
                    store.forget(
                        existing["id"],
                        f"ADR marked {entry.status} in {rel_posix}",
                        source_bot,
                        client_id=client_id,
                    )
                pending_retired_ids.add(str(existing["id"]))
                retired += 1
                continue

            new_hash = content_hash(entry.content)
            if existing is not None:
                same_content = existing.get("content_hash") == new_hash
                same_auth = (existing.get("provenance") == entry.provenance) or not (
                    approve_decisions and entry.provenance == "owner_words"
                )
                if same_content and same_auth:
                    skipped += 1
                    continue
                if not dry_run:
                    out = store.supersede_detailed(
                        existing["id"],
                        entry.content,
                        source_bot,
                        kind=entry.kind,
                        tags=entry.tags,
                        subject=entry.subject,
                        provenance=entry.provenance,
                        source_ref=entry.source_ref,
                        client_id=client_id,
                    )
                    pending_upserts[entry.source_ref] = {
                        "id": out["id"],
                        "content": entry.content,
                        "subject": entry.subject,
                        "source_ref": entry.source_ref,
                        "content_hash": new_hash,
                    }
                else:
                    pending_upserts[entry.source_ref] = {
                        "id": f"dry-run:{entry.source_ref}",
                        "content": entry.content,
                        "subject": entry.subject,
                        "source_ref": entry.source_ref,
                        "content_hash": new_hash,
                    }
                superseded += 1
                continue

            if not dry_run:
                out = store.remember_detailed(
                    entry.content,
                    entry.kind,
                    source_bot,
                    tags=entry.tags,
                    subject=entry.subject,
                    provenance=entry.provenance,
                    source_ref=entry.source_ref,
                    write_scope=write_scope,
                    client_id=client_id,
                )
                if out.get("duplicate"):
                    skipped += 1
                    continue
                pending_upserts[entry.source_ref] = {
                    "id": out["id"],
                    "content": entry.content,
                    "subject": entry.subject,
                    "source_ref": entry.source_ref,
                    "content_hash": new_hash,
                }
            else:
                pending_upserts[entry.source_ref] = {
                    "id": f"dry-run:{entry.source_ref}",
                    "content": entry.content,
                    "subject": entry.subject,
                    "source_ref": entry.source_ref,
                    "content_hash": new_hash,
                }
            imported += 1

        if not file_had_secret_block:
            for stale in _find_active_by_file_prefix(store, rel_posix, write_scope):
                if stale.get("source_ref") in emitted_refs:
                    continue
                if stale.get("legal_hold"):
                    errors.append({"file": rel_posix, "reason": "legal_hold"})
                    continue
                if not dry_run:
                    store.forget(
                        stale["id"],
                        f"Section removed or renamed in {rel_posix}",
                        source_bot,
                        client_id=client_id,
                    )
                pending_retired_ids.add(str(stale["id"]))
                retired += 1

    conflicts: list[dict[str, Any]] = []
    if check_conflicts:
        conflicts = _detect_conflicts(
            store,
            write_scope,
            pending_upserts if dry_run else {},
            pending_retired_ids if dry_run else set(),
        )

    return {
        "repo": str(root),
        "scope": write_scope.scope,
        "scope_key": write_scope.key,
        "dry_run": dry_run,
        "files_scanned": len(files),
        "imported": imported,
        "superseded": superseded,
        "retired": retired,
        "skipped": skipped,
        "secrets_blocked": secrets_blocked,
        "errors": errors,
        "conflicts": conflicts,
    }
