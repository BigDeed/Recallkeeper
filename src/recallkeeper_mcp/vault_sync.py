"""Local Markdown / Obsidian vault connector: sync notes into Recallkeeper.

Recursively discovers ``*.md`` notes in a local vault directory without following
directory or file symlinks, skips hidden dot-directories and build/cache trees,
strips Obsidian ``%%...%%`` comments, parses YAML frontmatter (scalars and lists),
extracts inline ``#hashtags``, screens every note and raw unstripped line with
``secrets_guard.check_no_secrets``, and performs incremental SHA-256 syncs using
stable ``vault:<rel_posix>`` (whole note <= 4000 chars) or
``vault:<rel_posix>#<slug>`` (chunked H2 sections > 4000 chars) ``source_ref`` keys.
"""

from __future__ import annotations

import contextlib
import errno
import fnmatch
import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recallkeeper_mcp import dates, sensitivity
from recallkeeper_mcp.repo_sync import (
    MAX_ENTRY_CHARS,
    _RETIRED_STATUSES,
    _chunk_text,
    _has_symlink_component,
    _is_pg_store,
    _read_safe_utf8,
    _slugify,
    _split_h2_sections,
)
from recallkeeper_mcp.scopes import WriteScope, parse_project, parse_team
from recallkeeper_mcp.secrets_guard import SecretFound, check_no_secrets
from recallkeeper_mcp.site_profile import current_profile
from recallkeeper_mcp.store import content_hash

MAX_VAULT_FILES = 5000
MAX_INLINE_TAGS = 32
MAX_TAG_LEN = 64


class VaultSyncError(ValueError):
    """Raised when vault sync or export refuses an unsafe path or input."""

_IGNORED_DIRS = frozenset({"node_modules", "__pycache__"})
_ALLOWED_KINDS = frozenset({"fact", "decision", "preference", "rule", "event", "note"})
_OWNER_PROVENANCE_KINDS = frozenset({"rule", "decision", "preference"})
_OPT_OUT_VALUES = frozenset({"false", "no", "0", "off"})
_ARCHIVED_STATUSES = _RETIRED_STATUSES | frozenset({"archived"})
_ALLOWED_SENSITIVITIES = frozenset({"normal", *sensitivity.RESTRICTED})
_RETIRED_MARKER_RE = re.compile(
    r"(?<!not\s)(?<!never\s)\b(superseded|deprecated|obsolete|withdrawn|rejected|retired|archived)\b"
)
_H1_RE = re.compile(r"^#\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_INLINE_TAG_RE = re.compile(r"(?:^|[\s(\[,;:])#([A-Za-z][A-Za-z0-9_/-]*)")
_HEX_COLOR_RE = re.compile(r"^(?:[0-9a-f]{3}|[0-9a-f]{6}|[0-9a-f]{8})$")


@dataclass(frozen=True)
class _VaultEntry:
    file: str
    source_ref: str
    kind: str
    provenance: str
    subject: str
    content: str
    tags: list[str]
    event_date: str | None
    target_sensitivity: str | None


def _matches_pattern(rel_posix: str, pattern: str) -> bool:
    pat = pattern.replace("\\", "/").strip()
    if not pat:
        return False
    clean_dir = pat.strip("/")
    if not any(ch in pat for ch in "*?["):
        return rel_posix == clean_dir or rel_posix.startswith(clean_dir + "/")
    if "/" not in pat and fnmatch.fnmatchcase(Path(rel_posix).name, pat):
        return True
    return fnmatch.fnmatchcase(rel_posix, pat)


def _matches_filters(
    rel_posix: str, include: Sequence[str], exclude: Sequence[str]
) -> bool:
    if include and not any(_matches_pattern(rel_posix, pat) for pat in include):
        return False
    if exclude and any(_matches_pattern(rel_posix, pat) for pat in exclude):
        return False
    return True


def _discover_vault_files(
    root: Path,
    resolved_root: Path,
    *,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    max_files: int = MAX_VAULT_FILES,
) -> tuple[list[Path], list[dict[str, str]]]:
    """Recursively discover ``*.md`` files without following symlinks."""
    found: dict[str, Path] = {}
    errors: list[dict[str, str]] = []
    stack: list[Path] = [root]

    while stack:
        cur = stack.pop()
        try:
            children = sorted(cur.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            if cur != root:
                rel = cur.relative_to(root).as_posix()
                errors.append({"file": rel, "reason": f"readdir_failed:{type(exc).__name__}"})
            continue
        subdirs: list[Path] = []
        for child in children:
            name = child.name
            if name.startswith(".") or name in _IGNORED_DIRS:
                continue
            rel = child.relative_to(root).as_posix()
            if child.is_symlink():
                if child.suffix.lower() == ".md" or child.is_dir():
                    errors.append({"file": rel, "reason": "symlink_rejected"})
                continue
            if child.is_dir():
                if _has_symlink_component(root, child):
                    errors.append({"file": rel, "reason": "symlink_rejected"})
                    continue
                try:
                    resolved = child.resolve()
                except OSError:
                    errors.append({"file": rel, "reason": "unresolvable_path"})
                    continue
                if not resolved.is_relative_to(resolved_root):
                    errors.append({"file": rel, "reason": "path_escape_rejected"})
                    continue
                subdirs.append(child)
                continue
            if child.suffix.lower() != ".md":
                continue
            if not _matches_filters(rel, include, exclude):
                continue
            if len(found) >= max_files:
                raise ValueError(f"Vault exceeds max_files limit ({max_files}).")
            found[rel] = child
        stack.extend(reversed(subdirs))

    return [found[k] for k in sorted(found)], errors


def _strip_quotes(val: str) -> str:
    clean = val.strip()
    if len(clean) >= 2 and clean[0] == clean[-1] and clean[0] in ('"', "'"):
        return clean[1:-1].strip()
    return clean


def _split_inline_list(val: str) -> list[str]:
    inner = val.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    items: list[str] = []
    for part in inner.split(","):
        cleaned = _strip_quotes(part)
        if cleaned:
            items.append(cleaned)
    return items


def _parse_vault_frontmatter(text: str) -> tuple[dict[str, str], dict[str, list[str]], str]:
    """Parse leading YAML frontmatter supporting scalars, inline lists, and indented lists."""
    norm = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    first_nl = norm.find("\n")
    if first_nl == -1 or norm[:first_nl].rstrip(" \t") != "---":
        return {}, {}, norm
    content_start = first_nl + 1
    end = norm.find("\n---", first_nl)
    if end == -1:
        return {}, {}, norm
    after_marker = norm.find("\n", end + 4)
    if after_marker == -1:
        fm_block = norm[content_start:end]
        body = ""
    else:
        marker_tail = norm[end + 4 : after_marker]
        if marker_tail.rstrip(" \t"):
            return {}, {}, norm
        fm_block = norm[content_start:end]
        body = norm[after_marker + 1 :]

    scalars: dict[str, str] = {}
    lists: dict[str, list[str]] = {}
    active_list_key: str | None = None

    for line in fm_block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line.startswith((" ", "\t")) and active_list_key is not None:
            if stripped.startswith("- ") or stripped == "-":
                item = _strip_quotes(stripped[1:])
                if item:
                    lists.setdefault(active_list_key, []).append(item)
            continue
        active_list_key = None
        if ":" not in line or line.startswith((" ", "\t")):
            continue
        key_raw, val_raw = line.split(":", 1)
        key = key_raw.strip().lower()
        val = val_raw.strip()
        if not key:
            continue
        if not val:
            if key in ("tags", "aliases"):
                lists.setdefault(key, [])
                active_list_key = key
            continue
        if key in ("tags", "aliases"):
            lists.setdefault(key, []).extend(_split_inline_list(val))
            continue
        scalars[key] = _strip_quotes(val)
    return scalars, lists, body


def _strip_obsidian_comments(text: str) -> str:
    """Strip ``%%...%%`` comment blocks outside fenced code blocks and inline backticks."""
    out: list[str] = []
    fence: tuple[str, int] | None = None
    in_comment = False
    comment_backup: list[str] = []
    lines = text.splitlines(keepends=True)

    for line in lines:
        if not in_comment:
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
                out.append(line)
                continue
        if fence is not None:
            out.append(line)
            continue

        i = 0
        n = len(line)
        backtick_len = 0
        while i < n:
            if in_comment:
                end_idx = line.find("%%", i)
                if end_idx == -1:
                    comment_backup.append(line[i:])
                    i = n
                else:
                    in_comment = False
                    comment_backup.clear()
                    i = end_idx + 2
                continue
            if backtick_len > 0:
                if line[i] == "`":
                    j = i
                    while j < n and line[j] == "`":
                        j += 1
                    run = j - i
                    out.append(line[i:j])
                    if run == backtick_len:
                        backtick_len = 0
                    i = j
                    continue
                out.append(line[i])
                i += 1
                continue
            if line[i] == "`":
                j = i
                while j < n and line[j] == "`":
                    j += 1
                backtick_len = j - i
                out.append(line[i:j])
                i = j
                continue
            if line[i : i + 2] == "%%":
                in_comment = True
                comment_backup = ["%%"]
                i += 2
                continue
            out.append(line[i])
            i += 1

    if in_comment and comment_backup:
        out.extend(comment_backup)
    return "".join(out)


def _strip_inline_code(line: str) -> str:
    """Blank out inline backtick spans so tag extraction ignores code literals."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "`":
            j = i
            while j < n and line[j] == "`":
                j += 1
            tick_len = j - i
            close = line.find("`" * tick_len, j)
            if close == -1:
                out.append(line[i:])
                break
            out.append(" ")
            i = close + tick_len
            continue
        out.append(line[i])
        i += 1
    return "".join(out)


def _normalize_tag(raw: str) -> str | None:
    cleaned = raw.strip().lstrip("#").strip().lower()
    if not cleaned:
        return None
    if _HEX_COLOR_RE.match(cleaned):
        return None
    if len(cleaned) > MAX_TAG_LEN:
        cleaned = cleaned[:MAX_TAG_LEN].rstrip("-_/")
    return cleaned or None


def _extract_tags(frontmatter_tags: Sequence[str], body: str) -> list[str]:
    tags: list[str] = ["vault-sync"]
    seen: set[str] = {"vault-sync"}

    def _add(raw: str) -> None:
        if len(tags) - 1 >= MAX_INLINE_TAGS:
            return
        norm = _normalize_tag(raw)
        if norm and norm not in seen:
            seen.add(norm)
            tags.append(norm)

    for raw in frontmatter_tags:
        _add(raw)

    fence: tuple[str, int] | None = None
    for line in body.splitlines():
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
            continue
        if fence is not None:
            continue
        code_stripped = _strip_inline_code(line)
        for match in _INLINE_TAG_RE.finditer(code_stripped):
            _add(match.group(1))
    return tags


def _extract_h1(body: str) -> tuple[str, str]:
    """Return ``(first_h1_title, body_without_that_h1_line)``."""
    lines = body.splitlines()
    fence: tuple[str, int] | None = None
    for idx, line in enumerate(lines):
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
            continue
        if fence is not None:
            continue
        hm = _H1_RE.match(line)
        if hm:
            title = hm.group(1).strip()
            rest = "\n".join(lines[:idx] + lines[idx + 1 :]).strip()
            return title, rest
    return "", body.strip()


def _extract_status(raw_status: str) -> str:
    cleaned = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", raw_status.strip())
    cleaned = re.sub(r"[*_`]+", "", cleaned).strip().lower()
    if not cleaned:
        return ""
    word = re.split(r"[\s,;:()/-]+", cleaned, maxsplit=1)[0]
    if word in _ARCHIVED_STATUSES:
        return word
    rm = _RETIRED_MARKER_RE.search(cleaned)
    if rm:
        return rm.group(1)
    return word


def _privileged_bot(source_bot: str) -> str:
    prof = current_profile()
    priv = prof.privileged_viewers()
    if source_bot in priv:
        return source_bot
    if prof.owner_id in priv:
        return prof.owner_id
    if priv:
        return sorted(priv)[0]
    return source_bot


@contextlib.contextmanager
def _pg_read_ctx(store: Any):
    acq = getattr(store, "_acquire_read_conn", None)
    if callable(acq):
        with acq():
            yield
        return
    lock = getattr(store, "_lock", None)
    with lock if lock is not None else contextlib.nullcontext():
        yield


def _find_active_by_source_ref(
    store: Any, source_ref: str, write_scope: WriteScope
) -> dict[str, Any] | None:
    if _is_pg_store(store):
        with _pg_read_ctx(store):
            row = store._fetchone(
                "SELECT id, content, kind, note, requested_kind, content_hash, provenance, "
                "sensitivity, legal_hold, scope, scope_key "
                "FROM memories "
                "WHERE source_ref = %s AND forgotten_at IS NULL AND superseded_by IS NULL "
                "AND scope = %s AND COALESCE(scope_key, '') = %s "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                [source_ref, write_scope.scope, write_scope.key or ""],
            )
        return dict(row) if row is not None else None
    with store._read_scope():
        row = store._conn.execute(
            "SELECT id, content, kind, note, requested_kind, content_hash, provenance, "
            "sensitivity, legal_hold, scope, scope_key "
            "FROM memories "
            "WHERE source_ref = ? AND forgotten_at IS NULL AND superseded_by IS NULL "
            "AND scope = ? AND COALESCE(scope_key, '') = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1",
            (source_ref, write_scope.scope, write_scope.key or ""),
        ).fetchone()
    return dict(row) if row is not None else None


def _find_active_by_file_prefix(
    store: Any, rel_posix: str, write_scope: WriteScope
) -> list[dict[str, Any]]:
    prefix = f"vault:{rel_posix}"
    escaped = (prefix + "#").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    if _is_pg_store(store):
        with _pg_read_ctx(store):
            rows = store._fetchall(
                "SELECT id, source_ref, legal_hold FROM memories "
                "WHERE (source_ref = %s OR source_ref LIKE %s ESCAPE '\\') "
                "AND forgotten_at IS NULL AND superseded_by IS NULL "
                "AND scope = %s AND COALESCE(scope_key, '') = %s "
                "ORDER BY created_at DESC, id DESC",
                [prefix, escaped, write_scope.scope, write_scope.key or ""],
            )
        return [dict(r) for r in rows]
    with store._read_scope():
        rows = store._conn.execute(
            "SELECT id, source_ref, legal_hold FROM memories "
            "WHERE (source_ref = ? OR source_ref LIKE ? ESCAPE '\\') "
            "AND forgotten_at IS NULL AND superseded_by IS NULL "
            "AND scope = ? AND COALESCE(scope_key, '') = ? "
            "ORDER BY created_at DESC, id DESC",
            (prefix, escaped, write_scope.scope, write_scope.key or ""),
        ).fetchall()
    return [dict(r) for r in rows]


def _find_all_active_vault_rows(
    store: Any, write_scope: WriteScope
) -> list[dict[str, Any]]:
    if _is_pg_store(store):
        with _pg_read_ctx(store):
            rows = store._fetchall(
                "SELECT id, source_ref, legal_hold FROM memories "
                "WHERE source_ref LIKE 'vault:%' "
                "AND forgotten_at IS NULL AND superseded_by IS NULL "
                "AND scope = %s AND COALESCE(scope_key, '') = %s "
                "ORDER BY created_at DESC, id DESC",
                [write_scope.scope, write_scope.key or ""],
            )
        return [dict(r) for r in rows]
    with store._read_scope():
        rows = store._conn.execute(
            "SELECT id, source_ref, legal_hold FROM memories "
            "WHERE source_ref LIKE 'vault:%' "
            "AND forgotten_at IS NULL AND superseded_by IS NULL "
            "AND scope = ? AND COALESCE(scope_key, '') = ? "
            "ORDER BY created_at DESC, id DESC",
            (write_scope.scope, write_scope.key or ""),
        ).fetchall()
    return [dict(r) for r in rows]


def _screen_raw_text(rel_posix: str, raw_text: str) -> bool:
    """Return True if raw unstripped text passes DLP screening, False if blocked."""
    try:
        check_no_secrets(raw_text)
        for line in raw_text.splitlines():
            if line.strip():
                check_no_secrets(line)
    except (SecretFound, ValueError):
        return False
    return True


def _build_entries(
    rel_posix: str,
    stem: str,
    meta: dict[str, str],
    lists: dict[str, list[str]],
    clean_body: str,
    *,
    kind: str,
    event_date: str | None,
    target_sensitivity: str | None,
    approve_owner: bool,
) -> list[_VaultEntry]:
    h1_title, body_no_h1 = _extract_h1(clean_body)
    title = (
        meta.get("title", "").strip()
        or h1_title
        or stem.replace("-", " ").replace("_", " ").strip()
    )
    if not body_no_h1 and not meta.get("title", "").strip() and not h1_title:
        return []
    subject = _slugify(meta.get("subject", "").strip() or title, fallback="note")
    tags = _extract_tags(lists.get("tags", ()), clean_body)
    provenance = "owner_words" if (approve_owner and kind in _OWNER_PROVENANCE_KINDS) else "imported"
    combined = f"{title}: {body_no_h1}" if body_no_h1 else title

    if len(combined) <= MAX_ENTRY_CHARS:
        return [
            _VaultEntry(
                file=rel_posix,
                source_ref=f"vault:{rel_posix}",
                kind=kind,
                provenance=provenance,
                subject=subject,
                content=combined,
                tags=tags,
                event_date=event_date,
                target_sensitivity=target_sensitivity,
            )
        ]

    sections = _split_h2_sections(body_no_h1)
    entries: list[_VaultEntry] = []
    used_slugs: dict[str, int] = {}
    for heading, content in sections:
        sec_text = content.strip()
        if not sec_text:
            continue
        raw_slug = _slugify(heading or "intro", fallback="intro")
        count = used_slugs.get(raw_slug, 0) + 1
        used_slugs[raw_slug] = count
        slug = raw_slug if count == 1 else f"{raw_slug}-{count}"
        full = f"{heading}: {sec_text}" if heading else f"{title}: {sec_text}"
        sec_subject = _slugify(heading or meta.get("subject", "").strip() or title, fallback="note")
        for idx, chunk in enumerate(_chunk_text(full), start=1):
            piece_suffix = "" if idx == 1 else f"-p{idx}"
            entries.append(
                _VaultEntry(
                    file=rel_posix,
                    source_ref=f"vault:{rel_posix}#{slug}{piece_suffix}",
                    kind=kind,
                    provenance=provenance,
                    subject=sec_subject,
                    content=chunk,
                    tags=list(tags),
                    event_date=event_date,
                    target_sensitivity=target_sensitivity,
                )
            )
    return entries


def _rel_from_vault_ref(ref: str) -> str:
    """Extract the relative vault file path from ``vault:<rel>[#<slug>]``."""
    if not ref.startswith("vault:"):
        return ""
    tail = ref[len("vault:") :]
    lower_tail = tail.lower()
    md_hash_idx = lower_tail.rfind(".md#")
    if md_hash_idx != -1:
        return tail[: md_hash_idx + 3]
    if lower_tail.endswith(".md"):
        return tail
    return tail.split("#", 1)[0]


def _retire_row(
    store: Any,
    row: dict[str, Any],
    rel_posix: str,
    reason: str,
    source_bot: str,
    client_id: str,
    dry_run: bool,
    errors: list[dict[str, str]],
) -> bool:
    if row.get("legal_hold"):
        errors.append({"file": rel_posix, "reason": "legal_hold"})
        return False
    if not dry_run:
        store.forget(row["id"], reason, source_bot, client_id=client_id)
    return True


def sync_vault(
    store: Any,
    vault_path: str | Path,
    *,
    project: str | None = None,
    team: str | None = None,
    source_bot: str = "system",
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    approve_owner: bool = False,
    prune_deleted: bool = True,
    dry_run: bool = False,
    client_id: str = "fleet",
    max_files: int = MAX_VAULT_FILES,
) -> dict[str, Any]:
    """Sync Markdown / Obsidian notes from ``vault_path`` into ``store``."""
    if project and team:
        raise ValueError("Pass either project or team, not both.")
    if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1:
        raise ValueError(f"max_files must be a positive integer, got {max_files!r}")

    team_slug = parse_team(team)
    project_slug = parse_project(project)
    if team_slug:
        write_scope = WriteScope("team", team_slug)
    elif project_slug:
        write_scope = WriteScope("project", project_slug)
    else:
        write_scope = WriteScope("shared")

    root = Path(vault_path)
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Vault path is not a directory: {vault_path}")
    resolved_root = root.resolve()

    files, errors = _discover_vault_files(
        root,
        resolved_root,
        include=include,
        exclude=exclude,
        max_files=max_files,
    )
    imported = 0
    superseded = 0
    retired = 0
    skipped = 0
    secrets_blocked = 0
    errored_files: set[str] = {err["file"] for err in errors}
    handled_files: set[str] = set()
    all_emitted_refs: set[str] = set()

    for path in files:
        rel_posix = path.relative_to(root).as_posix()
        raw_text, err = _read_safe_utf8(root, resolved_root, path)
        if err is not None or raw_text is None:
            errored_files.add(rel_posix)
            errors.append({"file": rel_posix, "reason": err or "read_failed"})
            continue

        if not _screen_raw_text(rel_posix, raw_text):
            errored_files.add(rel_posix)
            secrets_blocked += 1
            errors.append({"file": rel_posix, "reason": "secret_blocked"})
            continue

        meta, lists, body = _parse_vault_frontmatter(raw_text)
        sync_flag = (meta.get("sync") or meta.get("recallkeeper") or "").strip().lower()
        status = _extract_status(meta.get("status", ""))
        if sync_flag in _OPT_OUT_VALUES or status in _ARCHIVED_STATUSES:
            handled_files.add(rel_posix)
            existing_rows = _find_active_by_file_prefix(store, rel_posix, write_scope)
            if not existing_rows:
                skipped += 1
                continue
            reason = (
                f"Vault note opted out in {rel_posix}"
                if sync_flag in _OPT_OUT_VALUES
                else f"Vault note marked {status} in {rel_posix}"
            )
            for row in existing_rows:
                if _retire_row(store, row, rel_posix, reason, source_bot, client_id, dry_run, errors):
                    retired += 1
            continue

        kind = meta.get("kind", "").strip().lower() or "note"
        if kind not in _ALLOWED_KINDS:
            errored_files.add(rel_posix)
            errors.append({"file": rel_posix, "reason": f"invalid_kind:{kind}"})
            continue

        event_date: str | None = None
        raw_date = (meta.get("event_date") or meta.get("date") or "").strip()
        if raw_date:
            try:
                event_date = dates.parse_iso_date(raw_date)
            except ValueError:
                errored_files.add(rel_posix)
                errors.append({"file": rel_posix, "reason": f"invalid_date:{raw_date}"})
                continue

        target_sensitivity: str | None = None
        raw_sens = meta.get("sensitivity", "").strip().lower()
        if raw_sens:
            if raw_sens not in _ALLOWED_SENSITIVITIES:
                errored_files.add(rel_posix)
                errors.append({"file": rel_posix, "reason": f"invalid_sensitivity:{raw_sens}"})
                continue
            target_sensitivity = raw_sens

        clean_body = _strip_obsidian_comments(body)
        entries = _build_entries(
            rel_posix,
            path.stem,
            meta,
            lists,
            clean_body,
            kind=kind,
            event_date=event_date,
            target_sensitivity=target_sensitivity,
            approve_owner=approve_owner,
        )

        file_emitted_refs: set[str] = set()
        file_secret_blocked = False
        for entry in entries:
            try:
                check_no_secrets(entry.source_ref, cards=False)
                check_no_secrets(entry.content, entry.subject, " ".join(entry.tags))
            except (SecretFound, ValueError):
                file_secret_blocked = True
                errored_files.add(rel_posix)
                secrets_blocked += 1
                errors.append({"file": rel_posix, "reason": "secret_blocked"})
                continue

            file_emitted_refs.add(entry.source_ref)
            all_emitted_refs.add(entry.source_ref)
            existing = _find_active_by_source_ref(store, entry.source_ref, write_scope)
            new_hash = content_hash(entry.content)

            if existing is not None:
                same_content = existing.get("content_hash") == new_hash
                existing_req_kind = str(existing.get("requested_kind") or "")
                if existing.get("note"):
                    existing_kind = (
                        existing_req_kind
                        if (entry.provenance == "imported" and existing_req_kind)
                        else "note"
                    )
                else:
                    existing_kind = str(existing.get("kind") or "")
                same_kind = existing_kind == entry.kind
                same_prov = existing.get("provenance") == entry.provenance
                existing_sens = str(existing.get("sensitivity") or "normal")
                needs_sens_raise = (
                    entry.target_sensitivity is not None
                    and sensitivity.rank(entry.target_sensitivity) > sensitivity.rank(existing_sens)
                )
                if same_content and same_kind and same_prov and not needs_sens_raise:
                    skipped += 1
                    continue
                if same_content and same_kind and same_prov and needs_sens_raise:
                    if not dry_run and entry.target_sensitivity is not None:
                        store.set_sensitivity(
                            existing["id"],
                            entry.target_sensitivity,
                            as_bot=_privileged_bot(source_bot),
                            reason=f"Vault frontmatter sensitivity in {rel_posix}",
                            client_id=client_id,
                        )
                    superseded += 1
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
                    if needs_sens_raise and entry.target_sensitivity is not None:
                        store.set_sensitivity(
                            out["id"],
                            entry.target_sensitivity,
                            as_bot=_privileged_bot(source_bot),
                            reason=f"Vault frontmatter sensitivity in {rel_posix}",
                            client_id=client_id,
                        )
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
                    event_date=entry.event_date,
                    sensitivity=entry.target_sensitivity,
                    write_scope=write_scope,
                    client_id=client_id,
                )
                if out.get("duplicate"):
                    skipped += 1
                    continue
            imported += 1

        if not file_secret_blocked:
            handled_files.add(rel_posix)
            for stale in _find_active_by_file_prefix(store, rel_posix, write_scope):
                if stale.get("source_ref") in file_emitted_refs:
                    continue
                if _retire_row(
                    store,
                    stale,
                    rel_posix,
                    f"Vault section removed or re-chunked in {rel_posix}",
                    source_bot,
                    client_id,
                    dry_run,
                    errors,
                ):
                    retired += 1

    if prune_deleted:
        for row in _find_all_active_vault_rows(store, write_scope):
            ref = str(row.get("source_ref") or "")
            if not ref.startswith("vault:"):
                continue
            if any(ref == f"vault:{ef}" or ref.startswith(f"vault:{ef}#") for ef in errored_files):
                continue
            rel_from_ref = _rel_from_vault_ref(ref)
            if not rel_from_ref or not _matches_filters(rel_from_ref, include, exclude):
                continue
            if rel_from_ref in errored_files or rel_from_ref in handled_files:
                continue
            if ref in all_emitted_refs:
                continue
            if _retire_row(
                store,
                row,
                rel_from_ref,
                f"Vault note deleted: {rel_from_ref}",
                source_bot,
                client_id,
                dry_run,
                errors,
            ):
                retired += 1

    return {
        "vault": str(root),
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
    }


def _vault_snapshot(
    root: Path,
    resolved_root: Path,
    *,
    include: Sequence[str],
    exclude: Sequence[str],
    max_files: int,
) -> tuple[tuple[str, int, int], ...]:
    files, _ = _discover_vault_files(
        root,
        resolved_root,
        include=include,
        exclude=exclude,
        max_files=max_files,
    )
    items: list[tuple[str, int, int]] = []
    for path in files:
        try:
            st = path.stat()
        except OSError:
            continue
        items.append((path.relative_to(root).as_posix(), st.st_mtime_ns, st.st_size))
    return tuple(items)


def watch_vault(
    store: Any,
    vault_path: str | Path,
    *,
    interval_s: float = 5.0,
    project: str | None = None,
    team: str | None = None,
    source_bot: str = "system",
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    approve_owner: bool = False,
    prune_deleted: bool = True,
    client_id: str = "fleet",
    max_files: int = MAX_VAULT_FILES,
    max_cycles: int | None = None,
    on_cycle: Callable[[dict[str, Any]], None] | None = None,
) -> int:
    """Poll a vault directory and run ``sync_vault`` whenever file metadata changes."""
    if isinstance(interval_s, bool) or not isinstance(interval_s, (int, float)):
        raise ValueError(f"interval_s must be a number >= 0.5, got {interval_s!r}")
    if not math.isfinite(interval_s) or interval_s < 0.5:
        raise ValueError(f"interval_s must be finite and >= 0.5, got {interval_s!r}")
    if max_cycles is not None and (
        isinstance(max_cycles, bool) or not isinstance(max_cycles, int) or max_cycles < 1
    ):
        raise ValueError(f"max_cycles must be a positive integer, got {max_cycles!r}")

    root = Path(vault_path)
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Vault path is not a directory: {vault_path}")
    resolved_root = root.resolve()

    cycles = 0
    sync_runs = 0
    last_snap: tuple[tuple[str, int, int], ...] | None = None
    try:
        while True:
            snap = _vault_snapshot(
                root,
                resolved_root,
                include=include,
                exclude=exclude,
                max_files=max_files,
            )
            if last_snap is None or snap != last_snap:
                res = sync_vault(
                    store,
                    root,
                    project=project,
                    team=team,
                    source_bot=source_bot,
                    include=include,
                    exclude=exclude,
                    approve_owner=approve_owner,
                    prune_deleted=prune_deleted,
                    dry_run=False,
                    client_id=client_id,
                    max_files=max_files,
                )
                last_snap = snap
                sync_runs += 1
                if on_cycle is not None:
                    on_cycle(res)
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                break
            time.sleep(interval_s)
    except KeyboardInterrupt:
        pass
    return sync_runs


def _safe_export_segment(value: str, *, fallback: str) -> str:
    cleaned = _slugify(value, fallback=fallback)
    cleaned = cleaned.replace(".", "-").strip("-_")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned[:64]


def _parse_stored_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    return []


def _optional_row_str(row: Mapping[str, Any], name: str) -> str | None:
    val = row.get(name) if name in row else getattr(row, name, None)
    if val is None:
        return None
    text = str(val).strip()
    return text or None


def _yaml_quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _format_export_markdown(row: Mapping[str, Any], *, eff_kind: str, entities: Sequence[str]) -> str:
    lines: list[str] = ["---"]
    lines.append(f"recallkeeper_id: {_yaml_quote(str(row.get('id') or ''))}")
    lines.append(f"kind: {_yaml_quote(eff_kind)}")
    prov = str(row.get("provenance") or "imported")
    lines.append(f"provenance: {_yaml_quote(prov)}")
    row_scope = str(row.get("scope") or "shared")
    lines.append(f"scope: {_yaml_quote(row_scope)}")
    scope_key = _optional_row_str(row, "scope_key")
    if row_scope == "project" and scope_key:
        lines.append(f"project: {_yaml_quote(scope_key)}")
    subject = _optional_row_str(row, "subject")
    if subject:
        lines.append(f"subject: {_yaml_quote(subject)}")
    tags = _parse_stored_list(row.get("tags"))
    if tags:
        lines.append("tags:")
        for tag in tags:
            lines.append(f"  - {_yaml_quote(tag)}")
    else:
        lines.append("tags: []")
    if entities:
        lines.append("entities:")
        for ent in entities:
            lines.append(f"  - {_yaml_quote(str(ent))}")
    else:
        lines.append("entities: []")
    created_at = _optional_row_str(row, "created_at")
    if created_at:
        lines.append(f"created_at: {_yaml_quote(created_at)}")
    for opt_key in ("event_date", "valid_from", "valid_until"):
        opt_val = _optional_row_str(row, opt_key)
        if opt_val:
            lines.append(f"{opt_key}: {_yaml_quote(opt_val)}")
    lines.append("---")
    lines.append("")
    body = str(row.get("content") or "").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    lines.append(body)
    return "\n".join(lines) + "\n"


def _check_export_path_safe(base: Path, target: Path) -> None:
    if base.is_symlink():
        raise VaultSyncError(f"Refusing symlinked vault directory: {base}")
    try:
        rel = target.relative_to(base)
    except ValueError as exc:
        raise VaultSyncError(f"Export path escapes vault directory: {target}") from exc
    cur = base
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise VaultSyncError(f"Refusing symlinked export path: {cur}")


def _read_bytes_nofollow(path: Path) -> bytes | None:
    if path.is_symlink():
        raise VaultSyncError(f"Refusing symlinked export file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise VaultSyncError(f"Refusing symlinked export file: {path}") from exc
        raise
    with os.fdopen(fd, "rb") as fh:
        return fh.read()


def _atomic_write_export(base: Path, target: Path, payload: bytes) -> None:
    _check_export_path_safe(base, target)
    cur = base
    if not cur.exists():
        cur.mkdir(parents=True, exist_ok=True)
    for part in target.parent.relative_to(base).parts:
        cur = cur / part
        if cur.is_symlink():
            raise VaultSyncError(f"Refusing symlinked export directory: {cur}")
        cur.mkdir(exist_ok=True)
    resolved_base = base.resolve()
    if not target.parent.resolve().is_relative_to(resolved_base):
        raise VaultSyncError(f"Export path escapes vault directory: {target}")
    if target.is_symlink():
        raise VaultSyncError(f"Refusing symlinked export file: {target}")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        _check_export_path_safe(base, target)
        os.replace(str(tmp_path), str(target))
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _load_active_memories_for_export(
    store: Any,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    mem_sql = (
        "SELECT * FROM memories "
        "WHERE forgotten_at IS NULL AND superseded_by IS NULL AND hidden_by IS NULL "
        "ORDER BY created_at, id"
    )
    ent_sql = "SELECT memory_id, entity_id FROM memory_entities ORDER BY memory_id, entity_id"
    entities_map: dict[str, list[str]] = {}
    if _is_pg_store(store):
        from recallkeeper_mcp.crypto_at_rest import decrypt_content, is_encrypted

        with _pg_read_ctx(store):
            rows = [dict(r) for r in store._fetchall(mem_sql)]
            for d in rows:
                if isinstance(d.get("content"), str) and is_encrypted(d["content"]):
                    d["content"] = decrypt_content(d["content"], memory_id=str(d["id"]))
            try:
                ent_rows = store._fetchall(ent_sql)
            except Exception:
                ent_rows = []
            for er in ent_rows:
                ed = dict(er)
                mid = str(ed.get("memory_id") or "")
                eid = str(ed.get("entity_id") or "")
                if mid and eid:
                    entities_map.setdefault(mid, []).append(eid)
        return rows, entities_map
    from recallkeeper_mcp.crypto_at_rest import decrypt_content, is_encrypted

    with store._read_scope():
        rows = [dict(r) for r in store._conn.execute(mem_sql).fetchall()]
        for d in rows:
            if isinstance(d.get("content"), str) and is_encrypted(d["content"]):
                d["content"] = decrypt_content(d["content"], memory_id=str(d["id"]))
        for er in store._conn.execute(ent_sql).fetchall():
            mid = str(er["memory_id"] or "")
            eid = str(er["entity_id"] or "")
            if mid and eid:
                entities_map.setdefault(mid, []).append(eid)
    return rows, entities_map


def export_vault(
    store: Any,
    vault_dir: str | Path,
    *,
    project: str | None = None,
    source_bot: str | None = None,
    client_id: str = "fleet",
    include_private: bool = False,
    include_sensitive: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export active visible memories as deterministic Markdown files with YAML frontmatter."""
    project_slug = parse_project(project) if project else None
    root = Path(vault_dir)
    if root.is_symlink():
        raise VaultSyncError(f"Refusing symlinked vault directory: {root}")
    if root.exists() and not root.is_dir():
        raise VaultSyncError(f"Vault path is not a directory: {root}")

    rows, entities_map = _load_active_memories_for_export(store)
    can_view = getattr(store, "_can_view", None)

    files_written = 0
    files_unchanged = 0
    memories_exported = 0
    skipped_sensitive = 0
    skipped_scope = 0

    for row in rows:
        if callable(can_view) and not can_view(row, source_bot, client_id):
            continue

        row_scope = str(row.get("scope") or "shared")
        row_scope_key = _optional_row_str(row, "scope_key")
        if project_slug is not None:
            if row_scope != "project" or row_scope_key != project_slug:
                skipped_scope += 1
                continue
        else:
            if row_scope in ("shared", "project"):
                pass
            elif row_scope == "private" and include_private:
                pass
            else:
                skipped_scope += 1
                continue

        sens = str(row.get("sensitivity") or "normal")
        if sens != "normal" and not include_sensitive:
            skipped_sensitive += 1
            continue

        eff_kind = "note" if row.get("note") else str(row.get("kind") or "fact")
        safe_kind = _safe_export_segment(eff_kind, fallback="fact")
        raw_id = str(row.get("id") or "")
        short_id = _safe_export_segment(raw_id, fallback="row")[:8]
        slug_basis = _optional_row_str(row, "subject") or str(row.get("content") or "")[:64]
        slug = _safe_export_segment(slug_basis, fallback="memory")
        filename = f"{slug}-{short_id}.md"

        if row_scope == "project" and row_scope_key:
            safe_proj = _safe_export_segment(row_scope_key, fallback="project")
            rel = Path("projects") / safe_proj / safe_kind / filename
        elif row_scope == "private":
            rel = Path("private") / safe_kind / filename
        else:
            rel = Path("shared") / safe_kind / filename

        target = root / rel
        _check_export_path_safe(root, target)
        if root.exists() and target.parent.exists():
            if not target.parent.resolve().is_relative_to(root.resolve()):
                raise VaultSyncError(f"Export path escapes vault directory: {target}")

        entities = entities_map.get(raw_id, [])
        md_text = _format_export_markdown(row, eff_kind=eff_kind, entities=entities)
        payload = md_text.encode("utf-8")
        new_digest = hashlib.sha256(payload).hexdigest()

        existing_bytes = _read_bytes_nofollow(target)
        memories_exported += 1
        if (
            existing_bytes is not None
            and hashlib.sha256(existing_bytes).hexdigest() == new_digest
        ):
            files_unchanged += 1
            continue
        if not dry_run:
            _atomic_write_export(root, target, payload)
        files_written += 1

    return {
        "files_written": files_written,
        "files_unchanged": files_unchanged,
        "memories_exported": memories_exported,
        "skipped_sensitive": skipped_sensitive,
        "skipped_scope": skipped_scope,
        "dry_run": dry_run,
    }
