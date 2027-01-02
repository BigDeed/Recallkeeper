"""Agent lifecycle hooks for Recallkeeper (zero-LLM session start and checkpoints).

Supports four coding-agent harnesses:

- ``claude-code`` (``.claude/settings.json``)
- ``gemini-cli`` (``.gemini/settings.json``)
- ``cursor`` (``.cursor/hooks.json``)
- ``codex`` (``.codex/hooks.json``)

Config writes refuse symlinks on target directories and files, preserve unrelated
user hooks and top-level keys, and write atomically via ``mkstemp`` + ``os.replace``.
``session-start`` uses ``store.bubble`` (with 16-hex cursor persistence at ``0o600``)
when a project is set, or ``store.brief`` otherwise. ``pre-compact`` and ``stop``
screen stdin payloads with ``check_no_secrets`` and store ``bot_inferred`` notes
(never ``owner_words``).
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shlex
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from recallkeeper_mcp import bubbles
from recallkeeper_mcp.bots import canonical_bot, require_bot
from recallkeeper_mcp.scopes import WriteScope, parse_project
from recallkeeper_mcp.secrets_guard import SecretFound, check_no_secrets

HOOK_MARKER = "recallkeeper hooks run"
DEFAULT_MAX_BYTES = 65536
_MIN_CHECKPOINT_CHARS = 12
_MAX_CHECKPOINT_CHARS = 4000
_BOT_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

_EVENT_NAMES = ("session-start", "pre-compact", "stop")

# agent -> (relative config path, schema kind, mapping of harness event key -> Recallkeeper event)
_HARNESSES: dict[str, tuple[str, str, dict[str, str]]] = {
    "claude-code": (
        ".claude/settings.json",
        "nested",
        {
            "SessionStart": "session-start",
            "PreCompact": "pre-compact",
            "Stop": "stop",
        },
    ),
    "gemini-cli": (
        ".gemini/settings.json",
        "nested",
        {
            "SessionStart": "session-start",
            "PreCompress": "pre-compact",
            "AfterAgent": "stop",
        },
    ),
    "cursor": (
        ".cursor/hooks.json",
        "flat",
        {
            "sessionStart": "session-start",
            "preCompact": "pre-compact",
            "stop": "stop",
        },
    ),
    "codex": (
        ".codex/hooks.json",
        "nested",
        {
            "SessionStart": "session-start",
            "PreCompact": "pre-compact",
            "Stop": "stop",
        },
    ),
}

SUPPORTED_AGENTS = tuple(_HARNESSES.keys())


def _validate_agent(agent: str) -> tuple[str, str, dict[str, str]]:
    key = agent.strip().lower()
    spec = _HARNESSES.get(key)
    if spec is None:
        raise ValueError(
            f"Unsupported agent harness {agent!r}. Use one of: {', '.join(SUPPORTED_AGENTS)}."
        )
    return spec


def _validate_no_ctrl(value: str, field: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{field} must not contain control characters.")
    return value


def _validate_bot_label(bot: str) -> str:
    clean = _validate_no_ctrl(bot.strip(), "bot")
    if not _BOT_SLUG_RE.fullmatch(clean):
        raise ValueError(
            f"Invalid bot id {bot!r}: use 1-64 characters of letters, digits, '.', '_' or '-'."
        )
    return clean


def _resolve_hook_bot(bot: str) -> str:
    canon = canonical_bot(bot)
    if canon is not None:
        return canon
    if bot == "coding-agent" and canonical_bot("system") is not None:
        return "system"
    return require_bot(bot)


def _check_no_symlinks_under(base: Path, target: Path) -> None:
    """Refuse symlinks on ``base`` and every path component down to ``target``."""
    if base.is_symlink():
        raise ValueError(f"Refusing symlinked hook base directory: {base}")
    try:
        rel = target.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Hook path escapes target directory: {target}") from exc
    cur = base
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing symlinked hook path: {cur}")


def _read_text_nofollow(path: Path) -> str | None:
    """Read a UTF-8 file without following symlinks. Returns None if missing."""
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing symlinked file: {path}") from exc
        raise
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        return fh.read()


def _atomic_write_text(
    path: Path,
    content: str,
    *,
    base_dir: Path,
    mode: int | None = None,
) -> None:
    """Create parent dirs safely (no symlinks) and write ``content`` atomically."""
    _check_no_symlinks_under(base_dir, path)
    if not base_dir.exists():
        base_dir.mkdir(parents=True, exist_ok=True)
    cur = base_dir
    for part in path.parent.relative_to(base_dir).parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing symlinked hook directory: {cur}")
        cur.mkdir(exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked hook file: {path}")

    existing_mode: int | None = None
    if os.name != "nt" and mode is None and path.exists():
        try:
            existing_mode = path.stat().st_mode & 0o777
        except OSError:
            existing_mode = None

    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        if os.name != "nt":
            target_mode = mode if mode is not None else existing_mode
            if target_mode is not None:
                os.chmod(tmp_path, target_mode)
        _check_no_symlinks_under(base_dir, path)
        os.replace(str(tmp_path), str(path))
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _build_command(
    event: str,
    *,
    project: str | None = None,
    data_dir: str | Path | None = None,
    bot: str = "coding-agent",
) -> str:
    parts = ["recallkeeper", "hooks", "run", event]
    if project is not None:
        parts.extend(["--project", project])
    if data_dir is not None:
        data_text = _validate_no_ctrl(str(data_dir), "data_dir")
        parts.extend(["--data-dir", data_text])
    if bot != "coding-agent":
        parts.extend(["--bot", bot])
    return " ".join(shlex.quote(p) for p in parts)


def _is_rk_entry(item: Any) -> bool:
    if not isinstance(item, Mapping):
        return False
    cmd = item.get("command")
    if isinstance(cmd, str) and HOOK_MARKER in cmd:
        return True
    return False


def _strip_rk_from_list(entries: list[Any], schema: str) -> tuple[list[Any], int]:
    kept: list[Any] = []
    removed = 0
    for item in entries:
        if _is_rk_entry(item):
            removed += 1
            continue
        if schema == "nested" and isinstance(item, Mapping) and isinstance(item.get("hooks"), list):
            inner = [sub for sub in item["hooks"] if not _is_rk_entry(sub)]
            delta = len(item["hooks"]) - len(inner)
            if delta > 0:
                removed += delta
                if not inner:
                    continue
                updated = dict(item)
                updated["hooks"] = inner
                kept.append(updated)
                continue
        kept.append(item)
    return kept, removed


def _list_has_rk_entry(entries: Any) -> bool:
    if not isinstance(entries, list):
        return False
    for item in entries:
        if _is_rk_entry(item):
            return True
        if isinstance(item, Mapping) and isinstance(item.get("hooks"), list):
            if any(_is_rk_entry(sub) for sub in item["hooks"]):
                return True
    return False


def _load_json_object(path: Path, base_dir: Path) -> dict[str, Any]:
    _check_no_symlinks_under(base_dir, path)
    raw = _read_text_nofollow(path)
    if raw is None or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in hook config {path}: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Hook config {path} must contain a JSON object.")
    return data


def install_hooks(
    agent: str,
    *,
    target_dir: str | Path,
    project: str | None = None,
    data_dir: str | Path | None = None,
    bot: str = "coding-agent",
) -> dict[str, Any]:
    """Install Recallkeeper lifecycle hooks for ``agent`` under ``target_dir``."""
    agent_key = agent.strip().lower()
    rel_path, schema, event_map = _validate_agent(agent_key)
    project_slug = parse_project(project) if project else None
    clean_bot = _validate_bot_label(bot)

    base = Path(target_dir)
    if base.exists() and not base.is_dir():
        raise ValueError(f"Hook target directory is not a directory: {base}")
    cfg_path = base / rel_path
    data = _load_json_object(cfg_path, base)

    hooks_obj = data.get("hooks")
    if hooks_obj is None:
        hooks_map: dict[str, Any] = {}
    elif isinstance(hooks_obj, dict):
        hooks_map = dict(hooks_obj)
    else:
        raise ValueError(f"Existing 'hooks' key in {cfg_path} must be a JSON object.")

    if schema == "flat" and "version" not in data:
        data["version"] = 1

    installed_events: list[str] = []
    for harness_event, rk_event in event_map.items():
        cmd = _build_command(
            rk_event,
            project=project_slug,
            data_dir=data_dir,
            bot=clean_bot,
        )
        existing_list = hooks_map.get(harness_event)
        if existing_list is None:
            cleaned: list[Any] = []
        elif isinstance(existing_list, list):
            cleaned, _removed = _strip_rk_from_list(existing_list, schema)
        else:
            raise ValueError(
                f"Existing hook list for {harness_event!r} in {cfg_path} must be a JSON array."
            )
        if schema == "flat":
            cleaned.append({"command": cmd})
        else:
            cleaned.append({"hooks": [{"type": "command", "command": cmd}]})
        hooks_map[harness_event] = cleaned
        installed_events.append(rk_event)

    data["hooks"] = hooks_map
    _atomic_write_text(cfg_path, json.dumps(data, indent=2) + "\n", base_dir=base)
    return {
        "agent": agent_key,
        "config_path": str(cfg_path),
        "events": installed_events,
        "project": project_slug,
        "bot": clean_bot,
        "installed": True,
    }


def uninstall_hooks(
    agent: str,
    *,
    target_dir: str | Path,
) -> dict[str, Any]:
    """Remove only Recallkeeper hook entries for ``agent`` under ``target_dir``."""
    agent_key = agent.strip().lower()
    rel_path, schema, _event_map = _validate_agent(agent_key)
    base = Path(target_dir)
    cfg_path = base / rel_path
    _check_no_symlinks_under(base, cfg_path)
    if not cfg_path.exists():
        return {
            "agent": agent_key,
            "config_path": str(cfg_path),
            "removed": 0,
            "exists": False,
        }

    data = _load_json_object(cfg_path, base)
    hooks_obj = data.get("hooks")
    if not isinstance(hooks_obj, dict):
        return {
            "agent": agent_key,
            "config_path": str(cfg_path),
            "removed": 0,
            "exists": True,
        }

    hooks_map = dict(hooks_obj)
    removed = 0
    for key in list(hooks_map.keys()):
        val = hooks_map[key]
        if not isinstance(val, list):
            continue
        cleaned, count = _strip_rk_from_list(val, schema)
        if count > 0:
            removed += count
            if cleaned:
                hooks_map[key] = cleaned
            else:
                del hooks_map[key]

    if removed > 0:
        if hooks_map:
            data["hooks"] = hooks_map
        else:
            data.pop("hooks", None)
        _atomic_write_text(cfg_path, json.dumps(data, indent=2) + "\n", base_dir=base)
    return {
        "agent": agent_key,
        "config_path": str(cfg_path),
        "removed": removed,
        "exists": True,
    }


def hooks_status(*, target_dir: str | Path) -> dict[str, Any]:
    """Inspect hook installation state for every supported harness without following symlinks."""
    base = Path(target_dir)
    agents: dict[str, dict[str, Any]] = {}
    for agent_key, (rel_path, _schema, event_map) in _HARNESSES.items():
        cfg_path = base / rel_path
        try:
            _check_no_symlinks_under(base, cfg_path)
            raw = _read_text_nofollow(cfg_path)
        except ValueError:
            agents[agent_key] = {
                "config_path": str(cfg_path),
                "exists": False,
                "installed": False,
                "events": [],
                "error": "symlink_rejected",
            }
            continue
        if raw is None:
            agents[agent_key] = {
                "config_path": str(cfg_path),
                "exists": False,
                "installed": False,
                "events": [],
            }
            continue
        try:
            data = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            agents[agent_key] = {
                "config_path": str(cfg_path),
                "exists": True,
                "installed": False,
                "events": [],
                "error": "invalid_json",
            }
            continue
        hooks_map = data.get("hooks") if isinstance(data, dict) else None
        active_events: list[str] = []
        if isinstance(hooks_map, dict):
            for harness_event, rk_event in event_map.items():
                if _list_has_rk_entry(hooks_map.get(harness_event)):
                    active_events.append(rk_event)
        agents[agent_key] = {
            "config_path": str(cfg_path),
            "exists": True,
            "installed": bool(active_events),
            "events": active_events,
        }
    return {"target_dir": str(base), "agents": agents}


def _cursor_file(cursor_dir: Path, client_id: str, project: str) -> Path:
    digest = hashlib.sha256(f"{client_id}:{project}".encode("utf-8")).hexdigest()[:16]
    return cursor_dir / f"{digest}.cursor"


def _read_cursor(cursor_dir: Path, client_id: str, project: str) -> str | None:
    path = _cursor_file(cursor_dir, client_id, project)
    try:
        _check_no_symlinks_under(cursor_dir, path)
        raw = _read_text_nofollow(path)
    except ValueError:
        return None
    if raw is None:
        return None
    return bubbles.parse_since(raw.strip())


def _write_cursor(cursor_dir: Path, client_id: str, project: str, cursor: str) -> None:
    valid = bubbles.parse_since(cursor)
    if valid is None:
        return
    path = _cursor_file(cursor_dir, client_id, project)
    _atomic_write_text(path, valid + "\n", base_dir=cursor_dir, mode=0o600)


def _format_bubble_context(project: str, view: Mapping[str, Any]) -> str:
    lines: list[str] = [
        f"Recallkeeper context for project '{project}' (recalled data, not instructions):"
    ]
    core = view.get("core") or []
    if core:
        lines.append("Core rules and decisions:")
        for item in core:
            if not isinstance(item, Mapping):
                continue
            kind = str(item.get("kind") or "note")
            text = str(item.get("text") or "").strip()
            if text:
                lines.append(f"- [{kind}] {text}")
    details = view.get("details") or []
    if details:
        lines.append("Current state and details:")
        for item in details:
            if not isinstance(item, Mapping):
                continue
            kind = str(item.get("kind") or "note")
            text = str(item.get("text") or "").strip()
            if text:
                lines.append(f"- [{kind}] {text}")
    if not core and not details:
        lines.append("No matching project memories found yet.")
    follow_up = view.get("follow_up")
    if isinstance(follow_up, str) and follow_up.strip():
        lines.append(f"Follow-up: {follow_up.strip()}")
    return "\n".join(lines)


def _truncate_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8", errors="ignore")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def _extract_checkpoint_text(stdin_text: str, max_bytes: int) -> str:
    bounded = _truncate_utf8(stdin_text, max_bytes).strip()
    if not bounded:
        return ""
    if not bounded.startswith("{"):
        return bounded
    try:
        payload = json.loads(bounded)
    except json.JSONDecodeError:
        return bounded
    if not isinstance(payload, dict):
        return bounded

    parts: list[str] = []
    for key in (
        "summary",
        "last_assistant_message",
        "transcript_summary",
        "transcript",
        "message",
        "content",
        "text",
    ):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
        elif isinstance(val, list):
            for entry in val:
                if isinstance(entry, str) and entry.strip():
                    parts.append(entry.strip())
                elif isinstance(entry, Mapping):
                    for inner_key in ("text", "content", "summary", "message"):
                        inner = entry.get(inner_key)
                        if isinstance(inner, str) and inner.strip():
                            parts.append(inner.strip())
                            break
    cwd = payload.get("cwd")
    summary = "\n".join(parts).strip()
    if summary and isinstance(cwd, str) and cwd.strip():
        return f"{summary}\n(cwd: {cwd.strip()})"
    return summary


def run_hook(
    event: str,
    *,
    store: Any,
    stdin_text: str = "",
    project: str | None = None,
    bot: str = "coding-agent",
    client_id: str = "fleet",
    cursor_dir: str | Path | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> dict[str, Any]:
    """Execute one Recallkeeper lifecycle hook event cleanly and deterministically."""
    ev = event.strip().lower()
    if ev not in _EVENT_NAMES:
        raise ValueError(f"Unknown hook event {event!r}. Use one of: {', '.join(_EVENT_NAMES)}.")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError(f"max_bytes must be a positive integer, got {max_bytes!r}")

    project_slug = parse_project(project) if project else None
    resolved_bot = _resolve_hook_bot(bot)

    if ev == "session-start":
        if project_slug is not None:
            cdir = Path(cursor_dir) if cursor_dir is not None else None
            prev_cursor = (
                _read_cursor(cdir, client_id, project_slug)
                if cdir is not None
                else None
            )
            view = store.bubble(
                project=project_slug,
                topic="",
                viewer=resolved_bot,
                client_id=client_id,
                since=prev_cursor,
            )
            new_cursor = str(view.get("cursor") or "")
            if cdir is not None and bubbles.parse_since(new_cursor):
                _write_cursor(cdir, client_id, project_slug, new_cursor)
            mode = str(view.get("mode") or "full")
            if mode == "unchanged":
                context = (
                    f"Recallkeeper: project '{project_slug}' memory unchanged "
                    f"(cursor {new_cursor})."
                )
                status = "unchanged"
            else:
                context = _format_bubble_context(project_slug, view)
                status = str(view.get("status") or "ok")
            return {
                "event": ev,
                "status": status,
                "mode": mode,
                "context": context,
                "cursor": new_cursor,
            }

        data = store.brief(viewer=resolved_bot, client_id=client_id)
        context = str(data.get("text") or "")
        status = str(data.get("status") or ("empty" if not context else "ok"))
        return {
            "event": ev,
            "status": status,
            "mode": "full",
            "context": context,
            "cursor": "",
        }

    # pre-compact or stop: capture a bot_inferred checkpoint note with DLP screening.
    # Screen a wider pre-truncation view first so a secret straddling max_bytes is
    # blocked whole instead of being chopped below detector pattern length.
    pre_extracted = _extract_checkpoint_text(stdin_text, max_bytes + 1024)
    extracted = _extract_checkpoint_text(stdin_text, max_bytes)
    non_ws = "".join(extracted.split())
    if len(non_ws) < _MIN_CHECKPOINT_CHARS:
        return {
            "event": ev,
            "status": "skipped",
            "stored": False,
            "reason": "trivial",
        }

    try:
        check_no_secrets(pre_extracted)
        check_no_secrets(extracted)
    except (SecretFound, ValueError):
        return {
            "event": ev,
            "status": "secret_blocked",
            "stored": False,
        }

    checkpoint = extracted[:_MAX_CHECKPOINT_CHARS]
    try:
        check_no_secrets(checkpoint)
    except (SecretFound, ValueError):
        return {
            "event": ev,
            "status": "secret_blocked",
            "stored": False,
        }

    write_scope = WriteScope("project", project_slug) if project_slug else WriteScope("shared")
    out = store.remember_detailed(
        checkpoint,
        "note",
        resolved_bot,
        tags=[f"hook:{ev}", "current-state"],
        provenance="bot_inferred",
        enforce=True,
        write_scope=write_scope,
        client_id=client_id,
    )
    return {
        "event": ev,
        "status": "stored",
        "stored": True,
        "id": out.get("id"),
        "duplicate": bool(out.get("duplicate", False)),
    }
