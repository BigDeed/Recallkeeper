"""Nightly pickup: import new items that bots wrote down elsewhere.

The bots' own memory notes and journals may live on another machine, which this server
cannot see. So items arrive in one of two ways, and both end up in `ingest_items`:

  * the `ingest` MCP tool (a routine on the bot's side posts a batch), or
  * files dropped into <data dir>/inbox/ (JSONL items or Markdown bullets), picked up by
    the nightly job `recallkeeper ingest-inbox`.

Rules
  * Every item needs a source_ref (file path, journal line, chat id). The hash of
    (source_ref, content) is stored in `ingest_log`, so re-sending the same item is a no-op.
    When the caller may not see the memory that earlier ingest produced, the item is handled
    as new instead (otherwise already_ingested would confirm a guessed hidden memory).
  * Bot inferences come in as notes with provenance bot_inferred. Only an item that says
    provenance=owner_words AND carries a source_ref keeps its kind (decision, rule, ...).
  * Duplicates are skipped: exact matches through the store's hash check, near matches
    through embedding similarity (NEAR_DUPLICATE_COSINE). Only rows the item's bot may see
    under the calling client's policy count, so a result never names a hidden memory.
  * A near match is not a duplicate when `value_change` finds a changed number, time, email,
    negation or opposite word (150 -> 175, wants -> does not want). That item is imported and
    its result lists the reasons.
  * Items with provenance owner_words are never skipped as near duplicates. An exact match that
    has less authority (a bot note) is upgraded by the store: the item becomes a new row that
    supersedes the note.
  * Content that an earlier memory already carried and that was since superseded or forgotten
    is not brought back (outcome previously_retired), even when its source_ref changed.
  * source_ref is checked for secrets (without the card check, since chat ids are long
    digit runs) before anything is written, dry run included.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recallkeeper_mcp.audit import typed_tokens
from recallkeeper_mcp.scopes import shared_only_sql
from recallkeeper_mcp.bots import canonical_bot, require_bot
from recallkeeper_mcp.client_policy import owner_level
from recallkeeper_mcp.dates import normalize_created_at, parse_iso_date
from recallkeeper_mcp.entities import require_entities
from recallkeeper_mcp.kinds import parse_kind
from recallkeeper_mcp.provenance import decide_kind, normalize_provenance
from recallkeeper_mcp.rejections import RejectedValueError
from recallkeeper_mcp.secrets_guard import SecretFound, check_no_secrets

if TYPE_CHECKING:
    from recallkeeper_mcp.store import MemoryStore

MAX_BATCH = 200
NEAR_DUPLICATE_COSINE = 0.93
DECISION_CUES = re.compile(
    r"\b(decided|decision|rule|always|never|prefers?|preferred|chose|chosen|approved|agreed|"
    r"policy|going forward|from now on|must|do not|don't)\b",
    re.IGNORECASE,
)

_NUMBER = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?::\d{2})?(?:\.\d+)?)(?:st|nd|rd|th)?"
    r"(?:\s?(a\.?m\.?|p\.?m\.?)(?![a-z]))?",
    re.IGNORECASE,
)
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
_NEGATORS = {
    "not", "no", "never", "without", "cannot", "none", "neither", "nor", "nothing", "nobody",
}
# Each group is one polarity word in all its forms; a text that swaps one for another changed
# its meaning even when the rest of the sentence is the same.
_POLARITY_GROUPS = {
    "avoid": ("avoid", "avoids", "avoided", "avoiding"),
    "include": ("include", "includes", "included", "including"),
    "enable": ("enable", "enables", "enabled", "enabling"),
    "disable": ("disable", "disables", "disabled", "disabling"),
    "allow": ("allow", "allows", "allowed", "allowing"),
    "deny": ("deny", "denies", "denied", "denying"),
    "approve": ("approve", "approves", "approved", "approving"),
    "reject": ("reject", "rejects", "rejected", "rejecting"),
    "revoke": ("revoke", "revokes", "revoked", "revoking"),
    "always": ("always",),
    "start": ("start", "starts", "started", "starting"),
    "stop": ("stop", "stops", "stopped", "stopping"),
}
_POLARITY = {form: key for key, forms in _POLARITY_GROUPS.items() for form in forms}


def _number_tokens(text: str) -> list[str]:
    """Numbers, times and number words as comparable strings (twenty five and 25 both give 25)."""
    out: list[str] = []
    for m in _NUMBER.finditer(text):
        value = m.group(1).replace(",", "")
        suffix = (m.group(2) or "").lower().replace(".", "")
        out.append(value + suffix)
    total = current = 0
    in_run = False

    def flush() -> None:
        nonlocal total, current, in_run
        if in_run:
            out.append(str(total + current))
        total = current = 0
        in_run = False

    for word in _WORD.findall(text.lower().replace("\u2019", "'")):
        if word in _UNITS:
            current += _UNITS[word]
        elif word in _TENS:
            current += _TENS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word == "thousand":
            total += max(current, 1) * 1000
            current = 0
        else:
            flush()
            continue
        in_run = True
    flush()
    return out


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("\u2019", "'"))


def _is_negator(word: str) -> bool:
    return word in _NEGATORS or word.endswith("n't")


def value_change(a: str, b: str) -> list[str]:
    """Reasons why two similar texts state a different value (empty when they do not).

    Compared: numbers, times and number words (as a multiset), email addresses, how many
    negators each text has, and a small lexicon of opposite words. A near match with reasons
    is a real change and must not be dropped as a duplicate.
    """
    reasons: list[str] = []
    na, nb = Counter(_number_tokens(a)), Counter(_number_tokens(b))
    if na != nb:
        gone = sorted((na - nb).elements())
        new = sorted((nb - na).elements())
        reasons.append(f"number changed: {', '.join(gone) or 'none'} -> {', '.join(new) or 'none'}")
    ea, eb = typed_tokens(a).get("email", set()), typed_tokens(b).get("email", set())
    if ea != eb:
        reasons.append(
            f"email changed: {', '.join(sorted(ea)) or 'none'} -> {', '.join(sorted(eb)) or 'none'}"
        )
    wa, wb = _words(a), _words(b)
    if sum(map(_is_negator, wa)) != sum(map(_is_negator, wb)):
        reasons.append("negation changed")
    pa = Counter(_POLARITY[w] for w in wa if w in _POLARITY)
    pb = Counter(_POLARITY[w] for w in wb if w in _POLARITY)
    if pa != pb:
        gone = sorted((pa - pb).elements())
        new = sorted((pb - pa).elements())
        reasons.append(f"opposite wording: {', '.join(gone) or 'none'} -> {', '.join(new) or 'none'}")
    return reasons


def _utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ref_hash(source_ref: str, content: str) -> str:
    from recallkeeper_mcp.store import content_hash

    raw = f"{source_ref.strip()}\x00{content_hash(content)}"
    return hashlib.sha256(raw.encode()).hexdigest()


def find_near_duplicate(
    store: MemoryStore,
    content: str,
    viewer: str | None,
    client_id: str,
    *,
    qvec: Any = None,
) -> tuple[str, float] | None:
    """Closest active memory the viewer may see, by embedding cosine, if it clears the
    near-duplicate bar. Rows the viewer may not see are never reported.

    `qvec` is a precomputed embedding of `content`. When it is omitted and embeddings
    are on, the text is embedded once here.
    """
    if qvec is None:
        if not store.embeddings.enabled:
            return None
        qvec = store.embeddings.embed_one(content)
    if qvec is None:
        return None
    # The store applies the active-row filter and the viewer's visibility itself.
    hits = store.vector_neighbors(qvec, k=1, viewer=viewer, client_id=client_id)
    if hits and hits[0][1] >= NEAR_DUPLICATE_COSINE:
        return hits[0]
    return None


def _log(
    store: MemoryStore, rh: str, source_ref: str, bot: str, memory_id: str | None, outcome: str,
    detail: str = "",
) -> None:
    """Record an ingest outcome. Must run inside the caller's `_write_transaction`."""
    store._conn.execute(
        "INSERT OR REPLACE INTO ingest_log (ref_hash, source_ref, source_bot, memory_id, outcome, "
        "detail, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (rh, source_ref, bot, memory_id, outcome, detail, _utc()),
    )
    # No commit here: the caller wraps this write (and the memory write it belongs to) in one
    # store._write_transaction(), so a memory row never exists without its log row.


def _prior_is_visible(store: MemoryStore, memory_id: str | None, viewer: str, client_id: str) -> bool:
    """Whether an earlier ingest of the same item may be reported as already_ingested.

    When the earlier memory is one the viewer may not see, the item is treated as new and goes
    through the visibility-scoped duplicate checks, so its outcome is the same as for content
    that matches nothing and reveals nothing. A memory that no longer exists only counts for
    the fleet client.
    """
    if memory_id is None:
        return True
    row = store._conn.execute(
        "SELECT id, sensitivity, source_bot FROM memories WHERE id = ?", (memory_id,)
    ).fetchone()
    if row is None:
        return client_id == "fleet"
    return store._can_view(row, viewer, client_id)


_STR_FIELDS = (
    "content", "source_ref", "source_bot", "kind", "subject", "provenance", "created_at", "event_date",
)


def _validate_item(item: Any) -> None:
    """Reject a malformed item with a clear ValueError before anything is read or written."""
    if not isinstance(item, dict):
        raise ValueError(f"item must be an object, got {type(item).__name__}")
    for field in _STR_FIELDS:
        value = item.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{field} must be a string, got {type(value).__name__}")
    for field in ("tags", "entities"):
        value = item.get(field)
        if value is None:
            continue
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{field} must be a list of strings")
    created = item.get("created_at")
    if created:
        try:
            datetime.fromisoformat(created)
        except ValueError:
            raise ValueError(f"created_at is not an ISO date or time: {created!r}") from None
        normalize_created_at(created)  # same rule the store applies on write (dry runs too)
    event_date = item.get("event_date")
    if event_date:
        parse_iso_date(event_date)


def _effective_policy(client_id: str) -> Any:
    from recallkeeper_mcp.client_policy import FLEET_CLIENT_ID, FLEET_DEFAULT, get_policy

    try:
        return get_policy(client_id)
    except RuntimeError:
        if client_id == FLEET_CLIENT_ID:
            return FLEET_DEFAULT
        return None


def ingest_items(
    store: MemoryStore,
    items: list[dict[str, Any]],
    default_bot: str | None = None,
    dry_run: bool = False,
    client_id: str = "fleet",
) -> dict[str, Any]:
    """Ingest a batch. Duplicate checks only match rows the item's bot may see under the
    calling client's policy, so a result never names a hidden memory."""
    if getattr(store, "db_path", None) is None:
        backend: Any = store
        return dict(
            backend.ingest(
                items,
                default_bot=default_bot,
                dry_run=dry_run,
                client_id=client_id,
            )
        )
    if len(items) > MAX_BATCH:
        raise ValueError(f"Batch too large: {len(items)} items (max {MAX_BATCH})")
    from recallkeeper_mcp.policy_enforcement import strip_owner_words_if_needed

    caller_policy = _effective_policy(client_id)
    counts = {
        "imported": 0, "duplicate": 0, "near_duplicate": 0, "already_ingested": 0, "error": 0,
        # R3-b: items that repeat a value the owner said is wrong are skipped and counted.
        "rejected": 0,
    }
    results: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        ref = str(item.get("source_ref") or "").strip() if isinstance(item, dict) else ""
        if not isinstance(ref, str):
            ref = ""
        res: dict[str, Any] = {"index": index, "source_ref": ref}
        try:
            _validate_item(item)
            content = str(item.get("content") or "").strip()
            if not content:
                raise ValueError("content must not be empty")
            if not ref:
                raise ValueError("source_ref is required (file path, journal line, chat id)")
            # Checked before anything is written (ingest_log keeps source_ref), and in dry runs.
            # No card check: chat ids are long digit runs that often pass Luhn.
            try:
                check_no_secrets(ref, cards=False)
            except SecretFound:
                res["source_ref"] = "<redacted>"
                raise
            bot = require_bot(item.get("source_bot") or default_bot)
            rh = ref_hash(ref, content)
            raw_prov = item.get("provenance")
            if caller_policy is not None:
                eff_prov = strip_owner_words_if_needed(caller_policy, raw_prov, bot, ref)
            elif normalize_provenance(raw_prov) == "owner_words":
                eff_prov = "bot_inferred"
            else:
                eff_prov = raw_prov
            owner_words = normalize_provenance(eff_prov) == "owner_words"
            prior = store._conn.execute(
                "SELECT outcome, memory_id FROM ingest_log WHERE ref_hash = ?", (rh,)
            ).fetchone()
            # Only a final outcome stops the item. An earlier near_duplicate is checked again (the
            # value_change rule may now import it). A owner_words item is only final once imported,
            # because a duplicate of a bot note is upgraded instead.
            final = ("imported",) if owner_words else ("imported", "duplicate", "previously_retired")
            if (
                prior is not None
                and prior["outcome"] in final
                and _prior_is_visible(store, prior["memory_id"], bot, client_id)
            ):
                res.update(outcome="already_ingested", id=prior["memory_id"], previous=prior["outcome"])
            else:
                from recallkeeper_mcp.store import _AUTHORITY_SQL, _authority, content_hash

                ch = content_hash(content)
                visible_sql, visible_params = store._visible_clause(bot, client_id)
                # Same pick as the store's duplicate branch: the strongest live row, oldest first.
                # ingest writes shared rows, so only a shared row is a duplicate of one.
                visible_sql += shared_only_sql("m")
                exact = store._conn.execute(
                    "SELECT m.id, m.provenance, m.note, m.kind FROM memories m WHERE m.content_hash = ? "
                    "AND m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NULL"
                    + visible_sql
                    + f" ORDER BY {_AUTHORITY_SQL} DESC, m.created_at, m.id LIMIT 1",
                    (ch, *visible_params),
                ).fetchone()
                kind = str(item.get("kind") or "note") if owner_words else "note"
                upgrade = False
                if exact and owner_words:
                    if kind != "note":
                        parse_kind(kind)
                    decision = decide_kind(kind, "owner_words", ref, bot, owner_words)
                    upgrade = _authority(
                        decision.provenance, decision.note, decision.stored_kind
                    ) > _authority(exact["provenance"], exact["note"], exact["kind"])
                folded = None
                if not exact and not owner_words:
                    # A folded active memory stays live under its summary; do not duplicate it.
                    folded = store._conn.execute(
                        "SELECT m.id FROM memories m WHERE m.content_hash = ? "
                        "AND m.forgotten_at IS NULL AND m.superseded_by IS NULL AND m.hidden_by IS NOT NULL"
                        + visible_sql
                        + f" ORDER BY {_AUTHORITY_SQL} DESC, m.created_at, m.id LIMIT 1",
                        (ch, *visible_params),
                    ).fetchone()
                retired = None
                if not exact and not folded and not owner_words:
                    # Superseded or forgotten rows the caller may see. A hidden one is not a match.
                    retired = store._conn.execute(
                        "SELECT m.id FROM memories m WHERE m.content_hash = ? AND "
                        "(m.forgotten_at IS NOT NULL OR m.superseded_by IS NOT NULL)"
                        + visible_sql + " LIMIT 1",
                        (ch, *visible_params),
                    ).fetchone()
                near = None
                changes: list[str] = []
                qvec = None
                checks_near = not exact and not folded and not retired and not owner_words
                may_store = not dry_run and not (exact and not upgrade) and not folded and not retired
                if store.embeddings.enabled and (checks_near or may_store):
                    qvec = store.embeddings.embed_one(content)
                if checks_near:
                    near = find_near_duplicate(store, content, bot, client_id, qvec=qvec)
                    if near:
                        near_row = store._conn.execute(
                            "SELECT content FROM memories WHERE id = ?", (near[0],)
                        ).fetchone()
                        changes = value_change(near_row["content"], content) if near_row else []
                        if changes:
                            near = None
                if exact and not upgrade:
                    res.update(outcome="duplicate", id=exact["id"])
                    if not dry_run:
                        with store._write_transaction():
                            _log(store, rh, ref, bot, exact["id"], "duplicate")
                elif folded:
                    res.update(outcome="duplicate", id=folded["id"])
                    if not dry_run:
                        with store._write_transaction():
                            _log(store, rh, ref, bot, folded["id"], "duplicate")
                elif retired:
                    res.update(outcome="previously_retired", id=retired["id"])
                    if not dry_run:
                        with store._write_transaction():
                            _log(store, rh, ref, bot, retired["id"], "previously_retired")
                elif near:
                    res.update(outcome="near_duplicate", id=near[0], similarity=round(near[1], 3))
                    if not dry_run:
                        with store._write_transaction():
                            _log(store, rh, ref, bot, near[0], "near_duplicate", f"cosine {near[1]:.3f}")
                else:
                    tags = list(item.get("tags") or [])
                    if "ingested" not in tags:
                        tags.append("ingested")
                    if dry_run:
                        from recallkeeper_mcp.store_locks import parse_tags

                        if owner_words and kind != "note":
                            parse_kind(kind)
                        parsed_tags = parse_tags(tags)
                        if item.get("entities"):
                            require_entities(store._conn, item["entities"])
                        check_no_secrets(content, item.get("subject"), " ".join(parsed_tags))
                        store._refuse_rejected(
                            content, ch, item.get("subject"), owner_words and owner_level(client_id),
                            bot=bot, client_id=client_id, entities=item.get("entities"), tags=parsed_tags,
                        )
                        res.update(outcome="would_import", kind=kind)
                        if upgrade:
                            res["supersedes"] = exact["id"]
                    else:
                        # Memory row and log row commit together or not at all.
                        with store._write_transaction():
                            out = store._remember_detailed_in_tx(
                                content, kind, bot,
                                tags=tags,
                                subject=item.get("subject"),
                                created_at=item.get("created_at"),
                                event_date=item.get("event_date"),
                                entities=item.get("entities"),
                                provenance="owner_words" if owner_words else "bot_inferred",
                                source_ref=ref,
                                client_id=client_id,
                                vector=qvec,
                            )
                            if out.get("duplicate"):
                                # Another writer stored the same content after the check above.
                                _log(store, rh, ref, bot, out["id"], "duplicate")
                            else:
                                _log(store, rh, ref, bot, out["id"], "imported")
                        if out.get("duplicate"):
                            res.update(outcome="duplicate", id=out["id"])
                        else:
                            res.update(outcome="imported", id=out["id"], kind=out["kind"])
                            if upgrade:
                                res["supersedes"] = exact["id"]
                    if changes:
                        res["value_change"] = changes
        except RejectedValueError as exc:
            res.update(outcome="rejected", reason=str(exc))
        except ValueError as exc:
            res.update(outcome="error", error=str(exc))
        except sqlite3.OperationalError as exc:
            # Locked or busy database: nothing from this item was committed. Safe to retry.
            res.update(outcome="error", error=f"OperationalError: {exc}", retryable=True)
        except Exception as exc:  # noqa: BLE001 - one bad item must not stop the batch
            # Only ValueError is a permanent verdict on the item. Anything else (MemoryError from
            # the embedding model, an OS error) may pass, so the item is marked retryable.
            res.update(outcome="error", error=f"{type(exc).__name__}: {exc}", retryable=True)
        # previously_retired is counted with duplicate: the top-level counts keep their shape.
        key = (
            "duplicate" if res["outcome"] == "previously_retired"
            else res["outcome"] if res["outcome"] in counts
            else "imported" if res["outcome"] == "would_import" else "error"
        )
        counts[key] += 1
        results.append(res)
    return {**counts, "dry_run": dry_run, "results": results}


def parse_markdown(text: str, ref_prefix: str, only_decisions: bool = True) -> list[dict[str, Any]]:
    """Bullet lines become items. By default only bullets that read like decisions or preferences."""
    items = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped.startswith(("- ", "* ")):
            continue
        content = stripped[2:].strip()
        if not content or (only_decisions and not DECISION_CUES.search(content)):
            continue
        items.append({"content": content, "source_ref": f"{ref_prefix}#L{number}"})
    return items


def _split_jsonl_lines(text: str) -> list[str]:
    """Split JSONL strictly on LF (stripping optional trailing CR) so U+2028/U+2029 stay intact."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line.removesuffix("\r") for line in lines]


def parse_jsonl(text: str) -> list[dict[str, Any]]:
    items = []
    for number, line in enumerate(_split_jsonl_lines(text), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {number}: not valid JSON ({exc.msg})") from None
        if not isinstance(obj, dict):
            raise ValueError(f"line {number}: expected a JSON object, got {type(obj).__name__}")
        items.append(obj)
    return items


def bot_from_filename(path: Path) -> str | None:
    """`juno__notes.md` or `juno.md` -> juno."""
    stem = path.name.split(".")[0]
    return canonical_bot(stem.split("__")[0])


def _read_text_nofollow(path: Path) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        return fh.read()


def _load_file_items(
    path: Path, default_bot: str | None, only_decisions: bool, *, nofollow: bool = False
) -> tuple[list[dict[str, Any]], str | None]:
    text = _read_text_nofollow(path) if nofollow else path.read_text(encoding="utf-8")
    bot = default_bot or bot_from_filename(path)
    if path.suffix.lower() == ".jsonl":
        return parse_jsonl(text), bot
    if path.suffix.lower() in (".md", ".markdown", ".txt"):
        if bot is None:
            raise ValueError(
                f"Cannot tell which bot wrote {path.name}. Name it <bot-id>__anything.md or pass a bot."
            )
        return parse_markdown(text, f"file:{path.name}", only_decisions), bot
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _ingest_chunked(
    store: MemoryStore, items: list[dict[str, Any]], bot: str | None, dry_run: bool
) -> dict[str, Any]:
    """Run a file's items through ingest_items in chunks of MAX_BATCH (the per-call limit)."""
    total: dict[str, Any] = {
        "imported": 0, "duplicate": 0, "near_duplicate": 0, "already_ingested": 0,
        "rejected": 0, "error": 0, "dry_run": dry_run, "results": [],
    }
    for start in range(0, max(len(items), 1), MAX_BATCH):
        part = ingest_items(store, items[start:start + MAX_BATCH], default_bot=bot, dry_run=dry_run)
        for key in ("imported", "duplicate", "near_duplicate", "already_ingested", "rejected", "error"):
            total[key] += part[key]
        for r in part["results"]:
            total["results"].append({**r, "index": r["index"] + start})
    return total


def ingest_file(
    store: MemoryStore, path: Path, default_bot: str | None = None, dry_run: bool = False,
    only_decisions: bool = True,
) -> dict[str, Any]:
    items, bot = _load_file_items(path, default_bot, only_decisions)
    return _ingest_chunked(store, items, bot, dry_run)


def _write_text_nofollow(path: Path, text: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o600)
    try:
        if os.name != "nt" and hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            fh.write(text)
    finally:
        if fd >= 0:
            os.close(fd)


def _safe_subdir(inbox: Path, inbox_resolved: Path, name: str) -> Path:
    dest = inbox / name
    if dest.is_symlink():
        raise ValueError(f"refused symlink directory in inbox: {name}")
    dest.mkdir(exist_ok=True)
    if dest.is_symlink() or not dest.resolve().is_relative_to(inbox_resolved):
        raise ValueError(f"refused directory outside inbox: {name}")
    return dest


def _safe_dest_file(dest_dir: Path, inbox_resolved: Path, filename: str) -> Path:
    target = dest_dir / filename
    if target.is_symlink():
        raise ValueError(f"refused symlink destination: {filename}")
    if not target.resolve().is_relative_to(inbox_resolved):
        raise ValueError(f"refused destination outside inbox: {filename}")
    return target


def _reject(inbox: Path, path: Path, stamp: str, message: str) -> str | None:
    """Move a file to rejected/ with an .err file beside it. Returns a problem text on failure."""
    try:
        inbox_resolved = inbox.resolve()
        dest = _safe_subdir(inbox, inbox_resolved, "rejected")
        moved = _safe_dest_file(dest, inbox_resolved, f"{path.name}.{stamp}")
        err_path = _safe_dest_file(dest, inbox_resolved, f"{path.name}.{stamp}.err")
        shutil.move(str(path), moved)
        _write_text_nofollow(err_path, message + "\n")
    except Exception as exc:  # noqa: BLE001 - a failed move must not abort the run
        return f"could not move to rejected/: {type(exc).__name__}: {exc}"
    return None


def _write_item_errors(
    inbox: Path, path: Path, stamp: str, items: list[dict[str, Any]], permanent: list[dict[str, Any]]
) -> str | None:
    """Keep the items that failed for good, with reasons, in rejected/ beside an .err summary."""
    try:
        inbox_resolved = inbox.resolve()
        dest = _safe_subdir(inbox, inbox_resolved, "rejected")
        base_name = f"{path.name}.{stamp}"
        items_path = _safe_dest_file(dest, inbox_resolved, f"{base_name}.items.jsonl")
        err_path = _safe_dest_file(dest, inbox_resolved, f"{base_name}.err")
        lines = [
            json.dumps(
                {
                    "index": r["index"],
                    "error": r["error"],
                    "item": (
                        {"redacted": True}
                        if str(r.get("error") or "").startswith(
                            "Rejected: the text looks like it contains a secret"
                        )
                        else items[r["index"]]
                    ),
                },
                default=str,
            )
            for r in permanent
        ]
        _write_text_nofollow(items_path, "\n".join(lines) + "\n")
        summary_text = f"{len(permanent)} of {len(items)} items failed validation; see {base_name}.items.jsonl\n"
        if not err_path.exists():
            _write_text_nofollow(err_path, summary_text)
    except Exception as exc:  # noqa: BLE001
        return f"could not write item errors: {type(exc).__name__}: {exc}"
    return None


def ingest_inbox(store: MemoryStore, inbox: Path, dry_run: bool = False) -> dict[str, Any]:
    """Process every file in the inbox, then move it to processed/ (or rejected/).

    One bad file never stops the run. A file that hit a locked database, or has any retryable
    item, stays in the inbox for the next run (already imported items are skipped then).
    """
    if inbox.is_symlink():
        raise ValueError("refused symlink inbox directory")
    inbox.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "files": 0, "imported": 0, "skipped": 0, "errors": 0, "item_errors": [], "details": [],
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    inbox_resolved = inbox.resolve()
    for sub in ("rejected", "processed"):
        sub_path = inbox / sub
        if sub_path.is_symlink():
            raise ValueError(f"refused symlink directory in inbox: {sub}")
        if sub_path.exists() and not sub_path.resolve().is_relative_to(inbox_resolved):
            raise ValueError(f"refused directory outside inbox: {sub}")
    candidates: list[Path] = []
    for p in sorted(inbox.iterdir()):
        if p.name.startswith("."):
            continue
        if p.is_symlink():
            summary["errors"] += 1
            summary["details"].append({"file": p.name, "error": "refused symlink in inbox"})
            continue
        if not p.is_file():
            continue
        if not p.resolve().is_relative_to(inbox_resolved):
            summary["errors"] += 1
            summary["details"].append({"file": p.name, "error": "refused path outside inbox"})
            continue
        candidates.append(p)
    for path in candidates:
        summary["files"] += 1
        try:
            items, bot = _load_file_items(path, None, True, nofollow=True)
            res = _ingest_chunked(store, items, bot, dry_run)
        except sqlite3.OperationalError as exc:
            summary["errors"] += 1
            summary["details"].append(
                {"file": path.name, "error": f"OperationalError: {exc}", "retryable": True}
            )
            continue
        except Exception as exc:  # noqa: BLE001 - reject the file, keep going
            message = str(exc) if isinstance(exc, (ValueError, OSError)) else f"{type(exc).__name__}: {exc}"
            summary["errors"] += 1
            detail: dict[str, Any] = {"file": path.name, "error": message}
            if not dry_run:
                problem = _reject(inbox, path, stamp, message)
                if problem:
                    detail["move_error"] = problem
            summary["details"].append(detail)
            continue
        summary["imported"] += res["imported"]
        summary["skipped"] += res["duplicate"] + res["near_duplicate"] + res["already_ingested"]
        summary["errors"] += res["error"]
        bad = [r for r in res["results"] if r.get("outcome") == "error"]
        for r in bad:
            entry = {"file": path.name, "index": r["index"], "error": r["error"]}
            if r.get("retryable"):
                entry["retryable"] = True
            summary["item_errors"].append(entry)
        retry = any(r.get("retryable") for r in bad)
        summary["details"].append(
            {k: res[k] for k in ("imported", "duplicate", "near_duplicate", "already_ingested", "error")}
            | {"file": path.name}
            | ({"retryable": True} if retry else {})
        )
        if not dry_run and not retry:
            permanent = [r for r in bad if not r.get("retryable")]
            all_failed = bool(permanent) and len(permanent) == len(res["results"])
            problem = None
            if permanent:
                problem = _write_item_errors(inbox, path, stamp, items, permanent)
            if all_failed:
                # Nothing in the file could be imported: reject the file as a whole.
                problem = _reject(inbox, path, stamp, f"all {len(permanent)} items failed") or problem
            else:
                try:
                    dest = _safe_subdir(inbox, inbox_resolved, "processed")
                    moved = _safe_dest_file(dest, inbox_resolved, f"{path.name}.{stamp}")
                    shutil.move(str(path), moved)
                except Exception as exc:  # noqa: BLE001
                    problem = f"could not move to processed/: {type(exc).__name__}: {exc}"
            if problem:
                summary["details"][-1]["move_error"] = problem
    return summary
