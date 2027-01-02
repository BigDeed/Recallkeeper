from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from recallkeeper_mcp.auth import generate_token, read_token_file
from recallkeeper_mcp.config import load_settings
from recallkeeper_mcp.dbguard import MissingDatabaseError
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.migrations import SchemaVersionError, schema_status
from recallkeeper_mcp.oauth_store import OAuthStore
from recallkeeper_mcp.sensitivity import RESTRICTED as RESTRICTED_SENSITIVITIES
from recallkeeper_mcp.server import run_server
from recallkeeper_mcp.store import MemoryStore


def cmd_serve(args: argparse.Namespace) -> int:
    if getattr(args, "stdio", False):
        from recallkeeper_mcp.server import run_stdio_server

        run_stdio_server()
        return 0
    run_server()
    return 0


def _refuse_pg_sqlite_only(cmd: str) -> int:
    print(
        f"recallkeeper: {cmd} requires SQLite storage; not supported with "
        "RECALLKEEPER_DATABASE_URL=postgresql://...",
        file=sys.stderr,
    )
    return 2


def cmd_import(args: argparse.Namespace) -> int:
    settings = load_settings()
    if _is_postgres_url(settings):
        return _refuse_pg_sqlite_only("import")
    path = Path(args.file)
    store = MemoryStore(
        settings.db_path, EmbeddingService.create(), recall_floor=settings.recall_floor,
        migrate=False,
    )
    try:
        if path.suffix.lower() == ".jsonl":
            from recallkeeper_mcp.jsonl_io import ImportFormatError, import_lines

            with path.open(encoding="utf-8", newline="\n") as fh:
                lines = [line.removesuffix("\r") for line in fh.read().split("\n")]
            try:
                res = import_lines(store, lines)
            except ImportFormatError as exc:
                print(f"Import failed, nothing was written: {exc}", file=sys.stderr)
                return 1
            print(
                f"Imported {res.imported} memories from {path} "
                f"(skipped existing {res.skipped_existing}, legacy format {res.legacy}, "
                f"tombstoned {res.tombstoned})"
            )
        else:
            text = path.read_text(encoding="utf-8")
            defaults = {
                "kind": args.kind,
                "source_bot": args.source_bot,
            }
            ids = store.import_markdown_bullets(text, defaults)
            print(f"Imported {len(ids)} bullet memories from {path}")
    finally:
        store.close()
    return 0


def _install_token_policies(settings: Any) -> None:
    """Load the token policies, as the server does, so a nightly command knows which writers
    may replace an owner's rule on their own (client_policy.may_replace_owner_rules). Without
    them only the primary token counts, and every other writer's change waits as a card."""
    from recallkeeper_mcp.auth import FileTokenVerifier
    from recallkeeper_mcp.client_policy import install_policies

    try:
        install_policies(FileTokenVerifier(settings.token_file, settings.tokens_dir).policies)
    except Exception as exc:  # noqa: BLE001 - the command still runs, with the safe default
        logging.getLogger(__name__).warning("Token policies not loaded (%s)", type(exc).__name__)


def _is_postgres_url(settings: Any) -> bool:
    raw = (getattr(settings, "database_url", None) or "").strip().lower()
    return raw.startswith(("postgresql:", "postgres:"))


def _is_sqlite_settings(settings: Any) -> bool:
    raw = (getattr(settings, "database_url", None) or "").strip().lower()
    return not raw or raw.startswith("sqlite:")


def _sqlite_guard_path(settings: Any) -> Path | None:
    raw = (getattr(settings, "database_url", None) or "").strip()
    if not raw:
        return settings.db_path
    if not raw.lower().startswith("sqlite:"):
        return None
    from recallkeeper_mcp.storage_backend import _sqlite_path_from_url

    target = _sqlite_path_from_url(raw, settings.db_path)
    return None if str(target) == ":memory:" else target


def _open_cli_store(
    settings: Any,
    embeddings: EmbeddingService,
    *,
    allow_create: bool = True,
    migrate: bool = True,
) -> Any:
    """Open the configured storage backend, running dbguard only for SQLite URLs."""
    from recallkeeper_mcp.dbguard import check_database
    from recallkeeper_mcp.storage_backend import _sqlite_path_from_url, open_storage_backend

    raw_url = (getattr(settings, "database_url", None) or "").strip()
    if not raw_url or raw_url.lower().startswith("sqlite:"):
        target = _sqlite_path_from_url(raw_url, settings.db_path) if raw_url else settings.db_path
        if str(target) != ":memory:":
            check_database(target)
        return MemoryStore(
            target,
            embeddings,
            recall_floor=settings.recall_floor,
            migrate=migrate,
            allow_create=allow_create,
        )
    return open_storage_backend(
        settings,
        embeddings,
        allow_create=allow_create,
        migrate=migrate,
    )


def _run_pg_upkeep(store: Any, *, dry_run: bool) -> dict[str, Any]:
    """Run Postgres-supported upkeep jobs without touching SQLite-only internals."""
    from recallkeeper_mcp.config import env

    out: dict[str, Any] = {}
    jobs: list[tuple[str, Any]] = [
        (
            "expired",
            (lambda: {"dry_run": True, "would_forget": store.count_expired_due()})
            if dry_run
            else (lambda: {"forgotten": store.expire_due()}),
        ),
    ]
    note_raw = env("RETENTION_NOTE_DAYS")
    event_raw = env("RETENTION_EVENT_DAYS")
    if (note_raw and note_raw.strip()) or (event_raw and event_raw.strip()):
        from recallkeeper_mcp.compliance import apply_retention_policy
        from recallkeeper_mcp.upkeep import _parse_retention_days

        jobs.append((
            "retention",
            lambda: apply_retention_policy(
                store,
                note_max_days=_parse_retention_days("RETENTION_NOTE_DAYS"),
                event_max_days=_parse_retention_days("RETENTION_EVENT_DAYS"),
                dry_run=dry_run,
            ),
        ))
    for name, fn in jobs:
        try:
            out[name] = fn()
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).error("upkeep job %s failed (%s)", name, type(exc).__name__)
            out[name] = {"error": type(exc).__name__}
    return out


def cmd_audit(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.embeddings import EmbeddingService as _E

    settings = load_settings()
    _install_token_policies(settings)
    # The audit reads stored vectors, so it does not need to load the embedding model.
    store = _open_cli_store(
        settings, _E(model_name="unused", enabled=False), allow_create=True, migrate=False
    )
    try:
        result = store.run_audit(trigger=args.trigger)
    finally:
        store.close()
    print(json.dumps(result))
    return 0


def cmd_backfill_embeddings(args: argparse.Namespace) -> int:
    """Embed rows that have no vector yet. Uses the local model cache only (no download)."""
    settings = load_settings()
    embeddings = EmbeddingService.create(allow_download=False)
    if not embeddings.enabled:
        print(
            "Embeddings are unavailable (model not cached or disabled); nothing was done.",
            file=sys.stderr,
        )
        return 1
    store = _open_cli_store(settings, embeddings, allow_create=True, migrate=False)
    try:
        counts = store.backfill_embeddings(limit=args.limit)
    finally:
        store.close()
    print(json.dumps(counts))
    return 0


def cmd_secrets_scan(_args: argparse.Namespace) -> int:
    """Read-only: list stored memories that look like they hold a secret (ids and kinds only)."""
    from recallkeeper_mcp.embeddings import EmbeddingService as _E
    from recallkeeper_mcp.secrets_guard import find_secret

    settings = load_settings()
    if _is_postgres_url(settings):
        return _refuse_pg_sqlite_only("secrets-scan")
    store = MemoryStore(settings.db_path, _E(model_name="unused", enabled=False), migrate=False)
    hits = []
    try:
        for row in store._conn.execute(
            "SELECT id, content, subject, tags, source_ref FROM memories WHERE forgotten_at IS NULL"
        ):
            # source_ref skips the card check: chat ids are long digit runs that often pass Luhn.
            for text, cards in (
                (row["content"], True),
                (row["subject"], True),
                (row["tags"], True),
                (row["source_ref"], False),
            ):
                kind = find_secret(text or "", cards=cards)
                if kind:
                    hits.append({"id": row["id"], "looks_like": kind})
                    break
    finally:
        store.close()
    print(json.dumps({"flagged": len(hits), "items": hits}))
    return 0 if not hits else 1


def cmd_ingest(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.ingest import ingest_file

    settings = load_settings()
    _install_token_policies(settings)
    store = _open_cli_store(settings, EmbeddingService.create(), allow_create=True, migrate=False)
    try:
        res = ingest_file(
            store,
            Path(args.file),
            default_bot=args.source_bot,
            dry_run=args.dry_run,
            only_decisions=not args.all_bullets,
        )
    finally:
        store.close()
    print(json.dumps(res))
    return 0 if res["error"] == 0 else 1


def cmd_ingest_inbox(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.ingest import ingest_inbox

    settings = load_settings()
    _install_token_policies(settings)
    inbox = Path(args.dir) if args.dir else settings.data_dir / "inbox"
    store = _open_cli_store(settings, EmbeddingService.create(), allow_create=True, migrate=False)
    try:
        res = ingest_inbox(store, inbox, dry_run=args.dry_run)
        if not args.dry_run and not getattr(args, "no_upkeep", False):
            # The nightly upkeep (R3-b) rides on this nightly timer: summaries and other
            # automatic changes, each with a receipt.
            if getattr(store, "db_path", None) is None:
                res["upkeep"] = _run_pg_upkeep(store, dry_run=False)
            else:
                from recallkeeper_mcp.upkeep import run_upkeep

                res["upkeep"] = run_upkeep(store)
    finally:
        store.close()
    print(json.dumps(res))
    # The ingest is committed before the upkeep runs. A failed upkeep job still fails the
    # timer (exit 1), so OnFailure alerts (R3-d1); the same test as `recallkeeper upkeep`.
    return 0 if res["errors"] == 0 and not _upkeep_failed(res.get("upkeep") or {}) else 1


def _upkeep_failed(res: dict) -> bool:
    return any(isinstance(v, dict) and "error" in v for v in res.values())


def cmd_upkeep(args: argparse.Namespace) -> int:
    """Run the nightly upkeep now (summaries and other automatic changes, with receipts)."""
    from recallkeeper_mcp.upkeep import run_upkeep

    preview = bool(getattr(args, "preview", False))
    settings = load_settings()
    _install_token_policies(settings)
    emb = (
        EmbeddingService(model_name="unused", enabled=False)
        if preview
        else EmbeddingService.create()
    )
    store = _open_cli_store(settings, emb, allow_create=True, migrate=False)
    try:
        if getattr(store, "db_path", None) is None:
            res = _run_pg_upkeep(store, dry_run=preview)
        else:
            res = run_upkeep(store, dry_run=preview)
    finally:
        store.close()
    print(json.dumps(res))
    return 0 if not _upkeep_failed(res) else 1


def cmd_rejected(args: argparse.Namespace) -> int:
    """Owner path for rejected values (R3-b): list them, or lift one (with a receipt)."""
    from recallkeeper_mcp.embeddings import EmbeddingService as _E
    from recallkeeper_mcp.rejections import list_rejections, remove_rejection
    from recallkeeper_mcp.store import utc_now_iso

    settings = load_settings()
    if _is_postgres_url(settings):
        return _refuse_pg_sqlite_only("rejected")
    store = MemoryStore(settings.db_path, _E(model_name="unused", enabled=False), migrate=False)
    try:
        if args.action == "list":
            print(json.dumps({"rejected": list_rejections(store)}))
            return 0
        if args.id is None:
            print("recallkeeper rejected remove needs the id from recallkeeper rejected list", file=sys.stderr)
            return 2
        try:
            with store._write_transaction():
                out = remove_rejection(store, args.id, by="owner-cli", now=utc_now_iso())
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps({"removed": out["id"], "receipt_id": out["receipt_id"]}))
        return 0
    finally:
        store.close()


def cmd_export(_args: argparse.Namespace) -> int:
    import os
    import stat

    from recallkeeper_mcp.embeddings import EmbeddingService as _E
    from recallkeeper_mcp.jsonl_io import export_lines

    settings = load_settings()
    if _is_postgres_url(settings):
        return _refuse_pg_sqlite_only("export")
    # Export only reads, so it does not need the embedding model.
    store = MemoryStore(settings.db_path, _E(model_name="unused", enabled=False), migrate=False)
    try:
        lines = export_lines(store)
    finally:
        store.close()
    try:
        fd = sys.stdout.fileno()
        if stat.S_ISREG(os.fstat(fd).st_mode) and hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
    except (AttributeError, OSError, ValueError):
        pass  # stdout is a pipe, a terminal or a capture object
    for line in lines:
        sys.stdout.write(line + "\n")
    sys.stdout.flush()
    print(
        "Note: this export holds forgotten rows and medical and id text. Keep the file private.",
        file=sys.stderr,
    )
    return 0


def cmd_purge(args: argparse.Namespace) -> int:
    settings = load_settings()
    store = _open_cli_store(settings, EmbeddingService.create(), allow_create=True, migrate=False)
    try:
        result = store.hard_purge_detailed(args.id)
        if not result["purged"]:
            print(f"Memory not found: {args.id}", file=sys.stderr)
            return 1
        print(f"Purged {args.id}")
        if result["revived"]:
            print("Current again (no newer version is left): " + ", ".join(result["revived"]))
        if result["relinked"]:
            print("Now superseded by the next version: " + ", ".join(result["relinked"]))
    finally:
        store.close()
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.restore import main_restore

    settings = load_settings()
    if _is_postgres_url(settings):
        print(
            "recallkeeper: restore is only supported for SQLite databases; "
            "use pg_restore for PostgreSQL.",
            file=sys.stderr,
        )
        return 2
    return main_restore(args, settings)


def cmd_backup(args: argparse.Namespace) -> int:
    """Create a verified, atomic SQLite backup and prune older timestamped copies."""
    import os
    import re
    import sqlite3
    import tempfile

    from recallkeeper_mcp import dblock

    settings = load_settings()
    if _is_postgres_url(settings):
        print(
            "recallkeeper: backup is only supported for SQLite databases; "
            "use pg_dump for PostgreSQL.",
            file=sys.stderr,
        )
        return 2
    db = settings.db_path
    if not db.is_file():
        print(f"recallkeeper: database file does not exist: {db}", file=sys.stderr)
        return 2

    if args.keep is not None:
        keep = args.keep
    else:
        raw_keep = (
            os.environ.get("RECALLKEEPER_BACKUP_KEEP")
            or os.environ.get("NEURALINK_BACKUP_KEEP")
            or "14"
        )
        try:
            keep = int(raw_keep)
        except ValueError:
            print(f"recallkeeper: invalid backup keep count: {raw_keep!r}", file=sys.stderr)
            return 2
    if keep < 1:
        print(f"recallkeeper: backup keep count must be >= 1 (got {keep})", file=sys.stderr)
        return 2

    backup_dir = Path(args.dir).expanduser() if args.dir else settings.data_dir / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    if os.name != "nt" and hasattr(os, "chmod"):
        try:
            os.chmod(backup_dir, 0o700)
        except OSError:
            pass

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = backup_dir / f"recallkeeper-{stamp}.db"
    if dest.exists():
        micro = datetime.now(timezone.utc).microsecond
        dest = backup_dir / f"recallkeeper-{stamp}-{micro:06d}.db"

    backup_re = re.compile(r"^recallkeeper-\d{8}T\d{6}Z(?:-\d{6})?\.db$")
    tmp_path: Path | None = None
    try:
        lock_fd = dblock.acquire_shared(db)
    except dblock.RestoreInProgressError as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        return 2
    try:
        with tempfile.NamedTemporaryFile(
            prefix=".recallkeeper-backup-",
            suffix=".tmp",
            dir=backup_dir,
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        if os.name != "nt" and hasattr(os, "chmod"):
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass

        src: sqlite3.Connection | None = None
        dst: sqlite3.Connection | None = None
        try:
            src = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
            src.execute("PRAGMA busy_timeout=5000")
            dst = sqlite3.connect(str(tmp_path))
            src.backup(dst)
        finally:
            if dst is not None:
                dst.close()
            if src is not None:
                src.close()

        check = sqlite3.connect(str(tmp_path))
        try:
            check.execute("PRAGMA journal_mode=DELETE").fetchone()
            rows = [str(r[0]) for r in check.execute("PRAGMA integrity_check").fetchall()]
            if rows != ["ok"]:
                raise RuntimeError(f"integrity_check failed: {rows[:3]}")
        finally:
            check.close()

        for side in (Path(f"{tmp_path}-wal"), Path(f"{tmp_path}-shm")):
            side.unlink(missing_ok=True)
        os.replace(tmp_path, dest)
        tmp_path = None
    except Exception as exc:  # noqa: BLE001
        if tmp_path is not None:
            for cleanup in (tmp_path, Path(f"{tmp_path}-wal"), Path(f"{tmp_path}-shm")):
                cleanup.unlink(missing_ok=True)
        print(f"recallkeeper: backup failed: {exc}", file=sys.stderr)
        return 1
    finally:
        dblock.release(lock_fd)

    backups = sorted(
        (p for p in backup_dir.iterdir() if p.is_file() and backup_re.match(p.name)),
        key=lambda p: p.name,
        reverse=True,
    )
    pruned: list[str] = []
    for old in backups[keep:]:
        try:
            old.unlink()
            pruned.append(old.name)
        except OSError:
            pass

    result = {
        "backup": str(dest),
        "kept": min(len(backups), keep),
        "pruned": pruned,
    }
    if args.json:
        print(json.dumps(result))
    else:
        print(f"Backup written to {dest} (kept {result['kept']}, pruned {len(pruned)})")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.setup_wizard import DEFAULT_CLIENT, run_init

    return run_init(
        args.client or DEFAULT_CLIENT, transport=args.transport, owner_name=args.owner_name
    )


def cmd_bot_add(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.site_profile import (
        ProfileError,
        load_profile,
        profile_path,
        with_bot,
        write_profile,
    )

    path = profile_path()
    try:
        profile = with_bot(
            load_profile(path),
            args.id,
            args.name,
            tuple(args.alias or ()),
            privileged=args.privileged,
        )
        write_profile(profile, path)
    except ProfileError as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        return 2
    print(f"Added bot {args.id!r} to {path}.")
    print("Restart the server (or the client that starts it) to pick it up.")
    return 0


def cmd_profile(_args: argparse.Namespace) -> int:
    """Where the profile is and which ids it defines. Names and aliases are not printed."""
    from recallkeeper_mcp.site_profile import ProfileError, load_profile, profile_path

    path = profile_path()
    try:
        profile = load_profile(path)
    except ProfileError as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        return 2
    print(f"profile: {path} ({'present' if path.exists() else 'not present, built-in defaults apply'})")
    print(f"owner id: {profile.owner_id}")
    print(f"bot ids: {', '.join(sorted(profile.registry()))}")
    print(f"privileged: {', '.join(sorted(profile.privileged_viewers()))}")
    print(f"seed entities: {len(profile.entities)}")
    settings = load_settings()
    if settings.db_path.exists():
        import sqlite3

        from recallkeeper_mcp.bots import canonical_bot

        conn = sqlite3.connect(f"{settings.db_path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            authors = [r[0] for r in conn.execute("SELECT DISTINCT source_bot FROM memories")]
        except sqlite3.Error:
            authors = []
        finally:
            conn.close()
        unknown = sorted(a for a in authors if canonical_bot(a) is None)
        if unknown:
            print(f"authors in the database with no bot id: {', '.join(unknown)}")
            print("  These bots are refused until the profile lists them (recallkeeper bot-add <id>).")
    return 0


def _request_reload() -> None:
    """Ask a running systemd service to re-read tokens. Best effort; never fails the command.

    The server also re-reads token files within a few seconds on its own, so this is an
    optimization for systemd hosts and a no-op everywhere else.
    """
    import shutil
    import subprocess

    if shutil.which("systemctl") is None:
        return
    try:
        subprocess.run(
            ["systemctl", "--user", "reload", "recallkeeper-mcp.service"],
            capture_output=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def cmd_token_issue(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.token_admin import TokenError, issue_token

    settings = load_settings()
    tokens_dir = settings.tokens_dir or settings.data_dir / "tokens"
    try:
        out = issue_token(
            args.name,
            tokens_dir=tokens_dir,
            bots=args.bot,
            read_only=args.read_only,
            sensitivity_read=args.sensitivity_read,
            owner_words=args.owner_words,
            projects=args.project,
            owner_quotes=args.owner_quotes,
            quotes_replace_rules=args.quotes_replace_rules,
            toolsets=args.toolset,
            principal=args.principal,
            teams=args.team,
            role=args.role,
        )
    except TokenError as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        return 2
    _request_reload()
    print(f"Issued token for {out['client']!r}.")
    print(f"Token file:  {out['token_file']}")
    print(f"Policy file: {out['policy_file']}")
    print(
        "MCP URL:     http://<host>:<port>/mcp  with header  "
        "Authorization: Bearer <contents of the token file>"
    )
    print("The token value is not printed. Read it from that file, and keep it private.")
    print("A reload was requested; the server also picks up token changes within a few seconds.")
    return 0


def cmd_token_revoke(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.token_admin import TokenError, revoke_token

    settings = load_settings()
    tokens_dir = settings.tokens_dir or settings.data_dir / "tokens"
    try:
        out = revoke_token(
            args.name,
            tokens_dir=tokens_dir,
            data_dir=settings.data_dir,
            database_url=settings.database_url,
        )
    except TokenError as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        return 2
    _request_reload()
    for path in out["files"]:
        print(f"Moved: {path}")
    print(f"Kept in {out['moved_to']}. Move the files back to undo.")
    print("A reload was requested; the server also picks up token changes within a few seconds.")
    return 0


def cmd_token_init(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.site_profile import write_private_atomic

    settings = load_settings()
    path = settings.token_file
    if path.exists() and not args.force:
        print(f"Token file already exists: {path}")
        return 0
    token = generate_token()
    write_private_atomic(path, token + "\n")
    print(f"Wrote token to {path}")
    return 0


def cmd_token_show(_args: argparse.Namespace) -> int:
    settings = load_settings()
    token = read_token_file(settings.token_file)
    print(token)
    return 0


def cmd_oauth_list(_args: argparse.Namespace) -> int:
    """Print grant ids and the bot client each one is bound to. Never prints a token."""
    settings = load_settings()
    if _is_postgres_url(settings):
        from recallkeeper_mcp.oauth_store import PostgresOAuthStore

        pg_store = PostgresOAuthStore(settings.database_url)
        try:
            try:
                rows = pg_store.list_grants()
            except ValueError:
                print("recallkeeper: OAuth state is unreadable.", file=sys.stderr)
                return 2
        finally:
            pg_store.close()
    else:
        try:
            rows = OAuthStore(settings.data_dir, create=False).list_grants()
        except ValueError:
            print("recallkeeper: OAuth state file is unreadable.", file=sys.stderr)
            return 2
    if not rows:
        print("No OAuth grants.")
        return 0
    for row in rows:
        created = row.get("created_at")
        if isinstance(created, int):
            stamp = datetime.fromtimestamp(created, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            stamp = "unknown"
        status = "revoked" if row.get("revoked") else "active"
        print(
            f"{row.get('id')}  bot={row.get('bot_client_id')}  "
            f"oauth_client={row.get('oauth_client_id')}  redirect={row.get('redirect_uri')}  "
            f"created={stamp}  status={status}"
        )
    return 0


def cmd_oauth_revoke(args: argparse.Namespace) -> int:
    settings = load_settings()
    if _is_postgres_url(settings):
        from recallkeeper_mcp.oauth_store import PostgresOAuthStore

        pg_store = PostgresOAuthStore(settings.database_url)
        try:
            try:
                count = pg_store.revoke(args.target)
            except ValueError:
                print("recallkeeper: OAuth state is unreadable.", file=sys.stderr)
                return 2
        finally:
            pg_store.close()
        if count == 0:
            print(f"recallkeeper: no active OAuth grant matches {args.target!r}.", file=sys.stderr)
            return 2
        print(f"Revoked {count} OAuth grant(s).")
        return 0
    store = OAuthStore(settings.data_dir, create=False)
    if not store.path.is_file():
        print("recallkeeper: no OAuth grants.", file=sys.stderr)
        return 2
    try:
        count = store.revoke(args.target)
    except ValueError:
        print("recallkeeper: OAuth state file is unreadable.", file=sys.stderr)
        return 2
    if count == 0:
        print(f"recallkeeper: no active OAuth grant matches {args.target!r}.", file=sys.stderr)
        return 2
    print(f"Revoked {count} OAuth grant(s).")
    return 0


def cmd_audit_log(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.compliance import list_audit_events, verify_audit_chain
    from recallkeeper_mcp.embeddings import EmbeddingService as _E

    settings = load_settings()
    store = _open_cli_store(
        settings, _E(model_name="unused", enabled=False), allow_create=True, migrate=False
    )
    try:
        if args.verify:
            result = verify_audit_chain(store)
            if args.json:
                print(json.dumps(result))
            elif result["ok"]:
                print(f"Audit chain OK ({result['entries']} entries, head {result['head_hash']}).")
            else:
                print(
                    f"Audit chain BROKEN at seq {result['broken_at_seq']}: {result['reason']}",
                    file=sys.stderr,
                )
            return 0 if result["ok"] else 1
        events = list_audit_events(
            store, limit=args.limit, action=args.action, client_id=args.client_id
        )
    finally:
        store.close()
    if args.json:
        print(json.dumps({"events": events}))
        return 0
    if not events:
        print("No audit events.")
        return 0
    for ev in events:
        print(
            f"{ev.get('seq')}  {ev.get('ts')}  {ev.get('action')}  "
            f"tool={ev.get('tool')}  client={ev.get('client_id')}  "
            f"principal={ev.get('principal') or '-'}"
        )
    return 0


def cmd_legal_hold(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.compliance import set_legal_hold
    from recallkeeper_mcp.embeddings import EmbeddingService as _E

    settings = load_settings()
    store = _open_cli_store(
        settings, _E(model_name="unused", enabled=False), allow_create=True, migrate=False
    )
    try:
        try:
            out = set_legal_hold(
                store,
                args.memory_id,
                hold=not args.clear,
                reason=args.reason or "",
                client_id="fleet",
                actor_bot="system",
            )
        except ValueError as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()
    if args.json:
        print(json.dumps(out))
    else:
        state = "cleared" if args.clear else "set"
        print(f"Legal hold {state} on {out['id']}.")
    return 0


def cmd_purge_subject(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.compliance import purge_subject
    from recallkeeper_mcp.embeddings import EmbeddingService as _E

    settings = load_settings()
    store = _open_cli_store(
        settings, _E(model_name="unused", enabled=False), allow_create=True, migrate=False
    )
    try:
        try:
            out = purge_subject(
                store,
                entity=args.entity,
                principal=args.principal,
                dry_run=not args.yes,
                client_id="fleet",
            )
        except ValueError as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()
    if args.json:
        print(json.dumps(out))
    elif not args.yes:
        print(f"Dry run (nothing deleted): {json.dumps(out)}. Re-run with --yes to purge.")
    else:
        print(f"Purged subject: {json.dumps(out)}")
    return 0


def cmd_sync_repo(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.embeddings import EmbeddingService as _E
    from recallkeeper_mcp.repo_sync import sync_repo

    if args.project and args.team:
        print("recallkeeper: pass either --project or --team, not both.", file=sys.stderr)
        return 2
    settings = load_settings()
    emb = _E(model_name="unused", enabled=False) if args.dry_run else EmbeddingService.create()
    store = _open_cli_store(
        settings, emb, allow_create=True, migrate=bool(getattr(args, "init_schema", False))
    )
    try:
        try:
            res = sync_repo(
                store,
                args.path,
                project=args.project,
                team=args.team,
                approve_decisions=bool(args.approve_decisions),
                dry_run=bool(args.dry_run),
                check_conflicts=bool(args.check_conflicts),
            )
        except ValueError as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()
    if args.json:
        print(json.dumps(res))
    else:
        prefix = "Dry run: " if args.dry_run else ""
        print(
            f"{prefix}scanned {res['files_scanned']} file(s) from {res['repo']}: "
            f"imported {res['imported']}, superseded {res['superseded']}, "
            f"retired {res['retired']}, skipped {res['skipped']}, "
            f"secrets_blocked {res['secrets_blocked']}, "
            f"errors {len(res['errors'])}, conflicts {len(res['conflicts'])}"
        )
    if res["errors"] or res["secrets_blocked"]:
        return 1
    if args.check_conflicts and res["conflicts"]:
        return 1
    return 0


def cmd_sync_vault(args: argparse.Namespace) -> int:
    import math

    from recallkeeper_mcp.embeddings import EmbeddingService as _E
    from recallkeeper_mcp.vault_sync import export_vault, sync_vault, watch_vault

    if getattr(args, "export", False):
        if args.team:
            print("recallkeeper: --export does not support --team.", file=sys.stderr)
            return 2
        if args.watch is not None:
            print("recallkeeper: --export cannot be combined with --watch.", file=sys.stderr)
            return 2
        settings = load_settings()
        emb = _E(model_name="unused", enabled=False)
        store = _open_cli_store(
            settings, emb, allow_create=False, migrate=bool(getattr(args, "init_schema", False))
        )
        try:
            try:
                res = export_vault(
                    store,
                    args.path,
                    project=args.project,
                    source_bot=args.source_bot,
                    include_private=bool(args.include_private),
                    include_sensitive=bool(args.include_sensitive),
                    dry_run=bool(args.dry_run),
                )
            except ValueError as exc:
                print(f"recallkeeper: {exc}", file=sys.stderr)
                return 2
        finally:
            store.close()
        if args.json:
            print(json.dumps(res), flush=True)
        else:
            prefix = "Dry run: " if res.get("dry_run") else ""
            print(
                f"{prefix}exported {res['memories_exported']} memory(ies) to {args.path}: "
                f"written {res['files_written']}, unchanged {res['files_unchanged']}, "
                f"skipped_sensitive {res['skipped_sensitive']}, skipped_scope {res['skipped_scope']}",
                flush=True,
            )
        return 0

    if args.project and args.team:
        print("recallkeeper: pass either --project or --team, not both.", file=sys.stderr)
        return 2
    if args.watch is not None:
        if args.dry_run:
            print("recallkeeper: --watch cannot be combined with --dry-run.", file=sys.stderr)
            return 2
        if not math.isfinite(args.watch) or args.watch < 0.5:
            print(
                f"recallkeeper: --watch interval must be finite and >= 0.5 seconds (got {args.watch!r}).",
                file=sys.stderr,
            )
            return 2

    def _emit(res: dict[str, Any]) -> None:
        if args.json:
            print(json.dumps(res), flush=True)
            return
        prefix = "Dry run: " if res.get("dry_run") else ""
        print(
            f"{prefix}scanned {res['files_scanned']} note(s) from {res['vault']}: "
            f"imported {res['imported']}, superseded {res['superseded']}, "
            f"retired {res['retired']}, skipped {res['skipped']}, "
            f"secrets_blocked {res['secrets_blocked']}, errors {len(res['errors'])}",
            flush=True,
        )

    settings = load_settings()
    emb = _E(model_name="unused", enabled=False) if args.dry_run else EmbeddingService.create()
    store = _open_cli_store(
        settings, emb, allow_create=True, migrate=bool(getattr(args, "init_schema", False))
    )
    try:
        try:
            if args.watch is not None:
                watch_vault(
                    store,
                    args.path,
                    interval_s=float(args.watch),
                    project=args.project,
                    team=args.team,
                    source_bot=args.source_bot,
                    include=tuple(args.include or ()),
                    exclude=tuple(args.exclude or ()),
                    approve_owner=bool(args.approve_owner),
                    prune_deleted=not bool(args.no_prune),
                    on_cycle=_emit,
                )
                return 0
            res = sync_vault(
                store,
                args.path,
                project=args.project,
                team=args.team,
                source_bot=args.source_bot,
                include=tuple(args.include or ()),
                exclude=tuple(args.exclude or ()),
                approve_owner=bool(args.approve_owner),
                prune_deleted=not bool(args.no_prune),
                dry_run=bool(args.dry_run),
            )
        except ValueError as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()
    _emit(res)
    if res["errors"] or res["secrets_blocked"]:
        return 1
    return 0


# Commands that open the database. Each one is refused before it loads anything when the
# database file is missing in a used folder (dbguard); MemoryStore checks again when it opens.
# restore may create the file on purpose and is not listed; migrate checks the guard itself
# (it has --new-database).
DB_COMMANDS = {
    "serve", "import", "audit", "backfill-embeddings", "secrets-scan", "ingest",
    "ingest-inbox", "export", "purge", "upkeep", "rejected", "backup",
    "audit-log", "legal-hold", "purge-subject", "sync-repo", "sync-vault",
    "playbook", "branch-promote", "dream", "graph", "rotate-key",
}


def cmd_playbook(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.embeddings import EmbeddingService as _E
    from recallkeeper_mcp.playbooks import create_playbook, list_playbooks, match_playbooks

    settings = load_settings()
    store = _open_cli_store(
        settings, _E(model_name="unused", enabled=False), allow_create=False, migrate=False
    )
    try:
        try:
            if args.playbook_cmd == "add":
                prov = "owner_words" if args.owner_words else "bot_inferred"
                res = create_playbook(
                    store,
                    slug=args.slug,
                    title=args.title,
                    trigger=args.trigger,
                    steps=args.step,
                    verification=args.verification or "",
                    project=args.project,
                    source_bot=args.bot,
                    provenance=prov,
                    client_id="fleet",
                )
                if args.json:
                    print(json.dumps(res))
                else:
                    print(f"Created playbook '{args.slug}' (id {res.get('id', '')})")
                return 0
            if args.playbook_cmd == "list":
                items = list_playbooks(
                    store, project=args.project, viewer=None, client_id="fleet"
                )
                if args.json:
                    print(json.dumps(items))
                else:
                    for item in items:
                        print(f"{item.get('slug', '')}: {item.get('title', '')}")
                return 0
            items = match_playbooks(
                store,
                args.query,
                project=args.project,
                viewer=None,
                client_id="fleet",
                limit=args.limit,
            )
            if args.json:
                print(json.dumps(items))
            else:
                for item in items:
                    print(f"{item.get('slug', '')}: {item.get('title', '')}")
            return 0
        except ValueError as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()


def cmd_branch_promote(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.embeddings import EmbeddingService as _E
    from recallkeeper_mcp.store_bubbles import promote_branch

    settings = load_settings()
    store = _open_cli_store(
        settings, _E(model_name="unused", enabled=False), allow_create=False, migrate=False
    )
    try:
        try:
            res = promote_branch(
                store,
                project=args.project,
                branch=args.branch,
                source_bot=args.bot,
                client_id="fleet",
                dry_run=bool(args.dry_run),
            )
        except ValueError as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()
    if args.json:
        print(json.dumps(res))
    else:
        prefix = "Dry run: " if args.dry_run else ""
        print(
            f"{prefix}branch-promote {args.project}@{args.branch}: "
            f"{json.dumps(res)}"
        )
    return 0


def cmd_dream(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.dream import run_dream
    from recallkeeper_mcp.embeddings import EmbeddingService as _E

    if args.max_proposals < 1:
        print("recallkeeper: --max-proposals must be >= 1.", file=sys.stderr)
        return 2
    settings = load_settings()
    store = _open_cli_store(
        settings, _E(model_name="unused", enabled=False), allow_create=False, migrate=False
    )
    try:
        try:
            res = run_dream(
                store,
                project=args.project,
                client_id="fleet",
                dry_run=bool(args.dry_run),
                max_proposals=args.max_proposals,
            )
        except ValueError as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()
    if args.json:
        print(json.dumps(res))
    else:
        prefix = "Dry run: " if res.get("dry_run") else ""
        print(
            f"{prefix}dream: duplicates_flagged {res.get('duplicates_flagged', 0)}, "
            f"relations_proposed {res.get('relations_proposed', 0)}, "
            f"playbook_drafts {res.get('playbook_drafts', 0)}"
        )
    return 0


def cmd_graph(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.embeddings import EmbeddingService as _E

    settings = load_settings()
    store = _open_cli_store(
        settings, _E(model_name="unused", enabled=False), allow_create=False, migrate=False
    )
    try:
        try:
            rows = store.entity_neighbors(
                args.entity,
                hops=args.hops,
                as_of=args.as_of,
                viewer=None,
                client_id="fleet",
            )
        except ValueError as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()
    if args.json:
        print(json.dumps(rows))
    else:
        for row in rows:
            rel = row.get("relation", "")
            hop = row.get("hop", row.get("depth", ""))
            eid = row.get("entity", row.get("entity_id", row.get("id", "")))
            print(f"[hop {hop}] {eid} ({rel})")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.benchmarks import format_markdown_scorecard, run_all_benchmarks

    report = run_all_benchmarks(quick=bool(args.quick))
    text = (
        json.dumps(report, indent=2)
        if args.json
        else format_markdown_scorecard(report)
    )
    if args.output:
        out_path = Path(args.output)
        if out_path.is_symlink():
            print(f"recallkeeper: refusing symlinked output path: {out_path}", file=sys.stderr)
            return 2
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report.get("summary", {}).get("passed") else 1


def cmd_keygen_encryption(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.crypto_at_rest import EncryptionKeyError, generate_key_file

    key_path = Path(args.key_file)
    try:
        kr = generate_key_file(key_path, kid=args.kid)
    except (EncryptionKeyError, ValueError, OSError) as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        return 2
    out = {"key_file": str(key_path), "active_kid": kr.active_kid}
    if args.json:
        print(json.dumps(out))
    else:
        print(f"Generated encryption keyring {key_path} (active_kid={kr.active_kid})")
    return 0


def cmd_rotate_key(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.crypto_at_rest import (
        EncryptionKeyError,
        add_rotation_key,
        load_keyring,
    )
    from recallkeeper_mcp.embeddings import EmbeddingService as _E
    from recallkeeper_mcp.store_maintenance import rotate_encryption_key

    new_path = Path(args.new_key_file)
    try:
        old_kr = (
            load_keyring(Path(args.old_key_file))
            if args.old_key_file
            else load_keyring()
        )
        if args.add_key:
            old_from_add, new_kr = add_rotation_key(new_path)
            if old_kr is None:
                old_kr = old_from_add
        else:
            new_kr = load_keyring(new_path)
        if new_kr is None:
            print(f"recallkeeper: keyring file not found or empty: {new_path}", file=sys.stderr)
            return 2
    except (EncryptionKeyError, ValueError, OSError) as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        return 2

    settings = load_settings()
    store = _open_cli_store(
        settings, _E(model_name="unused", enabled=False), allow_create=False, migrate=False
    )
    try:
        try:
            res = rotate_encryption_key(store, old_keyring=old_kr, new_keyring=new_kr)
        except (EncryptionKeyError, ValueError, OSError) as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()
    payload = {**res, "active_kid": new_kr.active_kid}
    if args.json:
        print(json.dumps(payload))
    else:
        print(
            f"Rotated encryption keys (active_kid={new_kr.active_kid}): "
            f"rotated {res.get('rotated', 0)}, encrypted_new {res.get('encrypted_new', 0)}, "
            f"skipped_unencrypted {res.get('skipped_unencrypted', 0)}, "
            f"total_checked {res.get('total_checked', 0)}"
        )
    return 0


def cmd_crypto_status(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.crypto_at_rest import pqc_status

    status = pqc_status()
    if args.json:
        print(json.dumps(status, indent=2))
    else:
        print(
            f"CNSA 2.0 ready: {status['cnsa_2_0_ready']}\n"
            f"Symmetric at rest: {status['symmetric_at_rest']}\n"
            f"KDF hash: {status['kdf_hash']}\n"
            f"Default bundle signing: {status['default_bundle_signing']}\n"
            f"Default bundle KEM: {status['default_bundle_kem']}\n"
            f"OpenSSL: {status['openssl_version']}"
        )
    return 0


def cmd_bundle(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.bundles import (
        BundleVerificationError,
        export_bundle,
        generate_bundle_kem_keypair,
        generate_bundle_keypair,
        generate_hmac_key,
        import_bundle,
        verify_bundle,
    )
    from recallkeeper_mcp.crypto_at_rest import EncryptionKeyError
    from recallkeeper_mcp.embeddings import EmbeddingService as _E
    from recallkeeper_mcp.secrets_guard import SecretFound

    subcmd = args.bundle_cmd
    if subcmd == "keygen":
        has_priv = bool(args.private)
        has_pub = bool(args.public)
        has_kem_priv = bool(args.kem_private)
        has_kem_pub = bool(args.kem_public)
        has_hmac = bool(args.hmac)
        if has_priv != has_pub:
            print("recallkeeper: pass both --private and --public for signing keys.", file=sys.stderr)
            return 2
        if has_kem_priv != has_kem_pub:
            print(
                "recallkeeper: pass both --kem-private and --kem-public for KEM keys.",
                file=sys.stderr,
            )
            return 2
        if not has_priv and not has_kem_priv and not has_hmac:
            print(
                "recallkeeper: pass --private/--public, --kem-private/--kem-public, and/or --hmac.",
                file=sys.stderr,
            )
            return 2
        out: dict[str, str] = {}
        try:
            if has_priv and has_pub:
                generate_bundle_keypair(
                    Path(args.private),
                    Path(args.public),
                    algorithm=args.algorithm,
                )
                out["private_key"] = str(args.private)
                out["public_key"] = str(args.public)
                out["algorithm"] = str(args.algorithm)
            if has_kem_priv and has_kem_pub:
                generate_bundle_kem_keypair(
                    Path(args.kem_private),
                    Path(args.kem_public),
                    algorithm=args.kem_algorithm,
                )
                out["kem_private_key"] = str(args.kem_private)
                out["kem_public_key"] = str(args.kem_public)
                out["kem_algorithm"] = str(args.kem_algorithm)
            if has_hmac:
                generate_hmac_key(Path(args.hmac))
                out["hmac_key"] = str(args.hmac)
        except (ValueError, OSError) as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(out))
        else:
            print(f"Generated bundle keys: {json.dumps(out)}")
        return 0

    if subcmd == "verify":
        try:
            res = verify_bundle(
                Path(args.bundle),
                verify_key_path=Path(args.verify_key),
                decrypt_key_path=Path(args.decrypt_key) if args.decrypt_key else None,
            )
        except BundleVerificationError as exc:
            print(f"recallkeeper: bundle verification failed: {exc}", file=sys.stderr)
            return 1
        except (ValueError, OSError) as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(res))
        else:
            print(f"Verified bundle {args.bundle}")
        return 0

    # bundle export / import require a valid database.
    settings = load_settings()
    if _is_sqlite_settings(settings):
        from recallkeeper_mcp.dbguard import check_database

        guard_path = _sqlite_guard_path(settings)
        if guard_path is not None:
            check_database(guard_path)
        gate_code = _schema_gate(settings)
        if gate_code is not None:
            return gate_code

    store = _open_cli_store(
        settings, _E(model_name="unused", enabled=False), allow_create=False, migrate=False
    )
    try:
        try:
            if subcmd == "export":
                res = export_bundle(
                    store,
                    Path(args.out),
                    signing_key_path=Path(args.signing_key),
                    project=args.project,
                    client_id="fleet",
                    include_superseded=bool(args.include_superseded),
                    encrypt_to_public_key_path=(
                        Path(args.encrypt_to) if args.encrypt_to else None
                    ),
                )
            else:
                res = import_bundle(
                    store,
                    Path(args.bundle),
                    verify_key_path=Path(args.verify_key),
                    decrypt_key_path=Path(args.decrypt_key) if args.decrypt_key else None,
                    trust_owner_words=bool(args.trust_owner_words),
                    client_id="fleet",
                )
        except (BundleVerificationError, SecretFound) as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 1
        except (EncryptionKeyError, ValueError, OSError) as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()
    if args.json:
        print(json.dumps(res))
    else:
        print(f"bundle {subcmd}: {json.dumps(res)}")
    return 0

def cmd_hooks(args: argparse.Namespace) -> int:
    from recallkeeper_mcp.embeddings import EmbeddingService as _E
    from recallkeeper_mcp.hooks import hooks_status, install_hooks, run_hook, uninstall_hooks

    subcmd = args.hooks_cmd
    try:
        if subcmd == "install":
            target = Path.home() if args.scope == "user" else Path(args.dir or ".")
            res = install_hooks(
                args.agent,
                target_dir=target,
                project=args.project,
                data_dir=args.data_dir,
                bot=args.bot,
            )
            if args.json:
                print(json.dumps(res))
            else:
                print(f"Installed {res['agent']} hooks in {res['config_path']}")
            return 0
        if subcmd == "uninstall":
            target = Path.home() if args.scope == "user" else Path(args.dir or ".")
            res = uninstall_hooks(args.agent, target_dir=target)
            if args.json:
                print(json.dumps(res))
            else:
                print(f"Removed {res['removed']} Recallkeeper hook(s) from {res['config_path']}")
            return 0
        if subcmd == "status":
            target = Path.home() if args.scope == "user" else Path(args.dir or ".")
            res = hooks_status(target_dir=target)
            if args.json:
                print(json.dumps(res))
            else:
                for agent_key, info in res["agents"].items():
                    state = "installed" if info["installed"] else info.get("error", "not installed")
                    print(f"{agent_key}: {state} ({info['config_path']})")
            return 0
    except ValueError as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        return 2

    # hooks run <event>
    if getattr(args, "data_dir", None):
        import os

        os.environ["RECALLKEEPER_DATA_DIR"] = str(args.data_dir)
    settings = load_settings()
    if _is_sqlite_settings(settings):
        from recallkeeper_mcp.dbguard import check_database

        guard_path = _sqlite_guard_path(settings)
        if guard_path is not None:
            check_database(guard_path)
        gate_code = _schema_gate(settings)
        if gate_code is not None:
            return gate_code

    stdin_text = ""
    if args.event in ("pre-compact", "stop"):
        if not sys.stdin.isatty():
            stdin_text = sys.stdin.read(65536 + 1024)

    cursor_dir = (
        Path(args.cursor_dir)
        if args.cursor_dir is not None
        else settings.data_dir / "hook-cursors"
    )
    emb = _E(model_name="unused", enabled=False)
    store = _open_cli_store(settings, emb, allow_create=False, migrate=False)
    try:
        try:
            res = run_hook(
                args.event,
                store=store,
                stdin_text=stdin_text,
                project=args.project,
                bot=args.bot,
                cursor_dir=cursor_dir,
            )
        except ValueError as exc:
            print(f"recallkeeper: {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()

    if args.json:
        print(json.dumps(res))
    elif args.event == "session-start":
        if res.get("context"):
            print(res["context"])
    elif res.get("status") == "secret_blocked":
        print("recallkeeper: hook payload blocked by secret scanner.", file=sys.stderr)
    return 0


# Commands that must not be stopped by the schema gate.
GATE_EXEMPT = {
    "serve", "migrate", "restore", "backup", "token-init", "token-show", "token-issue",
    "token-revoke", "oauth-list", "oauth-revoke", "init", "bot-add", "profile", "hooks",
    "benchmark", "keygen-encryption", "bundle", "crypto-status",
}


def _schema_gate(settings) -> int | None:
    """Exit code 2 (with a message) when the live schema does not match this code, else None.
    Runs before any embedding model is loaded and before the database is opened for writing."""
    status = schema_status(settings.db_path)
    if status.exists and not status.ok:
        print(f"recallkeeper: {status.describe()}", file=sys.stderr)
        return 2
    return None


def _service_answers(host: str, port: int, timeout_s: float = 2.0) -> bool:
    import urllib.request

    bare = host.strip()
    if bare.startswith("[") and bare.endswith("]"):
        bare = bare[1:-1]
    target = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(bare, bare)
    if ":" in target:
        target = f"[{target}]"
    try:
        with urllib.request.urlopen(f"http://{target}:{port}/health", timeout=timeout_s):
            return True
    except Exception as exc:  # an HTTP error status still means a server answered
        return hasattr(exc, "code")


def cmd_migrate(args: argparse.Namespace) -> int:
    import sqlite3

    from recallkeeper_mcp import dblock
    from recallkeeper_mcp.migrations import rollback_migration

    settings = load_settings()
    if _is_postgres_url(settings):
        if args.rollback is not None:
            print(
                "recallkeeper: migrate --rollback is only supported for SQLite databases.",
                file=sys.stderr,
            )
            return 2
        if args.status:
            print("database: postgresql (schema managed by init_schema)")
            return 0
        store = _open_cli_store(
            settings,
            EmbeddingService(model_name="unused", enabled=False),
            allow_create=True,
            migrate=True,
        )
        store.close()
        print("PostgreSQL schema initialized.")
        return 0
    db = settings.db_path
    status = schema_status(db)

    if args.status:
        if not status.exists:
            print("database: new (no file yet); every migration is pending")
        print(f"code expects: v{status.code_version}")
        print(f"applied: {', '.join(f'v{v}' for v in status.applied) or 'none'}")
        print(f"pending: {', '.join(f'v{v}' for v in status.pending) or 'none'}")
        print(f"unknown (applied but not in this code): {', '.join(f'v{v}' for v in status.unknown) or 'none'}")
        return 0

    if args.rollback is not None:
        target = args.rollback
        if not args.yes:
            print(
                f"Refusing: rolling back to v{target} changes the live schema. Re-run with --yes.",
                file=sys.stderr,
            )
            return 2
        if not status.exists:
            print("Nothing to roll back: the database does not exist.", file=sys.stderr)
            return 2
        if status.unknown:
            print(f"recallkeeper: {status.describe()}", file=sys.stderr)
            return 2
        if target < 0 or target >= (max(status.applied, default=0)):
            print(
                f"Nothing to roll back: the schema is at v{status.db_version}, target v{target}.",
                file=sys.stderr,
            )
            return 2
    elif not status.exists:
        # A plain migrate creates and initializes a new database only in a fresh folder. In a
        # folder that was used (the marker names this file), the database is lost: refuse like
        # every other command, unless --new-database or RECALLKEEPER_ALLOW_NEW_DB=1 (R3-d1).
        from recallkeeper_mcp import dbguard

        if not args.new_database:
            try:
                dbguard.check_database(db)
            except MissingDatabaseError as exc:
                print(
                    f"recallkeeper: {exc} To start a new empty database on purpose, run "
                    "recallkeeper migrate --new-database.",
                    file=sys.stderr,
                )
                return 2
    elif status.unknown:
        print(f"recallkeeper: {status.describe()}", file=sys.stderr)
        return 2
    elif not status.pending:
        print(f"Schema is up to date (v{status.db_version}).")
        return 0

    if not args.force and _service_answers(settings.host, settings.port):
        print(
            "Refusing: the service answers on its configured port, so it holds the old schema "
            "in memory. Stop the service first (or use --force if you know it is safe).",
            file=sys.stderr,
        )
        return 2

    if args.rollback is not None:
        lock = dblock.try_exclusive(db)
        if lock is None:
            print(
                f"Refusing: another process has {db} open. Stop it first before rolling back.",
                file=sys.stderr,
            )
            return 2
        try:
            conn = sqlite3.connect(str(db), check_same_thread=False)
            try:
                conn.execute("PRAGMA busy_timeout=5000")
                conn.execute("PRAGMA foreign_keys=ON")
                while True:
                    current = schema_status(db).applied
                    if not current or max(current) <= args.rollback:
                        break
                    v = max(current)
                    rollback_migration(conn, v, db)
                    print(f"Rolled back v{v} (backup written to {db.parent / 'backups'})")
            finally:
                conn.close()
        finally:
            lock.release()
        print(f"Schema is now v{schema_status(db).db_version}.")
        return 0

    # migrate may create a new database on purpose: a fresh folder, --new-database or
    # RECALLKEEPER_ALLOW_NEW_DB=1 (checked above). restore creates its own file.
    store = MemoryStore(
        db, EmbeddingService(model_name="unused", enabled=False), migrate=True,
        allow_create=bool(args.new_database) or not status.exists,
    )
    store.close()
    after = schema_status(db)
    applied = [v for v in status.pending if v in after.applied]
    print(
        f"Applied {', '.join(f'v{v}' for v in applied) or 'nothing'}; "
        f"schema is now v{after.db_version}."
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="recallkeeper")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser(
        "serve",
        help="Run the MCP server: HTTP by default, or --stdio when a client starts it",
    )
    serve.add_argument(
        "--stdio", action="store_true",
        help="Talk MCP over stdin and stdout instead of listening on a port",
    )
    serve.set_defaults(func=cmd_serve)

    imp = sub.add_parser(
        "import",
        help="Import a JSONL export (v2 or legacy) or Markdown bullets",
        description=(
            "FILE.jsonl is an export from `recallkeeper export`. A version 2 export keeps ids, "
            "sensitivity, supersede chains, event dates, entity links and forgotten rows, and "
            "skips ids that already exist. An older export is re-created as new rows with its "
            "supersede chains rebuilt. Every line is checked first: a bad line exits 1 and "
            "nothing is written. Any other file is read as Markdown bullets "
            "(--kind and --source-bot apply)."
        ),
    )
    imp.add_argument("file")
    imp.add_argument("--kind", default="fact")
    imp.add_argument("--source-bot", default="import")
    imp.set_defaults(func=cmd_import)

    aud = sub.add_parser("audit", help="Run the contradiction and stale audit (writes flags only)")
    aud.add_argument("--trigger", default="cli")
    aud.set_defaults(func=cmd_audit)

    bf = sub.add_parser(
        "backfill-embeddings",
        help="Embed memories that have no vector yet (needs the model in the local cache)",
    )
    bf.add_argument("--limit", type=int, default=None, help="Embed at most N rows")
    bf.set_defaults(func=cmd_backfill_embeddings)

    scan = sub.add_parser("secrets-scan", help="List stored memories that look like they hold a secret (read-only)")
    scan.set_defaults(func=cmd_secrets_scan)

    ing = sub.add_parser("ingest", help="Ingest one JSONL or Markdown file of bot notes")
    ing.add_argument("file")
    ing.add_argument("--source-bot", default=None)
    ing.add_argument("--dry-run", action="store_true")
    ing.add_argument("--all-bullets", action="store_true", help="Do not filter Markdown bullets by decision cues")
    ing.set_defaults(func=cmd_ingest)

    inb = sub.add_parser("ingest-inbox", help="Nightly job: ingest every file in the inbox directory")
    inb.add_argument("--dir", default=None)
    inb.add_argument("--dry-run", action="store_true")
    inb.add_argument(
        "--no-upkeep", action="store_true",
        help="Skip the nightly upkeep (summaries and other automatic changes) after the ingest",
    )
    inb.set_defaults(func=cmd_ingest_inbox)

    upk = sub.add_parser(
        "upkeep", help="Run the nightly upkeep now: summaries and other automatic changes, with receipts"
    )
    upk.add_argument(
        "--preview", "--dry-run", dest="preview", action="store_true",
        help="Report what every upkeep job would change without writing",
    )
    upk.set_defaults(func=cmd_upkeep)

    exp = sub.add_parser(
        "export",
        help="Export every memory as JSONL (version 2, includes forgotten and sensitive rows)",
        description=(
            "Writes one JSON line per memory to stdout: all rows, including superseded, "
            "forgotten, medical and id rows, with entity links. When stdout is a file, its mode "
            "is set to 0600. Keep the file private."
        ),
    )
    exp.set_defaults(func=cmd_export)

    rej = sub.add_parser(
        "rejected", help="Owner only: list rejected values, or remove one so bots may store it again"
    )
    rej.add_argument("action", choices=("list", "remove"))
    rej.add_argument("id", nargs="?", type=int, help="the id from 'recallkeeper rejected list'")
    rej.set_defaults(func=cmd_rejected)

    purge = sub.add_parser("purge", help="Hard-delete a memory by id (admin)")
    purge.add_argument("id")
    purge.set_defaults(func=cmd_purge)

    rst = sub.add_parser(
        "restore",
        help="List backups, or restore the database from one (dry run unless --yes)",
        description=(
            "recallkeeper restore --list [--dir D] lists candidate backups, newest first. "
            "recallkeeper restore FILE checks FILE on a staging copy and compares counts "
            "(dry run, changes nothing). recallkeeper restore FILE --yes replaces the live "
            "database: it refuses while the service or a job has the database open or the "
            "port is in use, keeps a pre-restore copy, moves the old files aside and rolls "
            "back on failure. Exit codes: 0 ok, 1 bad backup or failed restore, 2 refused."
        ),
    )
    rst.add_argument("file", nargs="?", help="Backup file to restore from")
    rst.add_argument("--list", action="store_true", help="List candidate backups, newest first")
    rst.add_argument("--dir", default=None, help="Directory for --list (default <data dir>/backups)")
    rst.add_argument("--yes", action="store_true", help="Really restore (default is a dry run)")
    rst.set_defaults(func=cmd_restore)

    bkp = sub.add_parser(
        "backup",
        help="Create a verified SQLite backup and rotate older copies",
    )
    bkp.add_argument("--dir", default=None, help="Backup directory (default <data dir>/backups)")
    bkp.add_argument(
        "--keep", type=int, default=None,
        help="Number of timestamped backups to keep (default RECALLKEEPER_BACKUP_KEEP or 14)",
    )
    bkp.add_argument("--json", action="store_true", help="Print JSON output")
    bkp.set_defaults(func=cmd_backup)

    tok = sub.add_parser("init", help="First-run setup: create the data dir, database and token, then print client config")
    tok.add_argument(
        "--client", default=None,
        help=(
            "Print config for this client: generic (default), claude, codex, cursor, "
            "antigravity, windsurf, zed, grok-bot"
        ),
    )
    tok.add_argument(
        "--transport", default=None, choices=["stdio", "http"],
        help="stdio: the client starts the server. http: a shared server with a token. "
             "Default: what the client normally uses",
    )
    tok.add_argument(
        "--owner-name", default=None,
        help="Your name, as agents should refer to you (written to a new profile only)",
    )
    tok.set_defaults(func=cmd_init)

    bot = sub.add_parser(
        "bot-add",
        help="Register a bot id in the site profile, so it can write memories",
    )
    bot.add_argument("id", help="Bot id: lowercase letters, digits and '-'")
    bot.add_argument("--name", default=None, help="Display name (default: the id)")
    bot.add_argument("--alias", action="append", default=None, help="Another name for it (repeatable)")
    bot.add_argument(
        "--privileged", action="store_true",
        help="Let it read medical and id records on the primary token",
    )
    bot.set_defaults(func=cmd_bot_add)

    prof = sub.add_parser("profile", help="Show where the site profile is and which ids it defines")
    prof.set_defaults(func=cmd_profile)

    tok = sub.add_parser("token-init", help="Create bearer token file if missing")
    tok.add_argument("--force", action="store_true")
    tok.set_defaults(func=cmd_token_init)

    issue = sub.add_parser(
        "token-issue",
        help="Create a per-client token and policy (works on any OS)",
        description=(
            "Writes NAME and NAME.policy.json into the tokens dir, both private. The policy is "
            "validated before anything is written, and an existing file is never overwritten. "
            "The token value is never printed."
        ),
    )
    issue.add_argument("name", help="Client name: lowercase letters, digits and '-'")
    issue.add_argument("--bot", action="append", default=None, metavar="ID",
                       help="Bot id this client may use (repeatable; defaults to NAME)")
    issue.add_argument("--read-only", action="store_true", help="Policy write=false")
    issue.add_argument(
        "--sensitivity-read",
        action="append",
        default=None,
        metavar="CLASS",
        choices=list(RESTRICTED_SENSITIVITIES),
        help=(
            "Allow reading restricted sensitivity classes "
            f"({', '.join(RESTRICTED_SENSITIVITIES)}; repeatable)"
        ),
    )
    issue.add_argument("--owner-words", action="store_true", help="Allow owner_words provenance")
    issue.add_argument(
        "--owner-quotes",
        action="store_true",
        help="Allow owner_words for text the owner typed in this bot's chat, with a source_ref "
        "(narrower than --owner-words: no undo, no rejected values)",
    )
    issue.add_argument(
        "--quotes-replace-rules",
        action="store_true",
        help="With --owner-quotes: a quoted change of mind replaces the older rule on its own "
        "instead of raising a review card",
    )
    issue.add_argument("--project", action="append", default=None, metavar="NAME",
                       help="Limit project memories to this project (repeatable; default any). "
                       "With one, the token works in it unless a call names another.")
    issue.add_argument("--toolset", action="append", default=None, metavar="GROUP",
                       help="Limit offered tools to core plus this toolset group (repeatable, "
                       "or 'all'; default inherits server)")
    issue.add_argument("--principal", default=None, metavar="ID",
                       help="Principal identity bound to this token")
    issue.add_argument("--team", action="append", default=None, metavar="SLUG",
                       help="Team scope this token may access (repeatable)")
    issue.add_argument("--role", default=None, choices=("admin", "approver", "member", "service"),
                       help="Governance role for this token")
    issue.set_defaults(func=cmd_token_issue)

    alog = sub.add_parser(
        "audit-log",
        help="List or verify the tamper-evident compliance access audit log",
    )
    alog.add_argument("--verify", action="store_true", help="Verify the SHA-256 hash chain")
    alog.add_argument("--limit", type=int, default=100, help="Max events to list (default 100)")
    alog.add_argument("--action", default=None, help="Filter by action")
    alog.add_argument("--client-id", default=None, help="Filter by client id")
    alog.add_argument("--json", action="store_true", help="Print JSON output")
    alog.set_defaults(func=cmd_audit_log)

    lhold = sub.add_parser(
        "legal-hold",
        help="Set or clear a legal hold preventing deletion of a memory",
    )
    lhold.add_argument("memory_id", help="Memory id to place under or release from legal hold")
    lhold.add_argument("--reason", default=None, help="Reason for setting or clearing the hold")
    lhold.add_argument("--clear", action="store_true", help="Clear the legal hold")
    lhold.add_argument("--json", action="store_true", help="Print JSON output")
    lhold.set_defaults(func=cmd_legal_hold)

    psub = sub.add_parser(
        "purge-subject",
        help="Hard-delete memories for an entity or principal (dry run unless --yes)",
    )
    psub_target = psub.add_mutually_exclusive_group(required=True)
    psub_target.add_argument("--entity", default=None, help="Entity slug to purge")
    psub_target.add_argument("--principal", default=None, help="Principal id to purge")
    psub.add_argument("--yes", action="store_true", help="Actually delete matching memories")
    psub.add_argument("--json", action="store_true", help="Print JSON output")
    psub.set_defaults(func=cmd_purge_subject)

    srep = sub.add_parser(
        "sync-repo",
        help="Sync ADRs and agent rulebooks from a local repository checkout",
    )
    srep.add_argument("path", help="Path to the repository directory")
    srep.add_argument("--project", default=None, help="Target project scope slug")
    srep.add_argument("--team", default=None, help="Target team scope slug")
    srep.add_argument(
        "--approve-decisions",
        action="store_true",
        help="Store accepted ADRs and rules with owner_words provenance",
    )
    srep.add_argument("--dry-run", action="store_true", help="Report planned changes without writing")
    srep.add_argument(
        "--check-conflicts",
        action="store_true",
        help="Check target scope for contradictions and exit 1 if any are found",
    )
    srep.add_argument(
        "--init-schema",
        action="store_true",
        help="Initialize database schema before syncing (useful on fresh Postgres databases)",
    )
    srep.add_argument("--json", action="store_true", help="Print JSON output")
    srep.set_defaults(func=cmd_sync_repo)

    svault = sub.add_parser(
        "sync-vault",
        help="Sync Markdown or Obsidian vault notes into Recallkeeper",
    )
    svault.add_argument("path", help="Path to the vault directory")
    svault.add_argument("--project", default=None, help="Target project scope slug")
    svault.add_argument("--team", default=None, help="Target team scope slug")
    svault.add_argument("--source-bot", default="system", help="Source bot id for writes (default system)")
    svault.add_argument("--include", action="append", default=None, metavar="PAT",
                        help="Include dir prefix or glob pattern (repeatable)")
    svault.add_argument("--exclude", action="append", default=None, metavar="PAT",
                        help="Exclude dir prefix or glob pattern (repeatable)")
    svault.add_argument(
        "--approve-owner", "--approve-decisions", dest="approve_owner", action="store_true",
        help="Store rule, decision, and preference notes with owner_words provenance",
    )
    svault.add_argument("--no-prune", action="store_true", help="Do not retire deleted vault notes")
    svault.add_argument(
        "--init-schema", action="store_true",
        help="Initialize database schema before syncing (useful on fresh Postgres databases)",
    )
    svault.add_argument("--dry-run", action="store_true", help="Report planned changes without writing")
    svault.add_argument("--watch", type=float, default=None, metavar="SECONDS",
                        help="Poll vault directory every SECONDS (>= 0.5) and sync on changes")
    svault.add_argument(
        "--export", action="store_true",
        help="Export active visible memories to Markdown files with YAML frontmatter",
    )
    svault.add_argument(
        "--include-private", action="store_true",
        help="Include private-scope memories when used with --export",
    )
    svault.add_argument(
        "--include-sensitive", action="store_true",
        help="Include non-normal sensitivity memories when used with --export (requires privileged --source-bot)",
    )
    svault.add_argument("--json", action="store_true", help="Print JSON output")
    svault.set_defaults(func=cmd_sync_vault)

    hooks_p = sub.add_parser(
        "hooks",
        help="Install, inspect, remove, or run coding-agent lifecycle hooks",
    )
    hooks_sub = hooks_p.add_subparsers(dest="hooks_cmd", required=True)
    hook_agents = ("claude-code", "gemini-cli", "cursor", "codex")

    h_inst = hooks_sub.add_parser("install", help="Install Recallkeeper hooks for an agent harness")
    h_inst.add_argument("agent", choices=hook_agents)
    h_inst.add_argument("--scope", choices=("project", "user"), default="project")
    h_inst.add_argument("--dir", default=None, help="Target repo directory for --scope project")
    h_inst.add_argument("--project", default=None, help="Project scope slug for hook commands")
    h_inst.add_argument("--data-dir", default=None, help="Recallkeeper data directory")
    h_inst.add_argument("--bot", default="coding-agent", help="Bot id for hook commands")
    h_inst.add_argument("--json", action="store_true", help="Print JSON output")
    h_inst.set_defaults(func=cmd_hooks)

    h_uninst = hooks_sub.add_parser("uninstall", help="Remove Recallkeeper hooks for an agent harness")
    h_uninst.add_argument("agent", choices=hook_agents)
    h_uninst.add_argument("--scope", choices=("project", "user"), default="project")
    h_uninst.add_argument("--dir", default=None, help="Target repo directory for --scope project")
    h_uninst.add_argument("--json", action="store_true", help="Print JSON output")
    h_uninst.set_defaults(func=cmd_hooks)

    h_stat = hooks_sub.add_parser("status", help="Show installed Recallkeeper hook status")
    h_stat.add_argument("--scope", choices=("project", "user"), default="project")
    h_stat.add_argument("--dir", default=None, help="Target repo directory for --scope project")
    h_stat.add_argument("--json", action="store_true", help="Print JSON output")
    h_stat.set_defaults(func=cmd_hooks)

    h_run = hooks_sub.add_parser("run", help="Run one Recallkeeper lifecycle hook event")
    h_run.add_argument("event", choices=("session-start", "pre-compact", "stop"))
    h_run.add_argument("--project", default=None, help="Project scope slug")
    h_run.add_argument("--data-dir", default=None, help="Recallkeeper data directory")
    h_run.add_argument("--bot", default="coding-agent", help="Bot id for hook read/write")
    h_run.add_argument("--cursor-dir", default=None, help="Directory for session-start bubble cursors")
    h_run.add_argument("--json", action="store_true", help="Print JSON output")
    h_run.set_defaults(func=cmd_hooks)

    pb_p = sub.add_parser(
        "playbook",
        help="Add, list, or match reusable playbooks",
    )
    pb_sub = pb_p.add_subparsers(dest="playbook_cmd", required=True)

    pb_add = pb_sub.add_parser("add", help="Create a playbook memory")
    pb_add.add_argument("--slug", required=True, help="Playbook slug")
    pb_add.add_argument("--title", required=True, help="Playbook title")
    pb_add.add_argument("--trigger", required=True, help="Trigger phrase")
    pb_add.add_argument("--step", action="append", required=True, help="Step text (repeatable)")
    pb_add.add_argument("--verification", default="", help="Verification check")
    pb_add.add_argument("--project", default=None, help="Optional project scope slug")
    pb_add.add_argument("--bot", default="system", help="Source bot id (default system)")
    pb_add.add_argument(
        "--owner-words", action="store_true",
        help="Record with owner_words provenance instead of bot_inferred",
    )
    pb_add.add_argument("--json", action="store_true", help="Print JSON output")
    pb_add.set_defaults(func=cmd_playbook)

    pb_list = pb_sub.add_parser("list", help="List visible playbooks")
    pb_list.add_argument("--project", default=None, help="Optional project scope slug")
    pb_list.add_argument("--json", action="store_true", help="Print JSON output")
    pb_list.set_defaults(func=cmd_playbook)

    pb_match = pb_sub.add_parser("match", help="Rank playbooks matching a query")
    pb_match.add_argument("query", help="Search query")
    pb_match.add_argument("--project", default=None, help="Optional project scope slug")
    pb_match.add_argument("--limit", type=int, default=5, help="Maximum matches (default 5)")
    pb_match.add_argument("--json", action="store_true", help="Print JSON output")
    pb_match.set_defaults(func=cmd_playbook)

    bp_p = sub.add_parser(
        "branch-promote",
        help="Promote branch-tagged project memories into the base project bubble",
    )
    bp_p.add_argument("--project", required=True, help="Base project scope slug")
    bp_p.add_argument("--branch", required=True, help="Branch name to promote")
    bp_p.add_argument("--bot", default="system", help="Source bot id (default system)")
    bp_p.add_argument("--dry-run", action="store_true", help="Preview promotion without writing")
    bp_p.add_argument("--json", action="store_true", help="Print JSON output")
    bp_p.set_defaults(func=cmd_branch_promote)

    dr_p = sub.add_parser(
        "dream",
        help="Run deterministic sleep-time consolidation proposals",
    )
    dr_p.add_argument("--project", default=None, help="Optional project scope slug")
    dr_p.add_argument("--max-proposals", type=int, default=20, help="Maximum proposals per run")
    dr_p.add_argument("--dry-run", action="store_true", help="Preview proposals without writing")
    dr_p.add_argument("--json", action="store_true", help="Print JSON output")
    dr_p.set_defaults(func=cmd_dream)

    gr_p = sub.add_parser(
        "graph",
        help="Inspect the entity relation graph",
    )
    gr_sub = gr_p.add_subparsers(dest="graph_cmd", required=True)
    gr_nb = gr_sub.add_parser("neighbors", help="Traverse related entity neighbors")
    gr_nb.add_argument("entity", help="Entity id or name")
    gr_nb.add_argument("--hops", type=int, default=2, help="Traversal depth (1-3, default 2)")
    gr_nb.add_argument("--as-of", default=None, help="Filter edges valid on YYYY-MM-DD")
    gr_nb.add_argument("--json", action="store_true", help="Print JSON output")
    gr_nb.set_defaults(func=cmd_graph)

    bm_p = sub.add_parser(
        "benchmark",
        help="Run deterministic Recallkeeper benchmark suite in isolated temp databases",
    )
    bm_p.add_argument("--quick", action="store_true", help="Run quick benchmark mode")
    bm_p.add_argument("--json", action="store_true", help="Print JSON report")
    bm_p.add_argument("--output", default=None, help="Optional file path to write report")
    bm_p.set_defaults(func=cmd_benchmark)

    kg_p = sub.add_parser(
        "keygen-encryption",
        help="Generate an AES-256-GCM keyring file for content encryption at rest",
    )
    kg_p.add_argument("--key-file", required=True, help="Output keyring file path")
    kg_p.add_argument("--kid", default="k1", help="Initial active key id (default k1)")
    kg_p.add_argument("--json", action="store_true", help="Print JSON output")
    kg_p.set_defaults(func=cmd_keygen_encryption)

    rk_p = sub.add_parser(
        "rotate-key",
        help="Re-encrypt stored memories with a new active encryption keyring",
    )
    rk_p.add_argument(
        "--old-key-file", default=None,
        help="Optional prior keyring file (defaults to RECALLKEEPER_ENCRYPTION_KEY_FILE)",
    )
    rk_p.add_argument("--new-key-file", required=True, help="New active keyring file path")
    rk_p.add_argument(
        "--add-key", action="store_true",
        help="Append a fresh rotated key to --new-key-file before rotating",
    )
    rk_p.add_argument("--json", action="store_true", help="Print JSON output")
    rk_p.set_defaults(func=cmd_rotate_key)

    cs_p = sub.add_parser(
        "crypto-status",
        help="Show post-quantum cryptography and CNSA 2.0 readiness",
    )
    cs_p.add_argument("--json", action="store_true", help="Print JSON output")
    cs_p.set_defaults(func=cmd_crypto_status)

    bun_p = sub.add_parser(
        "bundle",
        help="Generate signing/KEM keys or export, verify, and import signed .rkbundle archives",
    )
    bun_sub = bun_p.add_subparsers(dest="bundle_cmd", required=True)

    b_kg = bun_sub.add_parser(
        "keygen",
        help="Generate hybrid PQC/classical signing keypair, KEM keypair, and/or HMAC-SHA256 key",
    )
    b_kg.add_argument("--private", default=None, help="Signing private key output path")
    b_kg.add_argument("--public", default=None, help="Signing public key output path")
    b_kg.add_argument(
        "--algorithm",
        choices=("hybrid-mldsa87-ed25519", "mldsa87", "ed25519"),
        default="hybrid-mldsa87-ed25519",
        help="Signing algorithm (default hybrid-mldsa87-ed25519)",
    )
    b_kg.add_argument("--kem-private", default=None, help="KEM private key output path")
    b_kg.add_argument("--kem-public", default=None, help="KEM public key output path")
    b_kg.add_argument(
        "--kem-algorithm",
        choices=("hybrid-mlkem1024-x25519", "mlkem1024"),
        default="hybrid-mlkem1024-x25519",
        help="KEM encryption algorithm (default hybrid-mlkem1024-x25519)",
    )
    b_kg.add_argument("--hmac", default=None, help="Optional HMAC-SHA256 key output path")
    b_kg.add_argument("--json", action="store_true", help="Print JSON output")
    b_kg.set_defaults(func=cmd_bundle)

    b_exp = bun_sub.add_parser("export", help="Export a signed .rkbundle archive")
    b_exp.add_argument("--out", required=True, help="Output .rkbundle path")
    b_exp.add_argument("--signing-key", required=True, help="Signing private key or HMAC key")
    b_exp.add_argument(
        "--encrypt-to", default=None,
        help="Optional recipient KEM public key path to encrypt bundle payload",
    )
    b_exp.add_argument("--project", default=None, help="Optional project scope slug")
    b_exp.add_argument(
        "--include-superseded", action="store_true",
        help="Include superseded memory versions",
    )
    b_exp.add_argument("--json", action="store_true", help="Print JSON output")
    b_exp.set_defaults(func=cmd_bundle)

    b_ver = bun_sub.add_parser("verify", help="Verify signature and hashes of a .rkbundle archive")
    b_ver.add_argument("--bundle", required=True, help="Path to .rkbundle archive")
    b_ver.add_argument("--verify-key", required=True, help="Signing public key or HMAC key")
    b_ver.add_argument(
        "--decrypt-key", default=None,
        help="Optional recipient KEM private key path to decrypt and verify records",
    )
    b_ver.add_argument("--json", action="store_true", help="Print JSON output")
    b_ver.set_defaults(func=cmd_bundle)

    b_imp = bun_sub.add_parser("import", help="Verify and import a signed .rkbundle archive")
    b_imp.add_argument("--bundle", required=True, help="Path to .rkbundle archive")
    b_imp.add_argument("--verify-key", required=True, help="Signing public key or HMAC key")
    b_imp.add_argument(
        "--decrypt-key", default=None,
        help="Recipient KEM private key path for encrypted bundles",
    )
    b_imp.add_argument(
        "--trust-owner-words", action="store_true",
        help="Preserve owner_words provenance (default downgrades to imported)",
    )
    b_imp.add_argument("--json", action="store_true", help="Print JSON output")
    b_imp.set_defaults(func=cmd_bundle)

    revoke = sub.add_parser("token-revoke", help="Move a client token and policy aside")
    revoke.add_argument("name")
    revoke.set_defaults(func=cmd_token_revoke)

    show = sub.add_parser("token-show", help="Print bearer token (admin)")
    show.set_defaults(func=cmd_token_show)

    oauth_list = sub.add_parser("oauth-list", help="List OAuth grants (no tokens are printed)")
    oauth_list.set_defaults(func=cmd_oauth_list)

    oauth_revoke = sub.add_parser(
        "oauth-revoke",
        help="Revoke one OAuth grant, or every active grant bound to a bot client",
    )
    oauth_revoke.add_argument("target", help="A grant id or a bot client id")
    oauth_revoke.set_defaults(func=cmd_oauth_revoke)

    mig = sub.add_parser(
        "migrate",
        help="Show or change the database schema version (apply, status, rollback)",
        description=(
            "Every other command stops with exit 2 when the database schema does not match "
            "this code. recallkeeper migrate --status lists applied, pending and unknown "
            "versions. recallkeeper migrate applies pending migrations (a pre-migration backup "
            "is written first). recallkeeper migrate --rollback N --yes rolls back one version "
            "at a time down to N, with a pre-rollback backup for each. Apply and rollback "
            "refuse (exit 2) while the service answers on its port, unless --force."
        ),
    )
    mig.add_argument("--status", action="store_true", help="Print applied, pending and unknown versions")
    mig.add_argument("--rollback", type=int, metavar="N", default=None, help="Roll back down to version N")
    mig.add_argument("--yes", action="store_true", help="Confirm a rollback")
    mig.add_argument("--force", action="store_true", help="Skip the running-service check")
    mig.add_argument(
        "--new-database", action="store_true",
        help="Create a new empty database even though this folder was used before (the file is missing)",
    )
    mig.set_defaults(func=cmd_migrate)

    args = parser.parse_args()
    cli_settings = load_settings()
    if args.command in DB_COMMANDS:
        from recallkeeper_mcp.dbguard import check_database

        guard_path = _sqlite_guard_path(cli_settings)
        if guard_path is not None:
            try:
                check_database(guard_path)
            except MissingDatabaseError as exc:
                print(f"recallkeeper: {exc}", file=sys.stderr)
                raise SystemExit(2) from None
    if args.command not in GATE_EXEMPT and _is_sqlite_settings(cli_settings):
        code = _schema_gate(cli_settings)
        if code is not None:
            raise SystemExit(code)
    try:
        raise SystemExit(args.func(args))
    except SchemaVersionError as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        raise SystemExit(2)
    except MissingDatabaseError as exc:
        print(f"recallkeeper: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
