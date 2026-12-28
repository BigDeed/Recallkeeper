"""Tests for `recallkeeper restore` (src/recallkeeper_mcp/restore.py).

Temp data dirs only. Backups come from the real scripts/backup.sh. Every test sets
RECALLKEEPER_PORT to a free port, so nothing here touches the live service port.
"""
from __future__ import annotations

import errno
import hashlib
import os
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from recallkeeper_mcp import cli as cli_mod
from recallkeeper_mcp import dblock
from recallkeeper_mcp import restore as restore_mod
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.migrations import MIGRATIONS
from recallkeeper_mcp.store import MemoryStore

BACKUP = Path(__file__).resolve().parent.parent / "scripts" / "backup.sh"
PREFIX = "restore-test-row"
MAX_V = max(m[0] for m in MIGRATIONS)
OLDER = {"a1", "a2", "b1"}
NEWER = OLDER | {"c1", "c2"}
LIVE = NEWER | {"d1"}


# ---------------------------------------------------------------- helpers


def _emb() -> EmbeddingService:
    return EmbeddingService(model_name="disabled", enabled=False, _model=None)


def _add_rows(db: Path, labels: list[str]) -> None:
    store = MemoryStore(db, _emb())
    try:
        for label in labels:
            store.remember(f"{PREFIX} {label}", "fact", "claude-code")
    finally:
        store.close()


def _crash_write(db: Path, label: str) -> None:
    """Write one row from a process that dies without closing, so the row stays in the -wal."""
    code = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "from recallkeeper_mcp.embeddings import EmbeddingService\n"
        "from recallkeeper_mcp.store import MemoryStore\n"
        "s = MemoryStore(Path(sys.argv[1]), EmbeddingService(model_name='d', enabled=False, _model=None))\n"
        f"s.remember('{PREFIX} {label}', 'fact', 'claude-code')\n"
        "os._exit(0)\n"
    )
    subprocess.run([sys.executable, "-c", code, str(db)], check=True, timeout=120)
    assert Path(str(db) + "-wal").stat().st_size > 0


def _ro(path: Path, *, immutable: bool | None = None) -> sqlite3.Connection:
    if immutable is None:
        immutable = not Path(str(path) + "-wal").exists()
    uri = path.resolve().as_uri() + "?mode=ro" + ("&immutable=1" if immutable else "")
    return sqlite3.connect(uri, uri=True)


def _labels(path: Path, *, immutable: bool | None = None) -> set[str]:
    con = _ro(path, immutable=immutable)
    try:
        return {r[0].removeprefix(PREFIX + " ") for r in con.execute("SELECT content FROM memories")}
    finally:
        con.close()


def _integrity(path: Path) -> list:
    con = _ro(path)
    try:
        return con.execute("PRAGMA integrity_check").fetchall()
    finally:
        con.close()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(root: Path) -> dict[str, str]:
    """Hash of every file and the set of dirs. Skips the restore lock file (created by
    try_exclusive like by every MemoryStore, it holds no data) and -shm files (readers
    update the shared-memory index; it holds no data either)."""
    snap = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_dir():
            snap[rel] = "<dir>"
        elif not p.name.endswith((".lock", "-shm")):
            snap[rel] = _sha(p)
    return snap


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _backups(data: Path) -> list[Path]:
    """Backups written by backup.sh, oldest first."""
    return sorted((data / "backups").glob("recallkeeper-*.db"))


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def run_cli(monkeypatch, capsys, *args) -> tuple[int, str]:
    monkeypatch.setattr(sys, "argv", ["recallkeeper", "restore", *[str(a) for a in args]])
    with pytest.raises(SystemExit) as exc:
        cli_mod.main()
    cap = capsys.readouterr()
    output = cap.out + cap.err
    assert PREFIX not in output, "restore output must never hold memory content"
    return exc.value.code, output


# ---------------------------------------------------------------- fixtures


def _write_clean_backup(src: Path, dest: Path) -> None:
    src_con = sqlite3.connect(str(src))
    dst_con = sqlite3.connect(str(dest))
    try:
        src_con.backup(dst_con)
        dst_con.execute("PRAGMA journal_mode=DELETE")
        dst_con.commit()
    finally:
        dst_con.close()
        src_con.close()


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    """A data dir built once: rows, three backup runs with KEEP=2, rows in between."""
    root = tmp_path_factory.mktemp("restore-template")
    data = root / "data"
    data.mkdir(mode=0o700)
    db = data / "recallkeeper.db"
    if os.name == "nt":
        # scripts/backup.sh is POSIX-only; build the same DELETE-mode backups via SQLite.
        backups = data / "backups"
        backups.mkdir()
        _add_rows(db, ["a1", "a2"])
        _write_clean_backup(db, backups / "recallkeeper-20260101T000000Z.db")
        _add_rows(db, ["b1"])
        _write_clean_backup(db, backups / "recallkeeper-20260101T000001Z.db")
        _add_rows(db, ["c1", "c2"])
        _write_clean_backup(db, backups / "recallkeeper-20260101T000002Z.db")
        (backups / "recallkeeper-20260101T000000Z.db").unlink()
        _add_rows(db, ["d1"])
        return data
    home = root / "home"
    home.mkdir()
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "LC_ALL": "C",
        "RECALLKEEPER_DATA_DIR": str(data),
        "RECALLKEEPER_BACKUP_KEEP": "2",
        "RECALLKEEPER_SITE_ENV": str(home / "env"),
        "RECALLKEEPER_UNIT_DIR": str(home / "units"),
    }
    _add_rows(db, ["a1", "a2"])
    for i, batch in enumerate((["b1"], ["c1", "c2"], ["d1"])):
        if i:
            time.sleep(1.1)  # backup.sh refuses two runs in the same second
        r = subprocess.run(["bash", str(BACKUP)], env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        _add_rows(db, batch)
    assert not Path(str(db) + "-wal").exists()
    return data


@pytest.fixture
def site(template: Path, tmp_data: Path, monkeypatch) -> Path:
    """This test's own data dir (RECALLKEEPER_DATA_DIR), filled from the template."""
    shutil.copy2(template / "recallkeeper.db", tmp_data / "recallkeeper.db")
    shutil.copytree(template / "backups", tmp_data / "backups")
    monkeypatch.setenv("RECALLKEEPER_HOST", "127.0.0.1")
    monkeypatch.setenv("RECALLKEEPER_PORT", str(_free_port()))
    return tmp_data


# ---------------------------------------------------------------- backups and listing


def test_backup_runs_rotate_to_two_private_clean_files(site):
    files = _backups(site)
    assert len(files) == 2
    for f in files:
        if os.name != "nt":
            assert _mode(f) == 0o600
        assert f.read_bytes()[18] == 1, "backup.sh writes journal_mode=DELETE files"
        assert not Path(str(f) + "-wal").exists()
    assert _labels(files[0]) == OLDER
    assert _labels(files[1]) == NEWER
    assert _labels(site / "recallkeeper.db") == LIVE


def test_list_newest_first_with_schema_versions(site, monkeypatch, capsys):
    older, newer = _backups(site)
    shutil.copy2(older, site / "backups" / "pre-migration-20250101T000000Z-v6.db")
    (site / "backups" / "unrelated.db").write_bytes(b"x")
    code, out = run_cli(monkeypatch, capsys, "--list")
    assert code == 0
    lines = [ln for ln in out.splitlines() if ln.endswith(f"v{MAX_V}")]
    names = [ln.split()[0] for ln in lines]
    assert names == [newer.name, older.name, "pre-migration-20250101T000000Z-v6.db"]
    assert "unrelated.db" not in out
    assert f"up to v{MAX_V}" in out


def test_list_includes_a_legacy_named_backup(site, monkeypatch, capsys):
    newer = _backups(site)[-1]
    legacy = site / "backups" / "neuralink-20200101T000000Z.db"
    shutil.copy2(newer, legacy)
    code, out = run_cli(monkeypatch, capsys, "--list")
    assert code == 0
    assert legacy.name in out
    assert "unrelated" not in out


def test_list_other_dir_marks_unclean_and_too_new(site, tmp_path, monkeypatch, capsys):
    off = tmp_path / "offsite" / "db"
    off.mkdir(parents=True)
    _older, newer = _backups(site)
    shutil.copy2(newer, off / newer.name)
    unclean = off / "recallkeeper-20200101T000000Z.db"
    shutil.copy2(newer, unclean)
    Path(str(unclean) + "-wal").write_bytes(b"\0" * 64)
    future = off / "pre-restore-20200202T000000Z.db"
    shutil.copy2(newer, future)
    con = sqlite3.connect(future)
    con.execute("INSERT INTO schema_migrations VALUES (?, 'future', 'x')", (MAX_V + 1,))
    con.commit()
    con.close()
    before = _snapshot(off)
    code, out = run_cli(monkeypatch, capsys, "--list", "--dir", off)
    assert code == 0
    assert _snapshot(off) == before, "--list must not write next to the files it reads"
    by_name = {ln.split()[0]: ln for ln in out.splitlines() if ln.startswith(("recallkeeper-", "pre-"))}
    assert by_name[newer.name].endswith(f"v{MAX_V}")
    assert "unclean copy" in by_name[unclean.name]
    assert "too new" in by_name[future.name]


def test_list_usage_errors(site, tmp_path, monkeypatch, capsys):
    newest = _backups(site)[-1]
    assert run_cli(monkeypatch, capsys, "--list", "--dir", tmp_path / "missing")[0] == 2
    assert run_cli(monkeypatch, capsys, "--list", newest)[0] == 2
    assert run_cli(monkeypatch, capsys, "--list", "--yes")[0] == 2
    assert run_cli(monkeypatch, capsys, newest, "--dir", tmp_path)[0] == 2
    assert run_cli(monkeypatch, capsys)[0] == 2


def test_cli_entry_point_lists_backups(site):
    env = dict(os.environ)
    r = subprocess.run(
        [sys.executable, "-m", "recallkeeper_mcp.cli", "restore", "--list"],
        env=env, capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert _backups(site)[-1].name in r.stdout


# ---------------------------------------------------------------- dry run


def test_dry_run_changes_nothing(site, monkeypatch, capsys):
    newest = _backups(site)[-1]
    db = site / "recallkeeper.db"
    before = _snapshot(site)
    db_hash = _sha(db)
    code, out = run_cli(monkeypatch, capsys, newest)
    assert code == 0
    assert "DRY RUN" in out
    assert "backup:  schema version %d, 5 active memories, 5 total memories" % MAX_V in out
    assert "current: schema version %d, 6 active memories, 6 total memories" % MAX_V in out
    assert "active -1, total -1" in out
    assert "port is free" in out
    assert _sha(db) == db_hash
    assert _snapshot(site) == before
    assert not list(site.glob("restore-staging-*"))
    assert not list(site.glob("pre-restore-*"))
    assert not list((site / "backups").glob("pre-restore-*"))
    assert not Path(str(db) + "-wal").exists() and not Path(str(db) + "-shm").exists()


def test_dry_run_reports_that_yes_would_be_refused(site, monkeypatch, capsys):
    store = MemoryStore(site / "recallkeeper.db", _emb())
    try:
        code, out = run_cli(monkeypatch, capsys, _backups(site)[-1])
    finally:
        store.close()
    assert code == 0
    assert "--yes would be refused now" in out


# ---------------------------------------------------------------- restore


def test_restore_newest_backup(site, monkeypatch, capsys):
    db = site / "recallkeeper.db"
    wal, shm = Path(str(db) + "-wal"), Path(str(db) + "-shm")
    _crash_write(db, "wal-only")
    assert "wal-only" not in _labels(db, immutable=True), "row must live only in the -wal"
    assert "wal-only" in _labels(db, immutable=False)
    db_hash, wal_hash = _sha(db), _sha(wal)
    newest = _backups(site)[-1]

    code, out = run_cli(monkeypatch, capsys, newest, "--yes")
    assert code == 0, out
    assert f"Restored {db}" in out

    # The old -wal is gone from the live path, so it cannot be replayed onto the backup.
    assert not wal.exists() and not shm.exists()
    assert _labels(db) == NEWER
    assert _integrity(db) == [("ok",)]
    if os.name != "nt":
        assert _mode(db) == 0o600

    asides = list(site.glob("pre-restore-*"))
    assert len(asides) == 1 and asides[0].is_dir()
    aside = asides[0]
    if os.name != "nt":
        assert _mode(aside) == 0o700
    assert sorted(p.name for p in aside.iterdir()) == ["recallkeeper.db", "recallkeeper.db-shm", "recallkeeper.db-wal"]
    assert _sha(aside / "recallkeeper.db") == db_hash
    assert _sha(aside / "recallkeeper.db-wal") == wal_hash

    copies = list((site / "backups").glob("pre-restore-*.db"))
    assert len(copies) == 1
    assert copies[0].name == aside.name + ".db"
    if os.name != "nt":
        assert _mode(copies[0]) == 0o600
    assert copies[0].read_bytes()[18] == 1, "pre-restore copy is a clean DELETE-mode file"
    assert _labels(copies[0]) == LIVE | {"wal-only"}, "the copy includes writes that were in the -wal"
    assert not list(site.glob("restore-staging-*"))

    # Lock released, and the service code opens the restored file normally.
    lock = dblock.try_exclusive(db)
    assert lock is not None
    lock.release()
    store = MemoryStore(db, _emb(), busy_timeout_ms=1000)
    try:
        assert store._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == len(NEWER)
    finally:
        store.close()

    # The pre-restore copy shows up in the listing for an undo.
    code, out = run_cli(monkeypatch, capsys, "--list")
    assert code == 0 and copies[0].name in out


def test_restore_into_data_dir_without_database(site, monkeypatch, capsys):
    db = site / "recallkeeper.db"
    db.unlink()  # test-owned temp file: simulates a fresh machine
    code, out = run_cli(monkeypatch, capsys, _backups(site)[0], "--yes")
    assert code == 0, out
    assert _labels(db) == OLDER
    assert "no previous database file" in out
    assert not list(site.glob("pre-restore-*"))
    assert not list((site / "backups").glob("pre-restore-*"))


# ---------------------------------------------------------------- refusals


def test_refused_while_store_open(site, monkeypatch, capsys):
    db = site / "recallkeeper.db"
    store = MemoryStore(db, _emb())
    try:
        before = _snapshot(site)
        code, out = run_cli(monkeypatch, capsys, _backups(site)[-1], "--yes")
        assert code == 2
        assert "another process has" in out
        assert _snapshot(site) == before
        assert not list(site.glob("restore-staging-*"))
    finally:
        store.close()


def test_refused_while_port_listening(site, monkeypatch, capsys):
    srv = socket.socket()
    try:
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        monkeypatch.setenv("RECALLKEEPER_PORT", str(srv.getsockname()[1]))
        before = _snapshot(site)
        code, out = run_cli(monkeypatch, capsys, _backups(site)[-1], "--yes")
    finally:
        srv.close()
    assert code == 2
    assert "listening on the configured port" in out
    assert "127.0.0.1" not in out
    assert _snapshot(site) == before
    lock = dblock.try_exclusive(site / "recallkeeper.db")
    assert lock is not None, "the exclusive lock is released after a refusal"
    lock.release()


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_refused_unclean_copy(site, tmp_path, monkeypatch, capsys, suffix):
    off = tmp_path / "off"
    off.mkdir()
    copy = off / "recallkeeper-20200101T000000Z.db"
    shutil.copy2(_backups(site)[-1], copy)
    side = Path(str(copy) + suffix)
    side.write_bytes(b"\0" * 64)
    before, off_before = _snapshot(site), _snapshot(off)
    for args in ((copy, "--yes"), (copy,)):
        code, out = run_cli(monkeypatch, capsys, *args)
        assert code == 2
        assert f"sibling {side.name}" in out
    assert _snapshot(site) == before
    assert _snapshot(off) == off_before


def test_refused_when_file_is_live_db(site, tmp_path, monkeypatch, capsys):
    db = site / "recallkeeper.db"
    link = tmp_path / "link.db"
    try:
        link.symlink_to(db)
    except OSError:
        pytest.skip("symlinks unavailable on this system")
    before = _snapshot(site)
    for args in ((db, "--yes"), (link, "--yes"), (db,)):
        code, out = run_cli(monkeypatch, capsys, *args)
        assert code == 2
        assert "is the live database" in out
    assert _snapshot(site) == before


# ---------------------------------------------------------------- bad backups


@pytest.mark.parametrize("kind", ["garbage", "truncated", "missing", "no_memories_table"])
def test_bad_backup_exits_1_and_leaves_live_db(site, tmp_path, monkeypatch, capsys, kind):
    bad = tmp_path / f"recallkeeper-{kind}.db"
    if kind == "garbage":
        bad.write_bytes(os.urandom(64 * 1024))
    elif kind == "truncated":
        data = _backups(site)[-1].read_bytes()
        bad.write_bytes(data[: len(data) // 2])
    elif kind == "no_memories_table":
        con = sqlite3.connect(bad)
        con.execute("CREATE TABLE t (x)")
        con.commit()
        con.close()
    before = _snapshot(site)
    for args in ((bad,), (bad, "--yes")):
        code, out = run_cli(monkeypatch, capsys, *args)
        assert code == 1, out
        assert "Bad backup" in out
    if kind == "no_memories_table":
        assert "no memories table" in out
    assert _snapshot(site) == before
    assert not list(site.glob("restore-staging-*"))


def test_schema_newer_than_code_is_refused(site, tmp_path, monkeypatch, capsys):
    future = tmp_path / "recallkeeper-20300101T000000Z.db"
    shutil.copy2(_backups(site)[-1], future)
    con = sqlite3.connect(future)
    con.execute("INSERT INTO schema_migrations VALUES (?, 'future', 'x')", (MAX_V + 1,))
    con.commit()
    con.close()
    before = _snapshot(site)
    for args in ((future,), (future, "--yes")):
        code, out = run_cli(monkeypatch, capsys, *args)
        assert code == 1
        assert f"v{MAX_V + 1} is newer than this code knows (v{MAX_V})" in out
    assert _snapshot(site) == before


# ---------------------------------------------------------------- rollback


def _assert_rolled_back(site: Path, before: dict[str, str], out: str) -> None:
    assert "Rolled back" in out
    assert "Manual recovery: none needed" in out
    after = _snapshot(site)
    new = {k for k in after if k not in before}
    assert all(k.startswith("backups/pre-restore-") for k in new), new
    assert {k: after[k] for k in before} == before
    assert Path(str(site / "recallkeeper.db") + "-shm").exists()
    assert not list(site.glob("pre-restore-*")), "the empty aside dir is removed"
    assert not list(site.glob("restore-staging-*"))
    assert _labels(site / "recallkeeper.db") == LIVE | {"wal-only"}


def test_failure_on_replace_moves_originals_back(site, monkeypatch, capsys):
    db = site / "recallkeeper.db"
    _crash_write(db, "wal-only")
    before = _snapshot(site)

    def boom(*_a, **_k):
        raise OSError(errno.EIO, "injected failure")

    monkeypatch.setattr(os, "replace", boom)
    code, out = run_cli(monkeypatch, capsys, _backups(site)[-1], "--yes")
    monkeypatch.undo()
    assert code == 1
    assert "injected failure" in out
    _assert_rolled_back(site, before, out)


def test_failure_after_replace_moves_originals_back(site, monkeypatch, capsys):
    db = site / "recallkeeper.db"
    _crash_write(db, "wal-only")
    before = _snapshot(site)

    def bad_verify(*_a, **_k):
        raise restore_mod.BadBackupError("injected check failure")

    monkeypatch.setattr(restore_mod, "_verify_installed", bad_verify)
    code, out = run_cli(monkeypatch, capsys, _backups(site)[-1], "--yes")
    assert code == 1
    assert "injected check failure" in out
    _assert_rolled_back(site, before, out)


def test_rollback_prints_manual_steps_when_it_cannot_finish(site, monkeypatch, capsys):
    db = site / "recallkeeper.db"
    real_rename = os.rename

    def bad_verify(*_a, **_k):
        raise restore_mod.BadBackupError("injected check failure")

    def rename(src, dst, *a, **k):
        # Refuse only the rollback step that moves the restored file away from the live path.
        if Path(src) == db and Path(dst).name.startswith("restore-staging-"):
            raise OSError(errno.EACCES, "injected rename failure")
        return real_rename(src, dst, *a, **k)

    monkeypatch.setattr(restore_mod, "_verify_installed", bad_verify)
    monkeypatch.setattr(os, "rename", rename)
    code, out = run_cli(monkeypatch, capsys, _backups(site)[-1], "--yes")
    monkeypatch.undo()
    assert code == 1
    assert "AUTOMATIC ROLLBACK DID NOT FINISH" in out
    aside = next(site.glob("pre-restore-*"))
    q = restore_mod._q
    assert f"mv -- {q(db)} " in out and "restore-failed-" in out
    assert f"mv -- {q(aside / 'recallkeeper.db')} {q(db)}" in out
    assert (aside / "recallkeeper.db").exists(), "originals stay aside, never deleted"
    assert _labels(aside / "recallkeeper.db") == LIVE


def test_backup_waits_for_restore_lock_and_copies_pre_restore(tmp_path: Path) -> None:
    """backup.sh takes the shared DB lock (so it cannot read during a restore swap) and
    copies pre-restore-*.db files off-device next to the pre-migration copies."""
    import os as _os
    import sqlite3 as _sqlite3
    import subprocess as _sp

    from recallkeeper_mcp import dblock

    if not _os.path.ismount("/dev/shm"):
        pytest.skip("/dev/shm is not a mountpoint")
    data = tmp_path / "bdata"
    (data / "backups").mkdir(parents=True)
    db = data / "recallkeeper.db"
    con = _sqlite3.connect(db)
    con.execute("CREATE TABLE memories (id TEXT)")
    con.commit()
    con.close()
    (data / "backups" / "pre-restore-20260101T000000Z.db").write_bytes(db.read_bytes())
    script = Path(__file__).resolve().parents[1] / "scripts" / "backup.sh"
    env = {**_os.environ, "RECALLKEEPER_DATA_DIR": str(data), "HOME": str(tmp_path)}
    # The copy does not sit next to ops_env.py, so point that one call at the real helper.
    copied = script.read_text().replace("-w 60", "-w 1").replace(
        '"${SCRIPT_DIR}/ops_env.py"', f'"{script.parent / "ops_env.py"}"',
    )
    (tmp_path / "b.sh").write_text(copied)

    lock = dblock.try_exclusive(db)
    assert lock is not None
    try:
        held = _sp.run(
            ["bash", str(tmp_path / "b.sh")],
            env=env, capture_output=True, text=True, timeout=60,
        )
    finally:
        lock.release()
    assert held.returncode == 1
    assert "shared database lock" in held.stdout
    assert not list((data / "backups").glob("recallkeeper-*.db"))

    off = Path("/dev/shm") / f"nl-test-restore-{_os.getpid()}"
    off.mkdir(mode=0o700)
    try:
        (off / ".recallkeeper-backup-target").touch()
        env2 = {
            **env,
            "RECALLKEEPER_OFFSITE_DIR": str(off),
            "RECALLKEEPER_OFFSITE_MOUNT": "/dev/shm",
            "RECALLKEEPER_BACKUP_SKIP_DEVICE_CHECK": "1",
            "RECALLKEEPER_REPO_DIR": str(tmp_path / "norepo"),
        }
        ok = _sp.run(["bash", str(script)], env=env2, capture_output=True, text=True, timeout=120)
        assert ok.returncode in (0, 4), ok.stdout + ok.stderr  # 4: no git repo to bundle
        assert (off / "pre-migration" / "pre-restore-20260101T000000Z.db").is_file()
    finally:
        import shutil as _sh

        _sh.rmtree(off, ignore_errors=True)
