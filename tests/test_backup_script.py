"""Tests for scripts/backup.sh and scripts/notify.sh. Temp dirs only."""
from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX bash script test")

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
BACKUP = SCRIPTS / "backup.sh"
NOTIFY = SCRIPTS / "notify.sh"


def make_db(path: Path, rows: int = 5) -> None:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
    con.executemany("INSERT INTO t (v) VALUES (?)", [("x" * 200,)] * rows)
    con.commit()
    con.close()



def _real_db(path: Path) -> None:
    """A real migrated database, for tests about rows rather than files."""
    from recallkeeper_mcp.embeddings import EmbeddingService
    from recallkeeper_mcp.store import MemoryStore

    store = MemoryStore(path, EmbeddingService(model_name="off", enabled=False, _model=None))
    store.remember("A durable fact", "fact", "juno")
    store.close()


def run(script, env_extra, args=(), home=None):
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "LC_ALL": "C"}
    env.update(env_extra)
    return subprocess.run(
        ["bash", str(script), *args], env=env, capture_output=True, text=True, timeout=120
    )


@pytest.fixture
def site(tmp_path):
    data = tmp_path / "nldata"
    data.mkdir()
    make_db(data / "recallkeeper.db")
    home = tmp_path / "nlhome"
    home.mkdir()
    env = {
        "RECALLKEEPER_DATA_DIR": str(data),
        "RECALLKEEPER_SITE_ENV": str(home / "env"),
        "RECALLKEEPER_UNIT_DIR": str(home / "units"),
    }
    return tmp_path, data, home, env


def git_repo(path: Path) -> None:
    path.mkdir()
    g = lambda *a: subprocess.run(  # noqa: E731
        ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@t", *a],
        check=True, capture_output=True,
    )
    g("init", "-q")
    (path / "a.txt").write_text("hi")
    g("add", ".")
    g("commit", "-q", "-m", "init")


def test_local_backup_only_when_no_offsite(site):
    _, data, home, env = site
    r = run(BACKUP, env, home=home)
    assert r.returncode == 0, r.stderr
    files = list((data / "backups").glob("recallkeeper-*.db"))
    assert len(files) == 1
    assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
    assert "Backup written" in (data / "backup.log").read_text()


def test_plain_directory_is_not_a_mount(site):
    tmp, data, home, env = site
    off = tmp / "mnt" / "bk"
    off.mkdir(parents=True)
    (off / ".recallkeeper-backup-target").write_text("")
    env.update(RECALLKEEPER_OFFSITE_DIR=str(off), RECALLKEEPER_OFFSITE_MOUNT=str(tmp / "mnt"),
               RECALLKEEPER_BACKUP_SKIP_DEVICE_CHECK="1")
    r = run(BACKUP, env, home=home)
    assert r.returncode == 3
    assert "not a mountpoint" in r.stdout
    assert list(off.iterdir()) == [off / ".recallkeeper-backup-target"]
    assert len(list((data / "backups").glob("recallkeeper-*.db"))) == 1


@pytest.mark.skipif(not os.path.ismount("/dev/shm"), reason="/dev/shm is not a mountpoint")
def test_missing_marker_and_missing_dir(site):
    _, data, home, env = site
    off = Path("/dev/shm") / f"nl-test-{uuid.uuid4().hex}"
    off.mkdir()
    try:
        env.update(RECALLKEEPER_OFFSITE_DIR=str(off), RECALLKEEPER_OFFSITE_MOUNT="/dev/shm")
        r = run(BACKUP, env, home=home)
        assert r.returncode == 3
        assert "marker" in r.stdout
        assert list(off.iterdir()) == []
        assert len(list((data / "backups").glob("recallkeeper-*.db"))) == 1
        missing = off / "nope"
        env["RECALLKEEPER_OFFSITE_DIR"] = str(missing)
        time.sleep(1.1)
        r = run(BACKUP, env, home=home)
        assert r.returncode == 3
        assert not missing.exists()
    finally:
        shutil.rmtree(off, ignore_errors=True)


@pytest.mark.skipif(not os.path.ismount("/dev/shm"), reason="/dev/shm is not a mountpoint")
def test_offsite_full_flow(site):
    tmp, data, home, env = site
    off = Path("/dev/shm") / f"nl-test-{uuid.uuid4().hex}"
    off.mkdir()
    try:
        (off / ".recallkeeper-backup-target").write_text("")
        (data / "token").write_text("SECRET-PRIMARY-TOKEN")
        (data / "token.policy.json").write_text("{}")
        (data / "tokens").mkdir()
        (data / "tokens" / "bot1").write_text("SECRET-BOT-TOKEN")
        (data / "tokens" / "bot1.policy.json").write_text("{}")
        (home / "env").write_text("RECALLKEEPER_PORT=1\n")
        (home / "units").mkdir()
        (home / "units" / "recallkeeper-mcp.service").write_text("[Service]\n")
        (data / "backups").mkdir()
        (data / "backups" / "pre-migration-1.db").write_text("ORIGINAL")
        repo = tmp / "repo"
        git_repo(repo)
        env.update(RECALLKEEPER_OFFSITE_DIR=str(off), RECALLKEEPER_OFFSITE_MOUNT="/dev/shm",
                   RECALLKEEPER_BACKUP_SKIP_DEVICE_CHECK="1", RECALLKEEPER_OFFSITE_KEEP="2",
                   RECALLKEEPER_REPO_DIR=str(repo))
        for _ in range(3):
            r = run(BACKUP, env, home=home)
            assert r.returncode == 0, r.stdout + r.stderr
            time.sleep(1.1)
            (data / "backups" / "pre-migration-1.db").write_text("CHANGED")
        dbs = sorted((off / "db").glob("recallkeeper-*.db"))
        assert len(dbs) == 2
        assert stat.S_IMODE(dbs[0].stat().st_mode) == 0o600
        con = sqlite3.connect(dbs[0])
        assert con.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        con.close()
        assert not list((off / "db").glob(".tmp-*"))
        assert (off / "pre-migration" / "pre-migration-1.db").read_text() == "ORIGINAL"
        snaps = sorted((off / "config").iterdir())
        assert len(snaps) == 3
        names = {p.relative_to(snaps[-1]).as_posix() for p in snaps[-1].rglob("*") if p.is_file()}
        assert names == {"token.policy.json", "tokens/bot1.policy.json", "env",
                         "units/recallkeeper-mcp.service"}
        for p in off.rglob("*"):
            if p.name == ".recallkeeper-backup-target":
                continue
            mode = stat.S_IMODE(p.stat().st_mode)
            assert mode == (0o700 if p.is_dir() else 0o600), p
            if p.is_file():
                assert b"SECRET" not in p.read_bytes()
        bundles = list((off / "repo").glob("*.bundle"))
        assert len(bundles) == 3
        v = subprocess.run(["git", "-C", str(repo), "bundle", "verify", str(bundles[0])],
                           capture_output=True, text=True)
        assert v.returncode == 0
    finally:
        shutil.rmtree(off, ignore_errors=True)


@pytest.mark.skipif(not os.path.ismount("/dev/shm"), reason="/dev/shm is not a mountpoint")
def test_bundle_failure_exits_4_keeps_db(site):
    tmp, data, home, env = site
    off = Path("/dev/shm") / f"nl-test-{uuid.uuid4().hex}"
    off.mkdir()
    try:
        (off / ".recallkeeper-backup-target").write_text("")
        notrepo = tmp / "notrepo"
        notrepo.mkdir()
        env.update(RECALLKEEPER_OFFSITE_DIR=str(off), RECALLKEEPER_OFFSITE_MOUNT="/dev/shm",
                   RECALLKEEPER_BACKUP_SKIP_DEVICE_CHECK="1", RECALLKEEPER_REPO_DIR=str(notrepo),
                   GIT_CEILING_DIRECTORIES=str(tmp))
        r = run(BACKUP, env, home=home)
        assert r.returncode == 4, r.stdout
        assert len(list((off / "db").glob("recallkeeper-*.db"))) == 1
    finally:
        shutil.rmtree(off, ignore_errors=True)


def test_corrupt_source_exits_1_and_keeps_old_backups(site):
    _, data, home, env = site
    db = data / "recallkeeper.db"
    db.unlink()
    make_db(db, rows=400)
    bdir = data / "backups"
    bdir.mkdir()
    old = bdir / "recallkeeper-20200101T000000Z.db"
    old.write_bytes(b"old")
    env["RECALLKEEPER_BACKUP_KEEP"] = "1"
    raw = bytearray(db.read_bytes())
    for i in range(8192, 4096 * 6):
        raw[i] = 0xAB
    db.write_bytes(bytes(raw))
    r = run(BACKUP, env, home=home)
    assert r.returncode == 1, r.stdout
    assert old.exists()
    assert not [p for p in bdir.glob("recallkeeper-*.db") if p != old]


def _stub_bin(tmp: Path) -> Path:
    b = tmp / "bin"
    b.mkdir()
    (b / "logger").write_text('#!/bin/sh\necho "$@" >> "$STUB_LOG"\n')
    (b / "journalctl").write_text("#!/bin/sh\necho journal-line\n")
    for p in b.iterdir():
        p.chmod(0o755)
    return b


def test_notify_dedupe_and_alert_cmd_no_shell(tmp_path):
    data = tmp_path / "nldata"
    data.mkdir()
    b = _stub_bin(tmp_path)
    got = tmp_path / "got.txt"
    alert = b / "alert"
    alert.write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a" >> "$GOT"; done\n')
    alert.chmod(0o755)
    env = {"RECALLKEEPER_DATA_DIR": str(data), "PATH": f"{b}:{os.environ['PATH']}",
           "STUB_LOG": str(tmp_path / "logger.txt"), "GOT": str(got),
           "RECALLKEEPER_ALERT_CMD": str(alert)}
    r = run(NOTIFY, env, args=["recallkeeper-mcp.service"], home=tmp_path)
    assert r.returncode == 0, r.stderr
    lines = (data / "alerts.log").read_text().splitlines()
    assert len(lines) == 1 and "recallkeeper-mcp.service" in lines[0]
    assert "recallkeeper-notify" in (tmp_path / "logger.txt").read_text()
    args = got.read_text()
    assert "recallkeeper-mcp.service" in args and "journal-line" in args
    r = run(NOTIFY, env, args=["recallkeeper-mcp.service"], home=tmp_path)
    assert r.returncode == 0
    assert len((data / "alerts.log").read_text().splitlines()) == 1
    # different unit is not deduped; old state is
    state = data / ".notify-state" / "recallkeeper-mcp.service"
    state.write_text(str(int(time.time()) - 13 * 3600))
    run(NOTIFY, env, args=["recallkeeper-mcp.service"], home=tmp_path)
    assert len((data / "alerts.log").read_text().splitlines()) == 2


def test_notify_does_not_shell_eval(tmp_path):
    data = tmp_path / "nldata"
    data.mkdir()
    b = _stub_bin(tmp_path)
    marker = tmp_path / "x"
    unit = f"u$(touch {marker})"
    env = {"RECALLKEEPER_DATA_DIR": str(data), "PATH": f"{b}:{os.environ['PATH']}",
           "STUB_LOG": str(tmp_path / "l.txt")}
    run(NOTIFY, env, args=[unit], home=tmp_path)
    assert not marker.exists()
    # alert command that is a literal path with metacharacters is not shell-evaluated either
    env["RECALLKEEPER_ALERT_CMD"] = f"{b}/alert; touch {marker}"
    run(NOTIFY, env, args=["recallkeeper-x.service"], home=tmp_path)
    assert not marker.exists()


def _shm_site(site, **extra):
    tmp, data, home, env = site
    off = Path("/dev/shm") / f"nl-test-{uuid.uuid4().hex}"
    off.mkdir()
    (off / ".recallkeeper-backup-target").write_text("")
    env.update(RECALLKEEPER_OFFSITE_DIR=str(off), RECALLKEEPER_OFFSITE_MOUNT="/dev/shm",
               RECALLKEEPER_BACKUP_SKIP_DEVICE_CHECK="1", **extra)
    return off


shm = pytest.mark.skipif(not os.path.ismount("/dev/shm"), reason="/dev/shm is not a mountpoint")


@pytest.mark.parametrize("var", ["RECALLKEEPER_BACKUP_KEEP", "RECALLKEEPER_OFFSITE_KEEP"])
@pytest.mark.parametrize("val", ["0", " ", "", "-1", "abc", "2x"])
def test_keep_validation_deletes_nothing(site, var, val):
    _, data, home, env = site
    bdir = data / "backups"
    bdir.mkdir()
    old = bdir / "recallkeeper-20200101T000000Z.db"
    old.write_bytes(b"old")
    env[var] = val
    r = run(BACKUP, env, home=home)
    assert r.returncode == 1
    assert "ERROR" in r.stdout
    assert [p.name for p in bdir.iterdir()] == [old.name]


@pytest.mark.parametrize("bad", ["relative/dir", "/abs/with\nnewline"])
def test_offsite_dir_must_be_absolute_without_newline(site, bad):
    _, data, home, env = site
    env["RECALLKEEPER_OFFSITE_DIR"] = bad
    r = run(BACKUP, env, home=home)
    assert r.returncode == 1
    assert not (data / "backups").exists()


def test_offsite_required_without_dir(site):
    _, data, home, env = site
    env["RECALLKEEPER_OFFSITE_REQUIRED"] = "1"
    r = run(BACKUP, env, home=home)
    assert r.returncode == 3
    assert len(list((data / "backups").glob("recallkeeper-*.db"))) == 1


def test_existing_dest_not_overwritten(site, monkeypatch):
    _, data, home, env = site
    r = run(BACKUP, env, home=home)
    assert r.returncode == 0
    dest = next((data / "backups").glob("recallkeeper-*.db"))
    stamp = "20300101T000000Z"
    fake = data / "backups" / f"recallkeeper-{stamp}.db"
    fake.write_bytes(b"keepme")
    fakebin = home / "bin"
    fakebin.mkdir()
    (fakebin / "date").write_text(
        '#!/bin/sh\ncase "$*" in *%Y%m%dT*) echo STAMP;; *) exec /bin/date "$@";; esac\n'.replace("STAMP", stamp))
    (fakebin / "date").chmod(0o755)
    env["PATH"] = f"{fakebin}:{os.environ['PATH']}"
    r = run(BACKUP, env, home=home)
    assert r.returncode == 1 and "already exists" in r.stdout
    assert fake.read_bytes() == b"keepme" and dest.exists()


def test_no_wal_or_shm_left_behind(site):
    _, data, home, env = site
    con = sqlite3.connect(data / "recallkeeper.db")
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("INSERT INTO t (v) VALUES ('w')")
    con.commit()
    con.close()
    for _ in range(2):
        assert run(BACKUP, env, home=home).returncode == 0
        time.sleep(1.1)
    names = [p.name for p in (data / "backups").iterdir()]
    assert not [n for n in names if n.endswith(("-wal", "-shm"))], names


@shm
def test_space_in_offsite_path_and_sibling_survives(site):
    tmp, data, home, env = site
    base = Path("/dev/shm") / f"nl-test-{uuid.uuid4().hex}"
    base.mkdir()
    try:
        off = base / "my backups"
        off.mkdir()
        (off / ".recallkeeper-backup-target").write_text("")
        sibling = base / "my"
        (sibling / "20200101T000000Z").mkdir(parents=True)
        (sibling / "keep.txt").write_text("x")
        # an old, well-named snapshot and an oddly named dir inside config
        (off / "config" / "20200101T000000Z").mkdir(parents=True)
        (off / "config" / "not-a-stamp").mkdir()
        repo = tmp / "repo"
        git_repo(repo)
        env.update(RECALLKEEPER_OFFSITE_DIR=str(off), RECALLKEEPER_OFFSITE_MOUNT="/dev/shm",
                   RECALLKEEPER_BACKUP_SKIP_DEVICE_CHECK="1", RECALLKEEPER_OFFSITE_KEEP="1",
                   RECALLKEEPER_BACKUP_KEEP="1", RECALLKEEPER_REPO_DIR=str(repo))
        for _ in range(2):
            r = run(BACKUP, env, home=home)
            assert r.returncode == 0, r.stdout
            time.sleep(1.1)
        assert (sibling / "keep.txt").exists() and (sibling / "20200101T000000Z").is_dir()
        assert (off / "config" / "not-a-stamp").is_dir()
        assert len(list((off / "db").glob("recallkeeper-*.db"))) == 1
        assert len(list((data / "backups").glob("recallkeeper-*.db"))) == 1
    finally:
        shutil.rmtree(base, ignore_errors=True)


@shm
def test_unreadable_site_env_still_bundles_with_rc3(site):
    if os.geteuid() == 0:
        pytest.skip("root (or a user namespace mapped to root) can read a mode 000 file")
    tmp, data, home, env = site
    off = _shm_site(site)
    try:
        envfile = home / "env"
        envfile.write_text("A=1\n")
        envfile.chmod(0)
        repo = tmp / "repo"
        git_repo(repo)
        env["RECALLKEEPER_REPO_DIR"] = str(repo)
        r = run(BACKUP, env, home=home)
        envfile.chmod(0o600)
        assert r.returncode == 3, r.stdout
        assert "snapshot of env failed" in r.stdout
        assert len(list((off / "repo").glob("*.bundle"))) == 1
        assert len(list((off / "db").glob("recallkeeper-*.db"))) == 1
        assert "snapshot of env failed" in (data / "backup.log").read_text()
    finally:
        shutil.rmtree(off, ignore_errors=True)


@shm
def test_secrets_redacted_in_snapshot(site):
    tmp, data, home, env = site
    off = _shm_site(site)
    try:
        (home / "env").write_text(
            "RECALLKEEPER_PORT=47840\nAPI_TOKEN=sekrit-one\nexport db_password = sekrit-two\n"
            "WEBHOOK_URL=https://x/sekrit-three\n")
        (home / "units").mkdir()
        (home / "units" / "recallkeeper-mcp.service").write_text(
            "[Service]\nEnvironment=RECALLKEEPER_PORT=1 MY_SECRET=sekrit-four\n"
            'Environment="AUTH_KEY=sekrit five" "OK=fine"\nExecStart=/bin/true\n')
        repo = tmp / "repo"
        git_repo(repo)
        env["RECALLKEEPER_REPO_DIR"] = str(repo)
        r = run(BACKUP, env, home=home)
        assert r.returncode == 0, r.stdout
        blob = b"".join(p.read_bytes() for p in off.rglob("*")
                        if p.is_file() and p.suffix not in (".db", ".bundle"))
        assert b"sekrit" not in blob
        snap = sorted((off / "config").iterdir())[-1]
        envtxt = (snap / "env").read_text()
        assert "RECALLKEEPER_PORT=47840" in envtxt and "API_TOKEN=<redacted>" in envtxt
        unit = (snap / "units" / "recallkeeper-mcp.service").read_text()
        assert "RECALLKEEPER_PORT=1" in unit and "MY_SECRET=<redacted>" in unit
        assert '"OK=fine"' in unit and "ExecStart=/bin/true" in unit
    finally:
        shutil.rmtree(off, ignore_errors=True)


@shm
def test_corrupted_offsite_copy_detected(site):
    tmp, data, home, env = site
    off = _shm_site(site, RECALLKEEPER_BACKUP_TEST_CORRUPT_OFFSITE="1", RECALLKEEPER_OFFSITE_KEEP="1")
    try:
        old = off / "db" / "recallkeeper-20200101T000000Z.db"
        old.parent.mkdir()
        old.write_bytes(b"older good copy")
        r = run(BACKUP, env, home=home)
        assert r.returncode == 3, r.stdout
        assert "mismatch" in r.stdout
        assert list((off / "db").glob("*.corrupt"))
        assert old.exists()
        assert len(list((data / "backups").glob("recallkeeper-*.db"))) == 1
    finally:
        shutil.rmtree(off, ignore_errors=True)


@shm
def test_corrupt_files_capped_and_tokens_dir_override(site):
    tmp, data, home, env = site
    off = _shm_site(site)
    try:
        bdir = data / "backups"
        bdir.mkdir()
        for i in range(8):
            (bdir / f"recallkeeper-2020010{i}T000000Z.corrupt").write_text("c")
        tdir = tmp / "othertokens"
        tdir.mkdir()
        (tdir / "b.policy.json").write_text("{}")
        (tdir / "b").write_text("SECRET")
        env["RECALLKEEPER_TOKENS_DIR"] = str(tdir)
        r = run(BACKUP, env, home=home)
        assert r.returncode in (0, 4), r.stdout
        assert len(list(bdir.glob("*.corrupt"))) == 5
        snap = sorted((off / "config").iterdir())[-1]
        assert [p.name for p in (snap / "tokens").iterdir()] == ["b.policy.json"]
    finally:
        shutil.rmtree(off, ignore_errors=True)


def test_notify_future_state_expired_and_alert_failure_logged(tmp_path):
    data = tmp_path / "nldata"
    data.mkdir()
    b = _stub_bin(tmp_path)
    bad = b / "badalert"
    bad.write_text("#!/bin/sh\nexit 7\n")
    bad.chmod(0o755)
    env = {"RECALLKEEPER_DATA_DIR": str(data), "PATH": f"{b}:{os.environ['PATH']}",
           "STUB_LOG": str(tmp_path / "l.txt"), "RECALLKEEPER_ALERT_CMD": str(bad)}
    st = data / ".notify-state"
    st.mkdir()
    (st / "recallkeeper-x.service").write_text(str(int(time.time()) + 3600))
    r = run(NOTIFY, env, args=["recallkeeper-x.service"], home=tmp_path)
    assert r.returncode == 0
    text = (data / "alerts.log").read_text()
    assert "unit failed" in text and "alert command failed" in text


def test_notify_rejects_dot_names_and_keeps_no_state_when_logger_fails(tmp_path):
    data = tmp_path / "nldata"
    data.mkdir()
    b = tmp_path / "bin"
    b.mkdir()
    (b / "logger").write_text("#!/bin/sh\nexit 1\n")
    (b / "logger").chmod(0o755)
    env = {"RECALLKEEPER_DATA_DIR": str(data), "PATH": f"{b}:{os.environ['PATH']}"}
    for name in (".", "..", ".hidden"):
        assert run(NOTIFY, env, args=[name], home=tmp_path).returncode == 2
    assert run(NOTIFY, env, args=["recallkeeper-x.service"], home=tmp_path).returncode != 0
    assert not (data / ".notify-state" / "recallkeeper-x.service").exists()
    # The alert still reaches alerts.log when logger fails.
    assert "recallkeeper unit failed: recallkeeper-x.service" in (data / "alerts.log").read_text()


# ------------------------------------------------------------------ retention


def test_pre_migration_and_pre_restore_copies_are_capped(site):
    """These are safety nets for a schema change, not a history, and used to grow forever."""
    _, data, home, env = site
    bdir = data / "backups"
    bdir.mkdir()
    for i in range(6):
        (bdir / f"pre-migration-2026-11-0{i + 1}.db").write_bytes(b"x")
    for i in range(5):
        (bdir / f"pre-restore-2026-11-0{i + 1}.db").write_bytes(b"x")
    for i in range(5):
        (bdir / f"pre-restore-2026-11-0{i + 1}").mkdir()
    r = run(BACKUP, env, home=home)
    assert r.returncode == 0, r.stderr
    mig = sorted(p.name for p in bdir.glob("pre-migration-*.db"))
    res = sorted(p.name for p in bdir.glob("pre-restore-*.db"))
    dirs = sorted(p.name for p in bdir.glob("pre-restore-*/"))
    # Newest three of each family survive.
    assert mig == ["pre-migration-2026-11-04.db", "pre-migration-2026-11-05.db", "pre-migration-2026-11-06.db"]
    assert res == ["pre-restore-2026-11-03.db", "pre-restore-2026-11-04.db", "pre-restore-2026-11-05.db"]
    assert len(dirs) == 3


def test_retention_never_touches_the_database_or_backups(site):
    _, data, home, env = site
    bdir = data / "backups"
    bdir.mkdir()
    keep = bdir / "recallkeeper-20200101T000000Z.db"
    keep.write_bytes(b"old backup")
    (bdir / "pre-restore-2026-01-01.db").write_bytes(b"old")
    r = run(BACKUP, env, home=home)
    assert r.returncode == 0, r.stderr
    assert keep.exists()
    assert (data / "recallkeeper.db").exists()


def test_old_operational_rows_are_pruned_but_memories_are_not(site):
    """Ingest log, audit runs and use counters are history nothing reads; memories never go."""
    import sqlite3

    _, data, home, env = site
    db = data / "recallkeeper.db"
    _real_db(db)
    con = sqlite3.connect(db)
    con.execute(
        "INSERT INTO ingest_log (ref_hash, source_ref, source_bot, outcome, created_at) "
        "VALUES ('h','old','juno','imported','2020-01-01T00:00:00+00:00')"
    )
    con.execute(
        "INSERT INTO audit_runs (started_at) VALUES ('2020-01-01T00:00:00+00:00')"
    )
    con.execute("INSERT INTO audit_runs (started_at) VALUES (datetime('now'))")
    memories_before = con.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    con.commit()
    con.close()

    r = run(BACKUP, env, home=home)
    assert r.returncode == 0, r.stderr

    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == memories_before
    assert con.execute("SELECT COUNT(*) FROM ingest_log").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM audit_runs").fetchone()[0] == 1
    con.close()
    assert "pruned" in (data / "backup.log").read_text()


def test_retention_can_be_disabled(site):
    _, data, home, env = site
    db = data / "recallkeeper.db"
    import sqlite3

    _real_db(db)
    con = sqlite3.connect(db)
    con.execute(
        "INSERT INTO ingest_log (ref_hash, source_ref, source_bot, outcome, created_at) "
        "VALUES ('h','old','juno','imported','2020-01-01T00:00:00+00:00')"
    )
    con.commit()
    con.close()
    env["RECALLKEEPER_RETENTION_DAYS"] = "0"
    r = run(BACKUP, env, home=home)
    assert r.returncode == 0, r.stderr
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM ingest_log").fetchone()[0] == 1
    con.close()


def _legacy_home(tmp_path: Path) -> tuple[Path, Path]:
    home = tmp_path / "home"
    data = home / ".local" / "share" / "neuralink-mcp"
    data.mkdir(parents=True)
    home.mkdir(exist_ok=True)
    return home, data


def test_backup_of_neuralink_db_when_data_dir_points_at_it(tmp_path):
    """RECALLKEEPER_DATA_DIR set to the old folder must back up neuralink.db, not look for a new file."""
    data = tmp_path / "legacy"
    data.mkdir()
    make_db(data / "neuralink.db")
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "RECALLKEEPER_DATA_DIR": str(data),
        "RECALLKEEPER_SITE_ENV": str(home / "env"),
        "RECALLKEEPER_UNIT_DIR": str(home / "units"),
    }
    r = run(BACKUP, env, home=home)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (data / "neuralink.db").is_file()
    assert not (data / "recallkeeper.db").exists()
    copies = list((data / "backups").glob("recallkeeper-*.db"))
    assert len(copies) == 1
    con = sqlite3.connect(copies[0])
    assert con.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 5
    con.close()


def test_backup_honours_neuralink_data_dir(tmp_path):
    data = tmp_path / "legacy"
    data.mkdir()
    make_db(data / "neuralink.db")
    home = tmp_path / "home"
    home.mkdir()
    env = {"NEURALINK_DATA_DIR": str(data), "NEURALINK_BACKUP_KEEP": "14"}
    r = run(BACKUP, env, home=home)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list((data / "backups").glob("recallkeeper-*.db"))
    assert not (home / ".local" / "share" / "recallkeeper-mcp").exists()


def test_backup_uses_legacy_default_dir_when_it_holds_the_database(tmp_path):
    home, data = _legacy_home(tmp_path)
    make_db(data / "neuralink.db")
    r = run(BACKUP, {}, home=home)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list((data / "backups").glob("recallkeeper-*.db"))
    assert not (home / ".local" / "share" / "recallkeeper-mcp").exists()


def test_blank_keep_stays_an_error_when_the_legacy_name_is_valid(site):
    _, _data, home, env = site
    env["RECALLKEEPER_BACKUP_KEEP"] = ""
    env["NEURALINK_BACKUP_KEEP"] = "14"
    r = run(BACKUP, env, home=home)
    assert r.returncode == 1
    assert "BACKUP_KEEP" in r.stdout


def test_legacy_backup_keep_is_validated(site):
    _, _data, home, env = site
    env["NEURALINK_BACKUP_KEEP"] = "0"
    r = run(BACKUP, env, home=home)
    assert r.returncode == 1
    assert "BACKUP_KEEP" in r.stdout


def test_new_data_dir_wins_over_the_legacy_name(tmp_path):
    new = tmp_path / "new"
    old = tmp_path / "old"
    new.mkdir()
    old.mkdir()
    make_db(new / "recallkeeper.db")
    make_db(old / "neuralink.db")
    home = tmp_path / "home"
    home.mkdir()
    env = {"RECALLKEEPER_DATA_DIR": str(new), "NEURALINK_DATA_DIR": str(old)}
    r = run(BACKUP, env, home=home)
    assert r.returncode == 0, r.stdout + r.stderr
    assert list((new / "backups").glob("recallkeeper-*.db"))
    assert not (old / "backups").exists()


@pytest.mark.skipif(not os.path.ismount("/dev/shm"), reason="/dev/shm is not a mountpoint")
def test_legacy_offsite_marker_is_accepted(site):
    tmp, _data, home, env = site
    off = Path("/dev/shm") / f"nl-test-{uuid.uuid4().hex}"
    off.mkdir()
    try:
        (off / ".neuralink-backup-target").write_text("")
        notrepo = tmp / "notrepo"
        notrepo.mkdir()
        env.update(
            RECALLKEEPER_OFFSITE_DIR=str(off),
            RECALLKEEPER_OFFSITE_MOUNT="/dev/shm",
            RECALLKEEPER_BACKUP_SKIP_DEVICE_CHECK="1",
            RECALLKEEPER_REPO_DIR=str(notrepo),
            GIT_CEILING_DIRECTORIES=str(tmp),
        )
        r = run(BACKUP, env, home=home)
        assert r.returncode == 4, r.stdout
        assert len(list((off / "db").glob("recallkeeper-*.db"))) == 1
    finally:
        shutil.rmtree(off, ignore_errors=True)


@pytest.mark.skipif(not os.path.ismount("/dev/shm"), reason="/dev/shm is not a mountpoint")
def test_neuralink_offsite_dir_is_copied(site):
    tmp, _data, home, env = site
    off = Path("/dev/shm") / f"nl-test-{uuid.uuid4().hex}"
    off.mkdir()
    try:
        (off / ".recallkeeper-backup-target").write_text("")
        notrepo = tmp / "notrepo"
        notrepo.mkdir()
        env.update(
            NEURALINK_OFFSITE_DIR=str(off),
            NEURALINK_OFFSITE_MOUNT="/dev/shm",
            NEURALINK_BACKUP_SKIP_DEVICE_CHECK="1",
            RECALLKEEPER_REPO_DIR=str(notrepo),
            GIT_CEILING_DIRECTORIES=str(tmp),
        )
        r = run(BACKUP, env, home=home)
        assert r.returncode == 4, r.stdout
        assert len(list((off / "db").glob("recallkeeper-*.db"))) == 1
    finally:
        shutil.rmtree(off, ignore_errors=True)


@pytest.mark.skipif(not os.path.ismount("/dev/shm"), reason="/dev/shm is not a mountpoint")
def test_legacy_unit_files_are_snapshotted(site):
    tmp, _data, home, env = site
    off = Path("/dev/shm") / f"nl-test-{uuid.uuid4().hex}"
    off.mkdir()
    try:
        (off / ".recallkeeper-backup-target").write_text("")
        (home / "units").mkdir()
        (home / "units" / "neuralink-mcp.service").write_text("[Service]\nEnvironment=NEURALINK_PORT=47840\n")
        notrepo = tmp / "notrepo"
        notrepo.mkdir()
        env.update(
            RECALLKEEPER_OFFSITE_DIR=str(off),
            RECALLKEEPER_OFFSITE_MOUNT="/dev/shm",
            RECALLKEEPER_BACKUP_SKIP_DEVICE_CHECK="1",
            RECALLKEEPER_REPO_DIR=str(notrepo),
            GIT_CEILING_DIRECTORIES=str(tmp),
        )
        r = run(BACKUP, env, home=home)
        assert r.returncode == 4, r.stdout
        snapped = list((off / "config").rglob("neuralink-mcp.service"))
        assert len(snapped) == 1
        assert "NEURALINK_PORT=47840" in snapped[0].read_text()
    finally:
        shutil.rmtree(off, ignore_errors=True)


def test_notify_writes_alerts_in_the_legacy_data_dir(tmp_path):
    data = tmp_path / "legacy"
    data.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    b = _stub_bin(tmp_path)
    env = {
        "NEURALINK_DATA_DIR": str(data),
        "PATH": f"{b}:{os.environ['PATH']}",
        "STUB_LOG": str(tmp_path / "logger.txt"),
    }
    r = run(NOTIFY, env, args=["neuralink-mcp.service"], home=home)
    assert r.returncode == 0, r.stderr
    assert "neuralink-mcp.service" in (data / "alerts.log").read_text()
    assert not (home / ".local" / "share" / "recallkeeper-mcp" / "alerts.log").exists()


def test_notify_uses_legacy_default_dir_when_it_holds_a_store(tmp_path):
    home, data = _legacy_home(tmp_path)
    (data / "neuralink.db").write_bytes(b"")
    b = _stub_bin(tmp_path)
    env = {"PATH": f"{b}:{os.environ['PATH']}", "STUB_LOG": str(tmp_path / "logger.txt")}
    r = run(NOTIFY, env, args=["neuralink-backup.service"], home=home)
    assert r.returncode == 0, r.stderr
    assert (data / "alerts.log").is_file()
    assert not (home / ".local" / "share" / "recallkeeper-mcp" / "alerts.log").exists()


def test_notify_honours_legacy_alert_command(tmp_path):
    data = tmp_path / "legacy"
    data.mkdir()
    b = _stub_bin(tmp_path)
    got = tmp_path / "got.txt"
    alert = b / "alert"
    alert.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$GOT"\n')
    alert.chmod(0o755)
    env = {
        "NEURALINK_DATA_DIR": str(data),
        "NEURALINK_ALERT_CMD": str(alert),
        "PATH": f"{b}:{os.environ['PATH']}",
        "STUB_LOG": str(tmp_path / "logger.txt"),
        "GOT": str(got),
    }
    r = run(NOTIFY, env, args=["neuralink-mcp.service"], home=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "neuralink-mcp.service" in got.read_text()


def test_backup_waits_for_restore_lock_without_shm(site):
    """Cross-platform check for backup.sh's shared lock (works on macOS and Linux alike)."""
    from recallkeeper_mcp import dblock

    tmp, data, home, env = site
    db = data / "recallkeeper.db"
    copied = BACKUP.read_text().replace("-w 60", "-w 1").replace(
        '"${SCRIPT_DIR}/ops_env.py"', f'"{SCRIPTS / "ops_env.py"}"',
    )
    script = tmp / "backup-short-wait.sh"
    script.write_text(copied)
    lock = dblock.try_exclusive(db)
    assert lock is not None
    try:
        held = run(script, env, home=home)
    finally:
        lock.release()
    assert held.returncode == 1
    assert "shared database lock" in held.stdout
    assert not (data / "backups").exists() or not list((data / "backups").glob("recallkeeper-*.db"))
