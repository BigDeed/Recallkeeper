"""Tests for scripts/healthcheck.py against a stub HTTP server on an ephemeral port."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "healthcheck.py"
TOKEN = "SUPER-SECRET-TOKEN-VALUE"
HDR = b"SQLite format 3\x00" + b"\0" * 100
GOOD = {"ok": True, "embeddings_enabled": True, "by_kind": {}}


@pytest.fixture
def stub():
    state = {"status": 200, "body": dict(GOOD), "auth": None}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            state["auth"] = self.headers.get("Authorization")
            data = json.dumps(state["body"]).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{srv.server_address[1]}/health"
    yield state
    srv.shutdown()
    srv.server_close()


def _base_env(home: Path) -> dict[str, str]:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "USERPROFILE": str(home),
        "LOCALAPPDATA": str(home / "AppData" / "Local"),
        "PYTHONUTF8": "1",
    }
    for key in ("SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


@pytest.fixture
def env(tmp_path, stub):
    data = tmp_path / "data"
    (data / "backups").mkdir(parents=True)
    (data / "backups" / "recallkeeper-20260101T000000Z.db").write_bytes(HDR)
    (data / "token").write_text(TOKEN + "\n")
    out = _base_env(tmp_path)
    out.update(
        {
            "RECALLKEEPER_DATA_DIR": str(data),
            "RECALLKEEPER_HEALTH_URL": stub["url"],
            "RECALLKEEPER_MIN_FREE_MB": "1",
        }
    )
    return out


def check(env):
    r = subprocess.run([sys.executable, str(SCRIPT)], env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert TOKEN not in r.stdout + r.stderr
    return r.returncode, json.loads(r.stdout)


def test_healthy(env, stub):
    rc, out = check(env)
    assert rc == 0 and out["problems"] == []
    assert stub["auth"] == "Bearer " + TOKEN


def test_minimal_future_shape(env, stub):
    stub["body"] = {"ok": True}
    assert check(env)[0] == 0


def test_ok_false(env, stub):
    stub["body"] = {"ok": False}
    rc, out = check(env)
    assert rc == 1 and any("ok" in p for p in out["problems"])


def test_embeddings_disabled(env, stub):
    stub["body"] = {"ok": True, "embeddings_enabled": False}
    rc, out = check(env)
    assert rc == 1 and any("embeddings" in p for p in out["problems"])


def test_http_500(env, stub):
    stub["status"] = 500
    rc, out = check(env)
    assert rc == 1 and any("500" in p for p in out["problems"])


def test_unreachable(env):
    env["RECALLKEEPER_HEALTH_URL"] = "http://127.0.0.1:1/health"
    rc, out = check(env)
    assert rc == 1 and any("unreachable" in p for p in out["problems"])


def test_stale_local_backup(env):
    f = Path(env["RECALLKEEPER_DATA_DIR"]) / "backups" / "recallkeeper-20260101T000000Z.db"
    old = time.time() - 30 * 3600
    os.utime(f, (old, old))
    rc, out = check(env)
    assert rc == 1 and any("local backup" in p for p in out["problems"])


def test_offsite_stale_and_fresh(env, tmp_path):
    off = tmp_path / "off"
    (off / "db").mkdir(parents=True)
    env["RECALLKEEPER_OFFSITE_DIR"] = str(off)
    rc, out = check(env)
    assert rc == 1 and any("off-device" in p for p in out["problems"])
    f = off / "db" / "recallkeeper-x.db"
    f.write_bytes(HDR)
    assert check(env)[0] == 0
    old = time.time() - 30 * 3600
    os.utime(f, (old, old))
    assert check(env)[0] == 1


def test_low_disk(env):
    env["RECALLKEEPER_MIN_FREE_MB"] = str(10**12)
    rc, out = check(env)
    assert rc == 1 and any("free disk" in p for p in out["problems"])


def test_review_backlog(env, stub):
    stub["body"] = {"ok": True, "review_backlog": 50}
    env["RECALLKEEPER_ALERT_REVIEW_BACKLOG"] = "10"
    rc, out = check(env)
    assert rc == 1 and any("backlog" in p for p in out["problems"])
    env["RECALLKEEPER_ALERT_REVIEW_BACKLOG"] = "100"
    assert check(env)[0] == 0


def _local(env):
    return Path(env["RECALLKEEPER_DATA_DIR"]) / "backups" / "recallkeeper-20260101T000000Z.db"


def test_empty_backup_file(env):
    _local(env).write_bytes(b"")
    rc, out = check(env)
    assert rc == 1 and any("empty" in p for p in out["problems"])


def test_non_sqlite_backup_file(env):
    _local(env).write_bytes(b"not a database at all")
    rc, out = check(env)
    assert rc == 1 and any("SQLite header" in p for p in out["problems"])


def test_offsite_non_sqlite(env, tmp_path):
    off = tmp_path / "off"
    (off / "db").mkdir(parents=True)
    (off / "db" / "recallkeeper-x.db").write_bytes(b"junk")
    env["RECALLKEEPER_OFFSITE_DIR"] = str(off)
    rc, out = check(env)
    assert rc == 1 and any("off-device" in p and "SQLite" in p for p in out["problems"])


@pytest.mark.parametrize("name", ["RECALLKEEPER_MIN_FREE_MB", "RECALLKEEPER_ALERT_REVIEW_BACKLOG"])
@pytest.mark.parametrize("val", ["nan", "inf"])
def test_nan_inf_config_rejected(env, stub, name, val):
    stub["body"] = {"ok": True, "review_backlog": 5}
    env[name] = val
    rc, out = check(env)
    assert rc == 1 and any(name in p for p in out["problems"])


def test_future_mtime(env):
    f = _local(env)
    t = time.time() + 5 * 3600
    os.utime(f, (t, t))
    rc, out = check(env)
    assert rc == 1 and any("future" in p for p in out["problems"])


def test_offsite_required(env, tmp_path):
    env["RECALLKEEPER_OFFSITE_REQUIRED"] = "1"
    rc, out = check(env)
    assert rc == 1 and any("OFFSITE_REQUIRED" in p for p in out["problems"])
    off = tmp_path / "off"
    (off / "db").mkdir(parents=True)
    (off / "db" / "recallkeeper-x.db").write_bytes(HDR)
    env["RECALLKEEPER_OFFSITE_DIR"] = str(off)
    rc, out = check(env)
    assert rc == 0 and "offsite_free_mb" in out["checks"]


def test_database_missing_is_a_problem(env, stub):
    stub["body"] = {"ok": True, "embeddings_enabled": True, "database_present": False}
    rc, out = check(env)
    assert rc == 1 and any("database file is missing" in p for p in out["problems"])
    stub["body"] = {"ok": True, "embeddings_enabled": True, "database_present": True}
    assert check(env)[0] == 0


def test_unreachable_with_a_used_folder_and_no_database(env):
    env["RECALLKEEPER_HEALTH_URL"] = "http://127.0.0.1:1/health"
    data = Path(env["RECALLKEEPER_DATA_DIR"])
    rc, out = check(env)
    assert not any("database file" in p for p in out["problems"])  # no marker: fresh install
    (data / ".initialized").write_text('{"database": "recallkeeper.db"}\n')
    rc, out = check(env)
    assert rc == 1 and any("database file is missing" in p for p in out["problems"])


def test_legacy_backup_name_counts_as_a_local_backup(env):
    data = Path(env["RECALLKEEPER_DATA_DIR"])
    (data / "backups" / "recallkeeper-20260101T000000Z.db").unlink()
    (data / "backups" / "neuralink-20260101T000000Z.db").write_bytes(HDR)
    rc, out = check(env)
    assert rc == 0 and out["problems"] == [], out


def test_fresh_legacy_backup_beats_a_stale_new_name(env):
    data = Path(env["RECALLKEEPER_DATA_DIR"])
    current = data / "backups" / "recallkeeper-20260101T000000Z.db"
    old = time.time() - 40 * 3600
    os.utime(current, (old, old))
    (data / "backups" / "neuralink-20260102T000000Z.db").write_bytes(HDR)
    rc, out = check(env)
    assert rc == 0 and out["problems"] == [], out


def test_offsite_legacy_backup_name(env, tmp_path):
    off = tmp_path / "off"
    (off / "db").mkdir(parents=True)
    (off / "db" / "neuralink-x.db").write_bytes(HDR)
    env["RECALLKEEPER_OFFSITE_DIR"] = str(off)
    rc, out = check(env)
    assert rc == 0 and out["problems"] == [], out


def test_legacy_env_is_enough_for_a_healthy_check(tmp_path, stub):
    data = tmp_path / "data"
    (data / "backups").mkdir(parents=True)
    (data / "backups" / "neuralink-20260101T000000Z.db").write_bytes(HDR)
    (data / "token").write_text(TOKEN + "\n")
    env = _base_env(tmp_path / "home")
    env.update(
        {
            "NEURALINK_DATA_DIR": str(data),
            "NEURALINK_HEALTH_URL": stub["url"],
            "NEURALINK_TOKEN_FILE": str(data / "token"),
            "NEURALINK_MIN_FREE_MB": "1",
            "NEURALINK_PORT": "1",
        }
    )
    rc, out = check(env)
    assert rc == 0 and out["problems"] == [], out
    assert stub["auth"] == "Bearer " + TOKEN


def test_healthcheck_uses_legacy_default_data_dir(tmp_path, stub):
    home = tmp_path / "home"
    data = home / ".local" / "share" / "neuralink-mcp"
    data.mkdir(parents=True)
    (data / "neuralink.db").write_bytes(HDR)
    (data / "backups").mkdir()
    (data / "backups" / "neuralink-20260101T000000Z.db").write_bytes(HDR)
    env = _base_env(home)
    env.update(
        {
            "RECALLKEEPER_HEALTH_URL": stub["url"],
            "RECALLKEEPER_MIN_FREE_MB": "1",
        }
    )
    rc, out = check(env)
    assert rc == 0 and out["problems"] == [], out


def test_unreachable_legacy_database_is_not_reported_missing(env):
    env["RECALLKEEPER_HEALTH_URL"] = "http://127.0.0.1:1/health"
    data = Path(env["RECALLKEEPER_DATA_DIR"])
    (data / ".initialized").write_text('{"database": "neuralink.db"}\n')
    (data / "neuralink.db").write_bytes(HDR)
    rc, out = check(env)
    assert rc == 1
    assert not any("database file is missing" in p for p in out["problems"]), out
    (data / "neuralink.db").unlink()
    rc, out = check(env)
    assert any("database file is missing" in p for p in out["problems"]), out
