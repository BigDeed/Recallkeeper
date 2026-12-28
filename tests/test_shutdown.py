"""Shutdown must checkpoint the WAL and close the store, so the .db file alone is complete."""

from __future__ import annotations

import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request
from pathlib import Path

import pytest
import uvicorn

from recallkeeper_mcp.auth import FileTokenVerifier, generate_token
from recallkeeper_mcp.config import Settings
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.server import build_http_app, create_mcp_server
from recallkeeper_mcp.store import MemoryStore

ACCEPT = "application/json, text/event-stream"
CONTENT = "shutdown checkpoint probe memory"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(port: int, token: str, method: str, params: dict, rid: int) -> dict:
    body = json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/mcp",
        data=body,
        headers={
            "Accept": ACCEPT,
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        text = resp.read().decode()
        if "text/event-stream" in resp.headers.get("content-type", ""):
            text = next(l[5:].strip() for l in text.splitlines() if l.startswith("data:"))
        return json.loads(text)


def _remember(port: int, token: str) -> None:
    _post(
        port,
        token,
        "initialize",
        {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
        1,
    )
    out = _post(
        port,
        token,
        "tools/call",
        {
            "name": "remember",
            "arguments": {"content": CONTENT, "kind": "note", "source_bot": "claude-code"},
        },
        2,
    )
    assert not out["result"].get("isError"), out


def _health(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
        return json.loads(r.read())


def _make_data(tmp_path: Path) -> tuple[Path, Path, str]:
    data = tmp_path / "sdata"
    data.mkdir()
    token = generate_token()
    tf = data / "token"
    tf.write_text(token + "\n", encoding="utf-8")
    tf.chmod(0o600)
    return data, tf, token


def _assert_db_alone_has_row(data: Path, tmp_path: Path) -> None:
    db = data / "recallkeeper.db"
    wal = data / "recallkeeper.db-wal"
    assert (not wal.exists()) or wal.stat().st_size == 0
    copy = tmp_path / "copy" / "recallkeeper.db"
    copy.parent.mkdir()
    copy.write_bytes(db.read_bytes())
    conn = sqlite3.connect(copy)
    try:
        n = conn.execute("SELECT COUNT(*) FROM memories WHERE content = ?", (CONTENT,)).fetchone()[0]
    finally:
        conn.close()
    assert n == 1


def _wait_health(port: int, proc: subprocess.Popen | None = None, timeout: float = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited early: {proc.returncode}")
        try:
            _health(port)
            return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("server did not become healthy")


def test_inthread_uvicorn_shutdown_checkpoints(tmp_path: Path) -> None:
    data, tf, token = _make_data(tmp_path)
    port = _free_port()
    settings = Settings(
        data_dir=data,
        token_file=tf,
        tokens_dir=data / "tokens",
        host="127.0.0.1",
        port=port,
        max_content_bytes=65536,
        rate_limit_per_minute=1000,
    )
    store = MemoryStore(
        data / "recallkeeper.db", EmbeddingService(model_name="disabled", enabled=False, _model=None)
    )
    verifier = FileTokenVerifier(tf, data / "tokens")
    mcp = create_mcp_server(settings, store, verifier=verifier)
    app = build_http_app(mcp, settings, store)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=10)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        _wait_health(port, timeout=30)
        assert _health(port)["ok"] is True
        assert _health(port)["ok"] is True
        _remember(port, token)
    finally:
        server.should_exit = True
        thread.join(timeout=30)
    assert not thread.is_alive()
    _assert_db_alone_has_row(data, tmp_path)


_RUNNER = textwrap.dedent(
    """
    from recallkeeper_mcp.embeddings import EmbeddingService

    def _no_model(local_files_only):
        raise RuntimeError("no embedding model in this test")

    # The only model factory: create() and the maintenance thread's try_load() then
    # give a disabled service without touching the network.
    EmbeddingService._new_model = staticmethod(_no_model)
    from recallkeeper_mcp.server import run_server
    run_server()
    """
)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGTERM handling")
def test_subprocess_sigterm_checkpoints(tmp_path: Path) -> None:
    data, tf, token = _make_data(tmp_path)
    port = _free_port()
    env = dict(os.environ)
    env.update(
        RECALLKEEPER_DATA_DIR=str(data),
        RECALLKEEPER_TOKEN_FILE=str(tf),
        RECALLKEEPER_TOKENS_DIR=str(data / "tokens"),
        RECALLKEEPER_PORT=str(port),
        RECALLKEEPER_HOST="127.0.0.1",
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", _RUNNER],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        try:
            _wait_health(port, proc, timeout=60)
        except RuntimeError as exc:
            out = proc.stdout.read() if proc.poll() is not None else ""
            pytest.fail(f"subprocess server could not start: {exc} {out[-300:]}")
        _remember(port, token)
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode in (0, -signal.SIGTERM), out[-500:]
    assert "shutdown WAL checkpoint" in out
    _assert_db_alone_has_row(data, tmp_path)
