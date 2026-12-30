"""Tests for v0.5.0 pluggable embedding providers (fastembed, http, disabled)."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recallkeeper_mcp.config import EMBEDDING_MODEL
from recallkeeper_mcp.embeddings import EmbeddingService


def _clear_embedding_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for prefix in ("RECALLKEEPER_", "NEURALINK_"):
        for name in (
            "EMBEDDING_PROVIDER",
            "EMBEDDING_MODEL",
            "EMBEDDING_URL",
            "EMBEDDING_API_KEY",
            "EMBEDDING_API_KEY_FILE",
            "EMBEDDING_TIMEOUT",
            "EMBEDDING_ALLOW_HTTP",
        ):
            monkeypatch.delenv(prefix + name, raising=False)


class _StubServer:
    def __init__(self, handler_fn) -> None:
        self.requests: list[dict[str, Any]] = []
        self.in_flight = 0
        self.reentered = False
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    parent.requests.append(
                        {
                            "path": self.path,
                            "auth": self.headers.get("Authorization"),
                            "payload": payload,
                        }
                    )
                    if parent.in_flight > 0:
                        parent.reentered = True
                    parent.in_flight += 1
                try:
                    status, headers, body = handler_fn(self.path, self.headers, payload)
                finally:
                    with parent._lock:
                        parent.in_flight -= 1
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, _fmt: str, *_args: object) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1/embeddings"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _StubServer:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def test_disabled_and_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_PROVIDER", "disabled")
    svc = EmbeddingService.create()
    assert not svc.enabled
    assert svc.provider == "disabled"
    assert svc.model_name == EMBEDDING_MODEL
    assert svc.try_load(allow_download=True) is False
    assert svc.embed(["hello"]) == []

    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_PROVIDER", "bogus")
    svc_bad = EmbeddingService.create()
    assert not svc_bad.enabled
    assert "Unknown" in (svc_bad.last_error or "")
    assert svc_bad.try_load(allow_download=True) is False

    # Legacy NEURALINK_ fallback is respected when RECALLKEEPER_ is unset.
    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("NEURALINK_EMBEDDING_PROVIDER", "disabled")
    svc_legacy = EmbeddingService.create()
    assert not svc_legacy.enabled
    assert svc_legacy.provider == "disabled"


def test_fastembed_custom_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_embedding_env(monkeypatch)
    seen: list[tuple[str, bool]] = []

    class FakeTextEmbedding:
        def __init__(self, model_name: str, local_files_only: bool) -> None:
            seen.append((model_name, local_files_only))

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[float(len(t)), 0.5] for t in texts]

    from recallkeeper_mcp.embeddings import _DEFAULT_NEW_MODEL

    fake_mod = types.SimpleNamespace(TextEmbedding=FakeTextEmbedding)
    monkeypatch.setattr(EmbeddingService, "_new_model", staticmethod(_DEFAULT_NEW_MODEL))
    monkeypatch.setitem(sys.modules, "fastembed", fake_mod)
    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

    svc = EmbeddingService.create(allow_download=False)
    assert svc.enabled
    assert svc.provider == "fastembed"
    assert svc.model_name == "intfloat/multilingual-e5-small"
    assert seen == [("intfloat/multilingual-e5-small", True)]
    vec = svc.embed_one("hola")
    assert vec is not None and vec.dtype == np.float32
    assert vec == pytest.approx(np.array([4.0, 0.5], dtype=np.float32))


def test_http_provider_url_and_timeout_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_PROVIDER", "http")

    # Missing URL disables safely without raising.
    svc = EmbeddingService.create()
    assert not svc.enabled and "EMBEDDING_URL" in (svc.last_error or "")

    # Non-loopback plain HTTP is rejected unless ALLOW_HTTP=1.
    for bad_url in (
        "http://embeddings.example.com/v1/embeddings",
        "http://127.0.0.1.example.com/v1/embeddings",
        "http://0.0.0.0:8080/v1/embeddings",
        "file:///etc/passwd",
        "https://user:secret@embeddings.example.com/v1/embeddings",
    ):
        monkeypatch.setenv("RECALLKEEPER_EMBEDDING_URL", bad_url)
        s = EmbeddingService.create()
        assert not s.enabled, bad_url
        assert "secret" not in (s.last_error or "")

    # ALLOW_HTTP=1 permits non-loopback HTTP.
    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_URL", "http://embeddings.example.com/v1/embeddings")
    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_ALLOW_HTTP", "1")
    s_allowed = EmbeddingService.create()
    assert s_allowed.enabled and s_allowed.provider == "http"

    # HTTPS and loopback HTTP are allowed without ALLOW_HTTP.
    monkeypatch.delenv("RECALLKEEPER_EMBEDDING_ALLOW_HTTP")
    for ok_url in (
        "https://embeddings.example.com/v1/embeddings?api-version=2024-02-01",
        "http://localhost:11434/v1/embeddings",
        "http://127.0.0.1:8080/v1/embeddings",
        "http://[::1]:8080/v1/embeddings",
    ):
        monkeypatch.setenv("RECALLKEEPER_EMBEDDING_URL", ok_url)
        assert EmbeddingService.create().enabled, ok_url

    # Invalid timeout values disable safely.
    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_URL", "http://127.0.0.1:8080/v1/embeddings")
    for bad_timeout in ("0", "-5", "nan", "inf", "abc"):
        monkeypatch.setenv("RECALLKEEPER_EMBEDDING_TIMEOUT", bad_timeout)
        assert not EmbeddingService.create().enabled, bad_timeout

    # Empty or missing API key file disables safely; fixing it allows try_load().
    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_TIMEOUT", "5")
    key_file = tmp_path / "emb.key"
    monkeypatch.setenv("RECALLKEEPER_EMBEDDING_API_KEY_FILE", str(key_file))
    s_missing = EmbeddingService.create()
    assert not s_missing.enabled
    key_file.write_text("   \n", encoding="utf-8")
    assert s_missing.try_load(allow_download=False) is False
    key_file.write_text("tok-fixed-key\n", encoding="utf-8")
    if os.name != "nt":
        key_file.chmod(0o600)
    assert s_missing.try_load(allow_download=False) is True
    assert s_missing.enabled
    assert "tok-fixed-key" not in repr(s_missing)


def test_http_provider_roundtrip_sorting_api_key_and_concurrency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_embedding_env(monkeypatch)
    secret = "tok-" + "alpha-secret-999"

    def handler(_path: str, _headers: Any, payload: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
        time.sleep(0.01)
        texts = payload["input"]
        # Return out of order to verify index sorting.
        items = [
            {"index": i, "embedding": [float(len(t)), float(i + 1)]}
            for i, t in reversed(list(enumerate(texts)))
        ]
        return 200, {"Content-Type": "application/json"}, json.dumps({"data": items}).encode("utf-8")

    with _StubServer(handler) as stub:
        key_file = tmp_path / "api.key"
        key_file.write_text(f"{secret}\n", encoding="utf-8")
        if os.name != "nt":
            key_file.chmod(0o600)
        monkeypatch.setenv("NEURALINK_EMBEDDING_PROVIDER", "http")
        monkeypatch.setenv("NEURALINK_EMBEDDING_URL", stub.url)
        monkeypatch.setenv("RECALLKEEPER_EMBEDDING_MODEL", "custom-embed-v1")
        monkeypatch.setenv("RECALLKEEPER_EMBEDDING_API_KEY_FILE", str(key_file))
        monkeypatch.setenv("RECALLKEEPER_EMBEDDING_TIMEOUT", "5")

        svc = EmbeddingService.create()
        assert svc.enabled and svc.last_error is None
        assert secret not in repr(svc)

        vecs = svc.embed(["hi", "hello"])
        assert len(vecs) == 2
        assert all(v.dtype == np.float32 for v in vecs)
        assert vecs[0] == pytest.approx(np.array([2.0, 1.0], dtype=np.float32))
        assert vecs[1] == pytest.approx(np.array([5.0, 2.0], dtype=np.float32))
        assert stub.requests[0]["auth"] == f"Bearer {secret}"
        assert stub.requests[0]["payload"]["model"] == "custom-embed-v1"
        assert svc.embed([]) == []

        # Concurrent calls must be serialized by _embed_lock.
        threads = [threading.Thread(target=lambda: svc.embed(["one", "two"])) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not stub.reentered


def test_http_provider_rejects_bad_responses_redirects_and_scrubs_secrets(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _clear_embedding_env(monkeypatch)
    secret = "tok-" + "never-leak-777"
    mode = {"case": "status500"}

    def handler(_path: str, _headers: Any, _payload: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
        case = mode["case"]
        if case == "status500":
            return 500, {"Content-Type": "text/plain"}, f"echo {secret}".encode("utf-8")
        if case == "redirect":
            return 302, {"Location": "http://127.0.0.1:9/evil"}, b""
        if case == "nan":
            body = {"data": [{"index": 0, "embedding": [float("nan"), 1.0]}]}
            return 200, {"Content-Type": "application/json"}, json.dumps(body).encode("utf-8")
        if case == "bool":
            body = {"data": [{"index": 0, "embedding": [True, 1.0]}]}
            return 200, {"Content-Type": "application/json"}, json.dumps(body).encode("utf-8")
        if case == "short":
            body = {"data": []}
            return 200, {"Content-Type": "application/json"}, json.dumps(body).encode("utf-8")
        if case == "dup_index":
            body = {
                "data": [
                    {"index": 0, "embedding": [1.0, 2.0]},
                    {"index": 0, "embedding": [3.0, 4.0]},
                ]
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(body).encode("utf-8")
        if case == "dim_mismatch":
            body = {
                "data": [
                    {"index": 0, "embedding": [1.0, 2.0]},
                    {"index": 1, "embedding": [3.0]},
                ]
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(body).encode("utf-8")
        return 200, {"Content-Type": "application/json"}, b"not-json"

    with _StubServer(handler) as stub:
        monkeypatch.setenv("RECALLKEEPER_EMBEDDING_PROVIDER", "http")
        monkeypatch.setenv("RECALLKEEPER_EMBEDDING_URL", stub.url + f"?api-key={secret}")
        monkeypatch.setenv("RECALLKEEPER_EMBEDDING_API_KEY", secret)
        with caplog.at_level("DEBUG"):
            svc = EmbeddingService.create()
            assert svc.enabled

            for case, texts in (
                ("status500", ["a"]),
                ("redirect", ["a"]),
                ("nan", ["a"]),
                ("bool", ["a"]),
                ("short", ["a"]),
                ("dup_index", ["a", "b"]),
                ("dim_mismatch", ["a", "b"]),
                ("bad_json", ["a"]),
            ):
                mode["case"] = case
                with pytest.raises((RuntimeError, ValueError)) as exc_info:
                    svc.embed(texts)
                assert secret not in str(exc_info.value), case
                assert secret not in (svc.last_error or ""), case
        assert secret not in caplog.text
