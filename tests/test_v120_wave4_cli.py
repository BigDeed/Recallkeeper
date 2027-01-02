"""Tests for v1.2.0 Wave 4C CLI commands: keygen-encryption, rotate-key, bundle."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from recallkeeper_mcp import cli
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import MemoryStore

ROOT = Path(__file__).resolve().parent.parent


def _make_store(data_dir: Path) -> MemoryStore:
    data_dir.mkdir(parents=True, exist_ok=True)
    return MemoryStore(
        data_dir / "recallkeeper.db",
        EmbeddingService(model_name="unused", enabled=False),
        migrate=True,
        allow_create=True,
    )


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["recallkeeper", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert isinstance(exc.value.code, int)
    return exc.value.code


def test_keygen_and_rotate_key_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key1 = tmp_path / "k1.json"
    key2 = tmp_path / "k2.json"

    assert _run_cli(monkeypatch, "keygen-encryption", "--key-file", str(key1), "--kid", "k1", "--json") == 0
    kg_out = json.loads(capsys.readouterr().out)
    assert kg_out["active_kid"] == "k1"
    if os.name != "nt":
        assert (key1.stat().st_mode & 0o777) == 0o600

    assert _run_cli(monkeypatch, "keygen-encryption", "--key-file", str(key2), "--kid", "k2", "--json") == 0
    kg2_out = json.loads(capsys.readouterr().out)
    assert kg2_out["active_kid"] == "k2"

    data_dir = tmp_path / "cli_data"
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", str(key1))

    store = _make_store(data_dir)
    try:
        out = store.remember_detailed(
            "Sensitive diagnosis record CONF_ROTATE_MARKER.",
            "fact",
            "robin",
            sensitivity="medical",
            write_scope=WriteScope("shared"),
            client_id="fleet",
        )
        mid = out["id"]
    finally:
        store.close()

    # Rotate using RECALLKEEPER_ENCRYPTION_KEY_FILE as old keyring and key2 as new keyring.
    assert (
        _run_cli(monkeypatch, "rotate-key", "--new-key-file", str(key2), "--json") == 0
    )
    rot_out = json.loads(capsys.readouterr().out)
    assert rot_out["active_kid"] == "k2"
    assert rot_out["rotated"] >= 1

    # Confirm raw DB row is encrypted with k2 and decrypts transparently with key2 alone.
    monkeypatch.setenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", str(key2))
    store2 = _make_store(data_dir)
    try:
        raw_row = store2._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (mid,)
        ).fetchone()
        assert raw_row is not None
        assert str(raw_row["content"]).startswith("rkenc:v1:k2:")
        decoded = store2._row_to_dict(raw_row)
        assert "CONF_ROTATE_MARKER" in decoded["content"]
    finally:
        store2.close()

    # Also test --add-key rotation in place.
    assert (
        _run_cli(
            monkeypatch,
            "rotate-key",
            "--new-key-file",
            str(key2),
            "--add-key",
            "--json",
        )
        == 0
    )
    rot2 = json.loads(capsys.readouterr().out)
    assert rot2["active_kid"] != "k2"
    assert rot2["rotated"] >= 1


def test_bundle_keygen_export_verify_import_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    priv = tmp_path / "ed_priv.pem"
    pub = tmp_path / "ed_pub.pem"
    hmac_key = tmp_path / "hmac.key"

    # Non-DB bundle keygen runs without RECALLKEEPER_DATA_DIR containing a DB.
    assert (
        _run_cli(
            monkeypatch,
            "bundle",
            "keygen",
            "--private",
            str(priv),
            "--public",
            str(pub),
            "--hmac",
            str(hmac_key),
            "--json",
        )
        == 0
    )
    kg = json.loads(capsys.readouterr().out)
    assert kg["private_key"] == str(priv)
    assert kg["public_key"] == str(pub)
    assert kg["hmac_key"] == str(hmac_key)
    assert _run_cli(monkeypatch, "bundle", "keygen", "--private", str(priv)) == 2
    assert _run_cli(monkeypatch, "bundle", "keygen") == 2
    _ = capsys.readouterr()

    src_dir = tmp_path / "src_data"
    dst_dir = tmp_path / "dst_data"
    src_store = _make_store(src_dir)
    try:
        src_store.remember_detailed(
            "Portable architecture rule for signed bundle transfer.",
            "rule",
            "robin",
            provenance="owner_words",
            write_scope=WriteScope("project", "alpha"),
            client_id="fleet",
        )
    finally:
        src_store.close()

    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(src_dir))
    bundle_path = tmp_path / "alpha.rkbundle"
    assert (
        _run_cli(
            monkeypatch,
            "bundle",
            "export",
            "--out",
            str(bundle_path),
            "--signing-key",
            str(priv),
            "--project",
            "alpha",
            "--json",
        )
        == 0
    )
    exp_out = json.loads(capsys.readouterr().out)
    assert isinstance(exp_out, dict) and bundle_path.exists()

    # Verify succeeds on untouched bundle (and works without DB).
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(tmp_path / "empty_no_db"))
    assert (
        _run_cli(
            monkeypatch,
            "bundle",
            "verify",
            "--bundle",
            str(bundle_path),
            "--verify-key",
            str(pub),
            "--json",
        )
        == 0
    )
    _ = json.loads(capsys.readouterr().out)

    # Import into fresh store with --trust-owner-words.
    dst_store = _make_store(dst_dir)
    dst_store.close()
    monkeypatch.setenv("RECALLKEEPER_DATA_DIR", str(dst_dir))
    assert (
        _run_cli(
            monkeypatch,
            "bundle",
            "import",
            "--bundle",
            str(bundle_path),
            "--verify-key",
            str(pub),
            "--trust-owner-words",
            "--json",
        )
        == 0
    )
    imp_out = json.loads(capsys.readouterr().out)
    assert isinstance(imp_out, dict)

    # Tampered bundle fails verify and import with non-zero exit code.
    tampered = tmp_path / "tampered.rkbundle"
    raw = bytearray(bundle_path.read_bytes())
    raw[-3] ^= 0x01
    tampered.write_bytes(bytes(raw))
    assert (
        _run_cli(
            monkeypatch,
            "bundle",
            "verify",
            "--bundle",
            str(tampered),
            "--verify-key",
            str(pub),
        )
        != 0
    )
    assert (
        _run_cli(
            monkeypatch,
            "bundle",
            "import",
            "--bundle",
            str(tampered),
            "--verify-key",
            str(pub),
        )
        != 0
    )


def test_wave4c_files_have_no_em_or_en_dashes() -> None:
    for path in (
        ROOT / "src" / "recallkeeper_mcp" / "cli.py",
        Path(__file__),
    ):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, path
