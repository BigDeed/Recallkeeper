"""Tests for Wave 4A AES-256-GCM crypto_at_rest and signed .rkbundle bundles."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from recallkeeper_mcp.bundles import (
    BundleVerificationError,
    _canonical_bytes,
    _sign_manifest,
    export_bundle,
    generate_bundle_keypair,
    generate_hmac_key,
    import_bundle,
    verify_bundle,
)
from recallkeeper_mcp.crypto_at_rest import (
    EncryptionKeyError,
    Keyring,
    add_rotation_key,
    decrypt_content,
    encrypt_content,
    generate_key_file,
    is_encrypted,
    load_keyring,
    should_encrypt_sensitivity,
)
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.secrets_guard import SecretFound
from recallkeeper_mcp.store import MemoryStore, content_hash


def _fresh_store(db_path: Path) -> MemoryStore:
    return MemoryStore(
        db_path, EmbeddingService(model_name="disabled", enabled=False, _model=None)
    )


def _synth_secret() -> str:
    return "sk_" + "live_" + "1234567890abcdefghijklmnop"


def test_keyring_generate_load_rotate_and_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", raising=False)
    monkeypatch.delenv("NEURALINK_ENCRYPTION_KEY_FILE", raising=False)
    assert load_keyring() is None

    kf = tmp_path / "enc.key"
    kr1 = generate_key_file(kf)
    assert kr1.active_kid == "k1"
    assert len(kr1.keys["k1"]) == 32
    if os.name != "nt":
        assert (kf.stat().st_mode & 0o077) == 0

    loaded = load_keyring(kf)
    assert loaded == kr1

    old_kr, new_kr = add_rotation_key(kf)
    assert old_kr == kr1
    assert new_kr.active_kid == "k2"
    assert set(new_kr.keys) == {"k1", "k2"}
    assert new_kr.keys["k1"] == kr1.keys["k1"]

    _old2, custom_kr = add_rotation_key(kf, new_kid="prod-2027")
    assert custom_kr.active_kid == "prod-2027"
    with pytest.raises(EncryptionKeyError, match="already exists"):
        add_rotation_key(kf, new_kid="k1")

    # Single raw base64 and hex key formats.
    raw_key = os.urandom(32)
    b64_file = tmp_path / "single.b64"
    b64_file.write_text(base64.b64encode(raw_key).decode("ascii") + "\n", encoding="utf-8")
    hex_file = tmp_path / "single.hex"
    hex_file.write_text(raw_key.hex() + "\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(b64_file, 0o600)
        os.chmod(hex_file, 0o600)
    assert load_keyring(b64_file) == Keyring(active_kid="k1", keys={"k1": raw_key})
    assert load_keyring(hex_file) == Keyring(active_kid="k1", keys={"k1": raw_key})

    # Env var resolution.
    monkeypatch.setenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", str(kf))
    assert load_keyring() == custom_kr


def test_keyring_security_checks_and_sensitivity_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kf = tmp_path / "enc.key"
    kr = generate_key_file(kf)

    if os.name != "nt":
        os.chmod(kf, 0o644)
        with pytest.raises(EncryptionKeyError, match="Insecure permissions"):
            load_keyring(kf)
        os.chmod(kf, 0o600)

        link = tmp_path / "enc-link.key"
        link.symlink_to(kf)
        with pytest.raises(EncryptionKeyError, match="symlink"):
            load_keyring(link)
        with pytest.raises(EncryptionKeyError, match="symlink"):
            generate_key_file(link)
        with pytest.raises(EncryptionKeyError, match="symlink"):
            add_rotation_key(link)

    monkeypatch.delenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", raising=False)
    monkeypatch.delenv("RECALLKEEPER_ENCRYPT_SENSITIVITY", raising=False)
    assert should_encrypt_sensitivity("medical") is False
    assert should_encrypt_sensitivity("medical", keyring=kr) is True
    assert should_encrypt_sensitivity("restricted", keyring=kr) is True
    assert should_encrypt_sensitivity("id", keyring=kr) is True
    assert should_encrypt_sensitivity("normal", keyring=kr) is False

    monkeypatch.setenv("RECALLKEEPER_ENCRYPT_SENSITIVITY", "all")
    assert should_encrypt_sensitivity("normal", keyring=kr) is True
    monkeypatch.setenv("RECALLKEEPER_ENCRYPT_SENSITIVITY", "confidential,medical")
    assert should_encrypt_sensitivity("confidential", keyring=kr) is True
    assert should_encrypt_sensitivity("id", keyring=kr) is False


def test_aes_gcm_encrypt_decrypt_idempotency_rewrap_and_tamper(tmp_path: Path) -> None:
    kf = tmp_path / "enc.key"
    kr1 = generate_key_file(kf, kid="k1")
    secret_note = "Diagnosis note for unit test."

    assert decrypt_content(secret_note, memory_id="m1", keyring=kr1) == secret_note
    assert is_encrypted(secret_note) is False

    ct1 = encrypt_content(secret_note, memory_id="m1", keyring=kr1)
    assert is_encrypted(ct1) is True
    assert ct1.startswith("rkenc:v1:k1:")
    assert secret_note not in ct1
    assert decrypt_content(ct1, memory_id="m1", keyring=kr1) == secret_note

    # Idempotent under active kid.
    assert encrypt_content(ct1, memory_id="m1", keyring=kr1) == ct1

    # Rotate key: old envelope still decrypts, encrypt_content re-wraps to k2.
    _old, kr2 = add_rotation_key(kf)
    assert decrypt_content(ct1, memory_id="m1", keyring=kr2) == secret_note
    ct2 = encrypt_content(ct1, memory_id="m1", keyring=kr2)
    assert ct2.startswith("rkenc:v1:k2:")
    assert decrypt_content(ct2, memory_id="m1", keyring=kr2) == secret_note

    # AAD row-swap rejected on both decrypt and idempotent encrypt.
    with pytest.raises(EncryptionKeyError, match="authentication"):
        decrypt_content(ct2, memory_id="m2", keyring=kr2)
    with pytest.raises(EncryptionKeyError, match="authentication"):
        encrypt_content(ct2, memory_id="m2", keyring=kr2)

    # Wrong key / missing kid rejected.
    wrong_kr = Keyring(active_kid="k2", keys={"k2": os.urandom(32)})
    with pytest.raises(EncryptionKeyError, match="authentication"):
        decrypt_content(ct2, memory_id="m1", keyring=wrong_kr)
    only_k2 = Keyring(active_kid="k2", keys={"k2": kr2.keys["k2"]})
    with pytest.raises(EncryptionKeyError, match="not found"):
        decrypt_content(ct1, memory_id="m1", keyring=only_k2)

    # 1-byte ciphertext tamper rejected.
    prefix, _, b64_blob = ct2.rpartition(":")
    raw = bytearray(base64.urlsafe_b64decode(b64_blob.encode("ascii")))
    raw[-1] ^= 0x01
    tampered = f"{prefix}:{base64.urlsafe_b64encode(bytes(raw)).decode('ascii')}"
    with pytest.raises(EncryptionKeyError, match="authentication"):
        decrypt_content(tampered, memory_id="m1", keyring=kr2)

    # Malformed envelope and non-base64 trailing characters rejected.
    with pytest.raises(EncryptionKeyError, match="Malformed"):
        decrypt_content("rkenc:v1:k1", memory_id="m1", keyring=kr1)
    with pytest.raises(EncryptionKeyError, match="Malformed"):
        decrypt_content(ct2 + "!", memory_id="m1", keyring=kr2)
    with pytest.raises(EncryptionKeyError, match="Malformed"):
        decrypt_content(ct2 + " ", memory_id="m1", keyring=kr2)


@pytest.mark.parametrize(
    "algorithm",
    ["hybrid-mldsa87-ed25519", "mldsa87", "ed25519", "hmac-sha256"],
)
def test_bundle_round_trip_tamper_and_policy(
    store: MemoryStore, tmp_path: Path, algorithm: str
) -> None:
    if algorithm != "hmac-sha256":
        suffix = "json" if algorithm == "hybrid-mldsa87-ed25519" else "pem"
        sign_key = tmp_path / f"sign.{suffix}"
        verify_key = tmp_path / f"verify.{suffix}"
        other_sign = tmp_path / f"other_sign.{suffix}"
        other_verify = tmp_path / f"other_verify.{suffix}"
        meta = generate_bundle_keypair(sign_key, verify_key, algorithm=algorithm)
        assert meta["algorithm"] == algorithm
        generate_bundle_keypair(other_sign, other_verify, algorithm=algorithm)
        if os.name != "nt":
            assert (sign_key.stat().st_mode & 0o077) == 0
            assert (verify_key.stat().st_mode & 0o777) == 0o644
    else:
        sign_key = tmp_path / "hmac.key"
        verify_key = sign_key
        other_sign = tmp_path / "other_hmac.key"
        other_verify = other_sign
        generate_hmac_key(sign_key)
        generate_hmac_key(other_sign)
        if os.name != "nt":
            assert (sign_key.stat().st_mode & 0o077) == 0

    cedar = store.add_entity("Cedar Service", "thing", aliases=["cedar"])["id"]
    maple = store.add_entity("Maple DB", "thing", aliases=["maple"])["id"]
    m1 = store.remember(
        "Cedar Service uses Maple DB in alpha.",
        "fact",
        "juno",
        entities=[cedar, maple],
        write_scope=WriteScope(scope="project", key="alpha"),
        valid_from="2026-01-01",
    )
    store.add_entity_relation(cedar, "depends_on", maple, memory_id=m1, client_id="fleet")
    store.remember(
        "Always run smoke checks before deploy.",
        "rule",
        "juno",
        provenance="owner_words",
        source_ref="chat-1",
    )

    bundle_path = tmp_path / f"export-{algorithm}.rkbundle"
    summary = export_bundle(store, bundle_path, signing_key_path=sign_key)
    assert summary["algorithm"] == algorithm
    assert summary["counts"]["memories"] == 2
    assert summary["counts"]["entities"] == 2
    assert summary["counts"]["entity_relations"] == 2

    verified = verify_bundle(bundle_path, verify_key_path=verify_key)
    assert verified["valid"] is True
    assert verified["algorithm"] == algorithm

    # Wrong verify key fails closed.
    with pytest.raises(BundleVerificationError):
        verify_bundle(bundle_path, verify_key_path=other_verify)

    # Algorithm mismatch fails closed.
    alt_key = tmp_path / "alt.key"
    if algorithm != "hmac-sha256":
        generate_hmac_key(alt_key)
    else:
        _alt_priv = tmp_path / "alt_priv.json"
        meta_default = generate_bundle_keypair(_alt_priv, alt_key)
        assert meta_default["algorithm"] == "hybrid-mldsa87-ed25519"
    with pytest.raises(BundleVerificationError, match="algorithm"):
        verify_bundle(bundle_path, verify_key_path=alt_key)

    # 1-byte tamper rejected.
    raw_doc = json.loads(bundle_path.read_text(encoding="utf-8"))
    raw_doc["payload"]["memories"][0]["content"] += "!"
    tampered_path = tmp_path / f"tampered-{algorithm}.rkbundle"
    tampered_path.write_text(json.dumps(raw_doc), encoding="utf-8")
    with pytest.raises(BundleVerificationError, match="payload_sha256"):
        verify_bundle(tampered_path, verify_key_path=verify_key)

    # Swapped content_hash even when re-signed with a valid key is rejected.
    swapped_doc = json.loads(bundle_path.read_text(encoding="utf-8"))
    swapped_doc["payload"]["memories"][0]["content_hash"] = content_hash("different text")
    swapped_bytes = _canonical_bytes(swapped_doc["payload"])
    swapped_doc["manifest"]["payload_sha256"] = hashlib.sha256(swapped_bytes).hexdigest()
    swapped_doc["manifest"]["payload_sha384"] = hashlib.sha384(swapped_bytes).hexdigest()
    from recallkeeper_mcp.bundles import _detect_signing_key

    alg_loaded, sk_loaded = _detect_signing_key(sign_key)
    swapped_doc["signature"] = _sign_manifest(alg_loaded, sk_loaded, swapped_doc["manifest"])
    swapped_path = tmp_path / f"swapped-{algorithm}.rkbundle"
    swapped_path.write_text(json.dumps(swapped_doc), encoding="utf-8")
    with pytest.raises(BundleVerificationError, match="content_hash"):
        verify_bundle(swapped_path, verify_key_path=verify_key)

    # Import with trust_owner_words=False downgrades owner_words rule to imported note.
    target_db = tmp_path / f"target-{algorithm}.db"
    target = _fresh_store(target_db)
    try:
        imp1 = import_bundle(
            target, bundle_path, verify_key_path=verify_key, trust_owner_words=False
        )
        assert imp1["memories_imported"] == 2
        assert imp1["entities_imported"] == 2
        # "uses" is auto-extracted on remember_detailed; "depends_on" is imported explicitly.
        assert imp1["relations_imported"] == 1
        assert imp1["relations_skipped"] == 1
        assert imp1["owner_words_downgraded"] == 1

        rows = target.recall("smoke checks", viewer="juno", client_id="fleet")
        assert rows[0]["provenance"] == "imported"
        assert rows[0]["kind"] == "note"

        nbrs = target.entity_neighbors("Cedar Service", hops=1, viewer="juno", client_id="fleet")
        assert {n["relation"] for n in nbrs} == {"uses", "depends_on"}

        # Idempotent second import.
        imp2 = import_bundle(
            target, bundle_path, verify_key_path=verify_key, trust_owner_words=False
        )
        assert imp2["memories_imported"] == 0
        assert imp2["memories_skipped"] == 2
        assert imp2["relations_imported"] == 0
        assert imp2["relations_skipped"] == 2
        assert imp2["entities_reused"] == 2
    finally:
        target.close()

    # Import with trust_owner_words=True preserves rule + owner_words.
    trusted_target = _fresh_store(tmp_path / f"trusted-{algorithm}.db")
    try:
        imp_t = import_bundle(
            trusted_target, bundle_path, verify_key_path=verify_key, trust_owner_words=True
        )
        assert imp_t["owner_words_downgraded"] == 0
        rows_t = trusted_target.recall("smoke checks", viewer="juno", client_id="fleet")
        assert rows_t[0]["provenance"] == "owner_words"
        assert rows_t[0]["kind"] == "rule"
    finally:
        trusted_target.close()


def test_bundle_dlp_blocks_before_write_and_symlinks_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_path = tmp_path / "hmac.key"
    generate_hmac_key(key_path)

    if os.name != "nt":
        link = tmp_path / "link.rkbundle"
        link.symlink_to(key_path)
        with pytest.raises(BundleVerificationError, match="symlink"):
            verify_bundle(link, verify_key_path=key_path)
        with pytest.raises(BundleVerificationError, match="symlink"):
            generate_hmac_key(link)
        os.chmod(key_path, 0o644)
        perm_bundle = tmp_path / "perm.rkbundle"
        perm_bundle.write_text(
            json.dumps(
                {
                    "format": "rkbundle",
                    "version": 1,
                    "manifest": {"algorithm": "hmac-sha256", "payload_sha256": "x", "counts": {}},
                    "signature": "AAAA",
                    "payload": {"memories": [], "entities": [], "entity_relations": []},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(BundleVerificationError, match="Insecure permissions"):
            verify_bundle(perm_bundle, verify_key_path=key_path)
        os.chmod(key_path, 0o600)

    # Construct a signed bundle containing a synthetic secret and verify 0 rows written.
    secret_text = f"Token is {_synth_secret()}"
    payload = {
        "memories": [
            {
                "id": "m-secret",
                "content": secret_text,
                "content_hash": content_hash(secret_text),
                "kind": "note",
                "source_bot": "juno",
                "tags": [],
                "subject": None,
                "provenance": "bot_inferred",
                "source_ref": None,
                "event_date": None,
                "sensitivity": "normal",
                "scope": "shared",
                "scope_key": None,
                "expires_at": None,
                "created_at": "2027-01-01T00:00:00Z",
                "superseded_by": None,
                "valid_from": None,
                "valid_until": None,
                "entities": [],
            }
        ],
        "entities": [
            {"id": "e-should-not-write", "name": "Ghost Entity", "type": "thing", "aliases": []}
        ],
        "entity_relations": [],
    }
    manifest = {
        "created_at": "2027-01-01T00:00:00Z",
        "project": None,
        "include_superseded": False,
        "algorithm": "hmac-sha256",
        "payload_sha256": hashlib.sha256(_canonical_bytes(payload)).hexdigest(),
        "counts": {"memories": 1, "entities": 1, "entity_relations": 0},
    }
    from recallkeeper_mcp.bundles import _detect_signing_key

    alg, sk = _detect_signing_key(key_path)
    doc = {
        "format": "rkbundle",
        "version": 1,
        "manifest": manifest,
        "signature": _sign_manifest(alg, sk, manifest),
        "payload": payload,
    }
    bad_bundle = tmp_path / "secret.rkbundle"
    bad_bundle.write_text(json.dumps(doc), encoding="utf-8")

    target = _fresh_store(tmp_path / "dlp-target.db")
    try:
        with pytest.raises(SecretFound):
            import_bundle(target, bad_bundle, verify_key_path=key_path)
        assert target.recall("", viewer="juno", client_id="fleet") == []
        assert not any(
            e["name"] == "Ghost Entity" for e in target.list_entities(viewer="juno", client_id="fleet")
        )
    finally:
        target.close()

    # Export transparently decrypts rkenc:v1: rows when keyring env var is set.
    kf = tmp_path / "enc.key"
    kr = generate_key_file(kf)
    monkeypatch.setenv("RECALLKEEPER_ENCRYPTION_KEY_FILE", str(kf))
    src = _fresh_store(tmp_path / "enc-src.db")
    try:
        mid = src.remember("placeholder text", "fact", "juno")
        enc = encrypt_content("Decrypted bundle fact.", memory_id=mid, keyring=kr)
        with src._hold_write_lock():
            with src._write_transaction():
                src._conn.execute("UPDATE memories SET content = ? WHERE id = ?", (enc, mid))
        out = tmp_path / "decrypted.rkbundle"
        export_bundle(src, out, signing_key_path=key_path)
        bundle_doc = json.loads(out.read_text(encoding="utf-8"))
        assert bundle_doc["payload"]["memories"][0]["content"] == "Decrypted bundle fact."
    finally:
        src.close()


def test_bundle_fake_pg_store_compat(tmp_path: Path) -> None:
    class _FakePgStore:
        db_path = None

        def __init__(self) -> None:
            self.memories: dict[str, dict[str, Any]] = {
                "pm1": {
                    "id": "pm1",
                    "content": "PG memory fact.",
                    "kind": "fact",
                    "source_bot": "juno",
                    "tags": ["pg"],
                    "subject": "pg",
                    "provenance": "bot_inferred",
                    "source_ref": None,
                    "event_date": None,
                    "sensitivity": "normal",
                    "scope": "project",
                    "scope_key": "alpha",
                    "expires_at": None,
                    "created_at": "2027-01-01T00:00:00Z",
                    "superseded_by": None,
                    "valid_from": None,
                    "valid_until": None,
                }
            }
            self.entities: dict[str, dict[str, Any]] = {
                "pe1": {"id": "pe1", "name": "PG Entity", "type": "thing", "aliases": []}
            }
            self.relations: list[dict[str, Any]] = []
            self.imported_calls: list[dict[str, Any]] = []

        def _can_view(self, _row: Any, _viewer: Any, _client_id: str) -> bool:
            return True

        def _fetchall(self, sql: str, _params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
            if "FROM memories" in sql:
                return list(self.memories.values())
            if "FROM memory_entities" in sql:
                return [{"memory_id": "pm1", "entity_id": "pe1"}]
            if "FROM entities" in sql:
                return list(self.entities.values())
            if "FROM entity_relations" in sql:
                return list(self.relations)
            return []

        def _fetchone(self, _sql: str, _params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
            return None

        def list_entities(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return []

        def add_entity(self, name: str, etype: str, aliases: Any, desc: str, **_kw: Any) -> dict[str, Any]:
            eid = "new-" + name.lower().replace(" ", "-")
            self.entities[eid] = {"id": eid, "name": name, "type": etype, "aliases": aliases, "description": desc}
            return {"id": eid}

        def remember_detailed(self, **kwargs: Any) -> dict[str, Any]:
            self.imported_calls.append(kwargs)
            return {"id": "imp-1", "duplicate": False}

        def add_entity_relation(self, *_args: Any, **_kwargs: Any) -> str:
            return "rel-1"

    key_path = tmp_path / "pg-hmac.key"
    generate_hmac_key(key_path)
    pg_src = _FakePgStore()
    out = tmp_path / "pg.rkbundle"
    exp = export_bundle(pg_src, out, signing_key_path=key_path, project="alpha")
    assert exp["counts"] == {"memories": 1, "entities": 1, "entity_relations": 0}

    pg_dst = _FakePgStore()
    imp = import_bundle(pg_dst, out, verify_key_path=key_path)
    assert imp["memories_imported"] == 1
    assert pg_dst.imported_calls[0]["write_scope"] == WriteScope(scope="project", key="alpha")


def test_wave4a_files_have_no_em_or_en_dashes() -> None:
    root = Path(__file__).resolve().parents[1]
    for rel in (
        "src/recallkeeper_mcp/crypto_at_rest.py",
        "src/recallkeeper_mcp/bundles.py",
        "tests/test_v120_wave4_crypto_bundles.py",
    ):
        text = (root / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, rel


def _sign_payload(key_path: Path, payload: dict[str, Any], out_path: Path) -> Path:
    from recallkeeper_mcp.bundles import _detect_signing_key

    manifest = {
        "created_at": "2027-01-01T00:00:00Z",
        "project": None,
        "include_superseded": False,
        "algorithm": "hmac-sha256",
        "payload_sha256": hashlib.sha256(_canonical_bytes(payload)).hexdigest(),
        "counts": {
            "memories": len(payload["memories"]),
            "entities": len(payload["entities"]),
            "entity_relations": len(payload["entity_relations"]),
        },
    }
    alg, sk = _detect_signing_key(key_path)
    doc = {
        "format": "rkbundle",
        "version": 1,
        "manifest": manifest,
        "signature": _sign_manifest(alg, sk, manifest),
        "payload": payload,
    }
    out_path.write_text(json.dumps(doc), encoding="utf-8")
    return out_path


def _base_mem(mid: str, content: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": mid,
        "content": content,
        "content_hash": content_hash(content),
        "kind": "note",
        "source_bot": "juno",
        "tags": [],
        "subject": None,
        "provenance": "bot_inferred",
        "source_ref": None,
        "event_date": None,
        "sensitivity": "normal",
        "scope": "shared",
        "scope_key": None,
        "expires_at": None,
        "created_at": "2027-01-01T00:00:00Z",
        "superseded_by": None,
        "valid_from": None,
        "valid_until": None,
        "entities": [],
    }
    row.update(overrides)
    return row


def test_bundle_prewrite_dlp_tags_entities_and_scope_fail_closed(tmp_path: Path) -> None:
    key_path = tmp_path / "hmac.key"
    generate_hmac_key(key_path)
    sec = _synth_secret()

    # W4A-1a: secret in memory tags blocks before entity writes.
    tag_bundle = _sign_payload(
        key_path,
        {
            "memories": [_base_mem("m-tag", "Clean text.", tags=[sec])],
            "entities": [
                {"id": "e1", "name": "Ghost Tag Entity", "type": "thing", "aliases": []}
            ],
            "entity_relations": [],
        },
        tmp_path / "tag-secret.rkbundle",
    )
    # W4A-1b: clean entity #1 + secret in entity #2 description blocks before entity #1 write.
    ent_bundle = _sign_payload(
        key_path,
        {
            "memories": [_base_mem("m-ok", "Clean memory.")],
            "entities": [
                {"id": "e1", "name": "Clean First Entity", "type": "thing", "aliases": []},
                {
                    "id": "e2",
                    "name": "Leaky Second Entity",
                    "type": "thing",
                    "aliases": [],
                    "description": f"key {sec}",
                },
            ],
            "entity_relations": [],
        },
        tmp_path / "ent-secret.rkbundle",
    )
    # W4A-2: incomplete / unknown / mismatched scopes fail closed before any write.
    bad_scope_bundles = [
        _sign_payload(
            key_path,
            {
                "memories": [_base_mem("m-p", "Project note.", scope="project", scope_key=None)],
                "entities": [{"id": "e1", "name": "No Leak Proj", "type": "thing", "aliases": []}],
                "entity_relations": [],
            },
            tmp_path / "bad-proj.rkbundle",
        ),
        _sign_payload(
            key_path,
            {
                "memories": [
                    _base_mem("m-u", "Vault note.", scope="restricted_vault", scope_key="v1")
                ],
                "entities": [{"id": "e1", "name": "No Leak Unk", "type": "thing", "aliases": []}],
                "entity_relations": [],
            },
            tmp_path / "bad-unk.rkbundle",
        ),
        _sign_payload(
            key_path,
            {
                "memories": [_base_mem("m-s", "Shared note.", scope="shared", scope_key="oops")],
                "entities": [{"id": "e1", "name": "No Leak Shr", "type": "thing", "aliases": []}],
                "entity_relations": [],
            },
            tmp_path / "bad-shr.rkbundle",
        ),
    ]

    target = _fresh_store(tmp_path / "strict-target.db")
    try:
        with pytest.raises(SecretFound):
            import_bundle(target, tag_bundle, verify_key_path=key_path)
        with pytest.raises(SecretFound):
            import_bundle(target, ent_bundle, verify_key_path=key_path)
        for bad_path in bad_scope_bundles:
            with pytest.raises(BundleVerificationError, match="scope"):
                import_bundle(target, bad_path, verify_key_path=key_path)

        assert target.recall("", viewer="juno", client_id="fleet") == []
        names = {e["name"] for e in target.list_entities(viewer="juno", client_id="fleet")}
        for forbidden in (
            "Ghost Tag Entity",
            "Clean First Entity",
            "Leaky Second Entity",
            "No Leak Proj",
            "No Leak Unk",
            "No Leak Shr",
        ):
            assert forbidden not in names
    finally:
        target.close()
