"""Signed portable knowledge bundles (.rkbundle) using Ed25519 or HMAC-SHA256.

Bundles export decrypted visible memories, linked entities, and backing-memory
entity_relations into canonical JSON signed over a manifest carrying
payload_sha256, per-section counts, and algorithm. Every memory record also
carries its normalized content_hash.

Verification and secret screening run strictly before any store mutation on
import, and owner_words provenance is downgraded to imported unless the caller
explicitly passes trust_owner_words=True.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from recallkeeper_mcp.crypto_at_rest import (
    EncryptionKeyError,
    _atomic_write_bytes,
    _decode_key_material,
    _read_secure_bytes,
    decrypt_content,
    is_encrypted,
)
from recallkeeper_mcp.scopes import WriteScope, parse_project
from recallkeeper_mcp.secrets_guard import check_no_secrets
from recallkeeper_mcp.store import content_hash

_BUNDLE_FORMAT = "rkbundle"
_BUNDLE_VERSION = 1
_ALG_ED25519 = "ed25519"
_ALG_HMAC = "hmac-sha256"
_KEY_BYTES = 32


class BundleVerificationError(ValueError):
    """Raised when a bundle or signing/verification key fails validation."""


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _is_pg_store(store: Any) -> bool:
    return getattr(store, "db_path", None) is None and callable(
        getattr(store, "_fetchall", None)
    )


def _tags_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(t) for t in parsed if str(t).strip()]
        except json.JSONDecodeError:
            pass
        return [t.strip() for t in stripped.split(",") if t.strip()]
    if isinstance(raw, (list, tuple)):
        return [str(t) for t in raw if str(t).strip()]
    return []


def _aliases_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(a) for a in parsed if str(a).strip()]
        except json.JSONDecodeError:
            pass
        return []
    if isinstance(raw, (list, tuple)):
        return [str(a) for a in raw if str(a).strip()]
    return []


def _opt_str(row: dict[str, Any], key: str) -> str | None:
    val = row.get(key)
    if val is None:
        return None
    text = str(val)
    return text if text != "" else None


def _detect_signing_key(path: Path) -> tuple[str, Ed25519PrivateKey | bytes]:
    raw, _mode = _read_secure_bytes(
        Path(path), check_mode=True, error_cls=BundleVerificationError
    )
    stripped = raw.strip()
    if stripped.startswith(b"-----BEGIN "):
        try:
            loaded = serialization.load_pem_private_key(stripped, password=None)
        except Exception as exc:
            raise BundleVerificationError(
                f"Invalid PEM private key at {path}: {exc}"
            ) from None
        if not isinstance(loaded, Ed25519PrivateKey):
            raise BundleVerificationError(
                f"Signing key at {path} must be an Ed25519 private key."
            )
        return _ALG_ED25519, loaded
    try:
        key_bytes = _decode_key_material(stripped.decode("utf-8"))
    except (UnicodeDecodeError, EncryptionKeyError) as exc:
        raise BundleVerificationError(
            f"Invalid HMAC signing key at {path}: {exc}"
        ) from None
    return _ALG_HMAC, key_bytes


def _detect_verify_key(path: Path) -> tuple[str, Ed25519PublicKey | bytes]:
    target = Path(path)
    raw, mode = _read_secure_bytes(
        target, check_mode=False, error_cls=BundleVerificationError
    )
    stripped = raw.strip()
    if stripped.startswith(b"-----BEGIN "):
        try:
            loaded = serialization.load_pem_public_key(stripped)
        except Exception as exc:
            raise BundleVerificationError(
                f"Invalid PEM public key at {target}: {exc}"
            ) from None
        if not isinstance(loaded, Ed25519PublicKey):
            raise BundleVerificationError(
                f"Verification key at {target} must be an Ed25519 public key."
            )
        return _ALG_ED25519, loaded
    if os.name != "nt" and (mode & 0o077) != 0:
        raise BundleVerificationError(
            f"Insecure permissions on HMAC key {target}; expected owner-only (0600)."
        )
    try:
        key_bytes = _decode_key_material(stripped.decode("utf-8"))
    except (UnicodeDecodeError, EncryptionKeyError) as exc:
        raise BundleVerificationError(
            f"Invalid HMAC verification key at {target}: {exc}"
        ) from None
    return _ALG_HMAC, key_bytes


def generate_bundle_keypair(private_key_path: Path, public_key_path: Path) -> None:
    """Generate an Ed25519 PEM keypair atomically (0600 private, 0644 public on POSIX)."""
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    _atomic_write_bytes(
        Path(private_key_path), priv_pem, mode=0o600, error_cls=BundleVerificationError
    )
    _atomic_write_bytes(
        Path(public_key_path), pub_pem, mode=0o644, error_cls=BundleVerificationError
    )


def generate_hmac_key(key_path: Path) -> None:
    """Generate a 32-byte base64 HMAC-SHA256 key atomically with 0600 on POSIX."""
    payload = base64.b64encode(os.urandom(_KEY_BYTES)) + b"\n"
    _atomic_write_bytes(
        Path(key_path), payload, mode=0o600, error_cls=BundleVerificationError
    )


def _load_bundle_rows(
    store: Any, *, include_superseded: bool
) -> tuple[list[dict[str, Any]], dict[str, list[str]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    where = "forgotten_at IS NULL AND hidden_by IS NULL"
    if not include_superseded:
        where += " AND superseded_by IS NULL"
    mem_sql = f"SELECT * FROM memories WHERE {where} ORDER BY created_at, id"
    link_sql = "SELECT memory_id, entity_id FROM memory_entities ORDER BY memory_id, entity_id"
    ent_sql = "SELECT * FROM entities ORDER BY id"
    rel_sql = "SELECT * FROM entity_relations ORDER BY created_at, id"

    links_map: dict[str, list[str]] = {}
    entities_map: dict[str, dict[str, Any]] = {}
    rel_rows: list[dict[str, Any]] = []

    if _is_pg_store(store):
        mem_rows = [dict(r) for r in store._fetchall(mem_sql)]
        try:
            for lr in store._fetchall(link_sql):
                ld = dict(lr)
                mid = str(ld.get("memory_id") or "")
                eid = str(ld.get("entity_id") or "")
                if mid and eid:
                    links_map.setdefault(mid, []).append(eid)
        except Exception:
            pass
        try:
            for er in store._fetchall(ent_sql):
                ed = dict(er)
                eid = str(ed.get("id") or "")
                if eid:
                    entities_map[eid] = ed
        except Exception:
            pass
        try:
            rel_rows = [dict(rr) for rr in store._fetchall(rel_sql)]
        except Exception:
            rel_rows = []
        return mem_rows, links_map, entities_map, rel_rows

    with store._read_scope():
        mem_rows = [dict(r) for r in store._conn.execute(mem_sql).fetchall()]
        for lr in store._conn.execute(link_sql).fetchall():
            mid = str(lr["memory_id"] or "")
            eid = str(lr["entity_id"] or "")
            if mid and eid:
                links_map.setdefault(mid, []).append(eid)
        for er in store._conn.execute(ent_sql).fetchall():
            ed = dict(er)
            eid = str(ed.get("id") or "")
            if eid:
                entities_map[eid] = ed
        try:
            rel_rows = [dict(rr) for rr in store._conn.execute(rel_sql).fetchall()]
        except Exception:
            rel_rows = []
    return mem_rows, links_map, entities_map, rel_rows


def _sign_manifest(
    alg: str, key: Ed25519PrivateKey | bytes, manifest: dict[str, Any]
) -> str:
    msg = _canonical_bytes(manifest)
    if alg == _ALG_ED25519:
        assert isinstance(key, Ed25519PrivateKey)
        sig = key.sign(msg)
    elif alg == _ALG_HMAC:
        assert isinstance(key, bytes)
        sig = hmac.new(key, msg, hashlib.sha256).digest()
    else:
        raise BundleVerificationError(f"Unsupported signing algorithm: {alg!r}")
    return base64.b64encode(sig).decode("ascii")


def _verify_signature(
    alg: str, key: Ed25519PublicKey | bytes, manifest: dict[str, Any], signature_b64: str
) -> None:
    try:
        sig = base64.b64decode(signature_b64.encode("ascii"), validate=True)
    except (ValueError, binascii.Error, UnicodeEncodeError):
        raise BundleVerificationError("Bundle signature is not valid base64.") from None
    msg = _canonical_bytes(manifest)
    if alg == _ALG_ED25519:
        if not isinstance(key, Ed25519PublicKey):
            raise BundleVerificationError("Verification key does not match ed25519.")
        try:
            key.verify(sig, msg)
        except InvalidSignature:
            raise BundleVerificationError("Ed25519 bundle signature verification failed.") from None
    elif alg == _ALG_HMAC:
        if not isinstance(key, bytes):
            raise BundleVerificationError("Verification key does not match hmac-sha256.")
        expected = hmac.new(key, msg, hashlib.sha256).digest()
        if not hmac.compare_digest(expected, sig):
            raise BundleVerificationError("HMAC-SHA256 bundle signature verification failed.")
    else:
        raise BundleVerificationError(f"Unsupported bundle algorithm: {alg!r}")


def export_bundle(
    store: Any,
    out_path: Path,
    *,
    signing_key_path: Path,
    project: str | None = None,
    client_id: str = "fleet",
    include_superseded: bool = False,
) -> dict[str, Any]:
    """Export visible memories, entities, and relations to a signed .rkbundle file."""
    target = Path(out_path)
    alg, signing_key = _detect_signing_key(Path(signing_key_path))
    project_slug = parse_project(project) if project is not None and str(project).strip() else None

    mem_rows, links_map, entities_map, rel_rows = _load_bundle_rows(
        store, include_superseded=include_superseded
    )
    can_view = getattr(store, "_can_view", None)

    exported_memories: list[dict[str, Any]] = []
    exported_mem_ids: set[str] = set()
    needed_entity_ids: set[str] = set()

    for row in mem_rows:
        if callable(can_view) and not can_view(row, None, client_id):
            continue
        row_scope = str(row.get("scope") or "shared")
        row_scope_key = _opt_str(row, "scope_key")
        if project_slug is not None and (
            row_scope != "project" or row_scope_key != project_slug
        ):
            continue
        mem_id = str(row.get("id") or "")
        if not mem_id:
            continue
        raw_content = str(row.get("content") or "")
        plaintext = (
            decrypt_content(raw_content, memory_id=mem_id)
            if is_encrypted(raw_content)
            else raw_content
        )
        linked_ids = sorted(set(links_map.get(mem_id, [])))
        needed_entity_ids.update(linked_ids)
        exported_mem_ids.add(mem_id)
        exported_memories.append(
            {
                "id": mem_id,
                "content": plaintext,
                "content_hash": content_hash(plaintext),
                "kind": str(row.get("kind") or "note"),
                "source_bot": str(row.get("source_bot") or "system"),
                "tags": sorted(set(_tags_list(row.get("tags")))),
                "subject": _opt_str(row, "subject"),
                "provenance": str(row.get("provenance") or "bot_inferred"),
                "source_ref": _opt_str(row, "source_ref"),
                "event_date": _opt_str(row, "event_date"),
                "sensitivity": str(row.get("sensitivity") or "normal"),
                "scope": row_scope,
                "scope_key": row_scope_key,
                "expires_at": _opt_str(row, "expires_at"),
                "created_at": str(row.get("created_at") or ""),
                "superseded_by": _opt_str(row, "superseded_by"),
                "valid_from": _opt_str(row, "valid_from"),
                "valid_until": _opt_str(row, "valid_until"),
                "entities": linked_ids,
            }
        )

    exported_relations: list[dict[str, Any]] = []
    for rel in rel_rows:
        mid = _opt_str(rel, "memory_id")
        if mid is None or mid not in exported_mem_ids:
            continue
        src = str(rel.get("source_entity") or "")
        tgt = str(rel.get("target_entity") or "")
        pred = str(rel.get("relation") or "")
        if not src or not tgt or not pred:
            continue
        needed_entity_ids.add(src)
        needed_entity_ids.add(tgt)
        exported_relations.append(
            {
                "id": str(rel.get("id") or ""),
                "source_entity": src,
                "relation": pred,
                "target_entity": tgt,
                "memory_id": mid,
                "valid_from": _opt_str(rel, "valid_from"),
                "valid_until": _opt_str(rel, "valid_until"),
                "weight": float(rel.get("weight") or 1.0),
                "created_at": str(rel.get("created_at") or ""),
            }
        )

    exported_entities: list[dict[str, Any]] = []
    for eid in sorted(needed_entity_ids):
        ed = entities_map.get(eid)
        if ed is None:
            continue
        exported_entities.append(
            {
                "id": eid,
                "name": str(ed.get("name") or eid),
                "type": str(ed.get("type") or "thing"),
                "aliases": sorted(set(_aliases_list(ed.get("aliases")))),
                "description": str(ed.get("description") or ""),
            }
        )

    payload = {
        "memories": exported_memories,
        "entities": exported_entities,
        "entity_relations": exported_relations,
    }
    payload_sha256 = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    counts = {
        "memories": len(exported_memories),
        "entities": len(exported_entities),
        "entity_relations": len(exported_relations),
    }
    manifest = {
        "created_at": _utc_now_iso(),
        "project": project_slug,
        "include_superseded": bool(include_superseded),
        "algorithm": alg,
        "payload_sha256": payload_sha256,
        "counts": counts,
    }
    signature = _sign_manifest(alg, signing_key, manifest)
    bundle = {
        "format": _BUNDLE_FORMAT,
        "version": _BUNDLE_VERSION,
        "manifest": manifest,
        "signature": signature,
        "payload": payload,
    }
    _atomic_write_bytes(
        target,
        _canonical_bytes(bundle) + b"\n",
        mode=0o600,
        error_cls=BundleVerificationError,
    )
    return {
        "path": str(target),
        "algorithm": alg,
        "payload_sha256": payload_sha256,
        "counts": counts,
    }


def _verify_bundle_full(
    bundle_path: Path, *, verify_key_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_bytes, _mode = _read_secure_bytes(
        Path(bundle_path), check_mode=False, error_cls=BundleVerificationError
    )
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise BundleVerificationError(f"Bundle {bundle_path} is not valid JSON.") from None
    if not isinstance(doc, dict):
        raise BundleVerificationError("Bundle root must be a JSON object.")
    if doc.get("format") != _BUNDLE_FORMAT or doc.get("version") != _BUNDLE_VERSION:
        raise BundleVerificationError("Unsupported bundle format or version.")
    manifest = doc.get("manifest")
    payload = doc.get("payload")
    signature = doc.get("signature")
    if (
        not isinstance(manifest, dict)
        or not isinstance(payload, dict)
        or not isinstance(signature, str)
    ):
        raise BundleVerificationError("Bundle is missing manifest, payload, or signature.")

    alg, verify_key = _detect_verify_key(Path(verify_key_path))
    manifest_alg = manifest.get("algorithm")
    if manifest_alg != alg:
        raise BundleVerificationError(
            f"Bundle algorithm {manifest_alg!r} does not match verify key ({alg!r})."
        )
    _verify_signature(alg, verify_key, manifest, signature)

    expected_sha = manifest.get("payload_sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        raise BundleVerificationError("Bundle manifest is missing payload_sha256.")
    actual_sha = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    if not hmac.compare_digest(expected_sha, actual_sha):
        raise BundleVerificationError("Bundle payload_sha256 mismatch.")

    memories = payload.get("memories")
    entities = payload.get("entities")
    relations = payload.get("entity_relations")
    if (
        not isinstance(memories, list)
        or not isinstance(entities, list)
        or not isinstance(relations, list)
    ):
        raise BundleVerificationError("Bundle payload sections must be lists.")

    expected_counts = manifest.get("counts")
    actual_counts = {
        "memories": len(memories),
        "entities": len(entities),
        "entity_relations": len(relations),
    }
    if not isinstance(expected_counts, dict) or expected_counts != actual_counts:
        raise BundleVerificationError("Bundle manifest counts do not match payload.")

    for idx, mem in enumerate(memories):
        if not isinstance(mem, dict):
            raise BundleVerificationError(f"Bundle memory[{idx}] must be an object.")
        content = mem.get("content")
        rec_hash = mem.get("content_hash")
        rec_id = mem.get("id")
        if (
            not isinstance(rec_id, str)
            or not isinstance(content, str)
            or not isinstance(rec_hash, str)
        ):
            raise BundleVerificationError(
                f"Bundle memory[{idx}] is missing id, content, or content_hash."
            )
        if not hmac.compare_digest(rec_hash, content_hash(content)):
            raise BundleVerificationError(
                f"Bundle memory[{idx}] content_hash mismatch."
            )
    return manifest, payload


def verify_bundle(bundle_path: Path, *, verify_key_path: Path) -> dict[str, Any]:
    """Verify a .rkbundle signature, payload digest, counts, and per-record hashes."""
    manifest, _payload = _verify_bundle_full(
        bundle_path, verify_key_path=verify_key_path
    )
    return {
        "valid": True,
        "algorithm": manifest["algorithm"],
        "payload_sha256": manifest["payload_sha256"],
        "counts": manifest["counts"],
        "manifest": manifest,
    }


def _existing_entity_index(
    store: Any, *, client_id: str
) -> tuple[dict[str, str], dict[str, str]]:
    by_id: dict[str, str] = {}
    by_name: dict[str, str] = {}
    try:
        rows = store.list_entities(viewer=None, client_id=client_id)
    except Exception:
        rows = []
    for row in rows:
        eid = str(row.get("id") or "")
        if not eid:
            continue
        by_id[eid] = eid
        name = str(row.get("name") or "").strip().lower()
        if name:
            by_name[name] = eid
        for alias in _aliases_list(row.get("aliases")):
            norm = alias.strip().lower()
            if norm and norm not in by_name:
                by_name[norm] = eid
    return by_id, by_name


def _write_scope_from_record(rec: dict[str, Any]) -> WriteScope:
    raw_scope = rec.get("scope")
    if raw_scope is None:
        scope = "shared"
    elif isinstance(raw_scope, str):
        scope = raw_scope.strip().lower()
    else:
        raise BundleVerificationError(f"Bundle memory has invalid scope {raw_scope!r}.")
    scope_key = _opt_str(rec, "scope_key")
    expires_at = _opt_str(rec, "expires_at")
    if scope in ("project", "team"):
        if not scope_key:
            raise BundleVerificationError(
                f"Bundle memory has scope={scope!r} without scope_key."
            )
        return WriteScope(scope=scope, key=scope_key)
    if scope == "session":
        if not scope_key:
            raise BundleVerificationError(
                "Bundle memory has scope='session' without scope_key."
            )
        return WriteScope(scope="session", key=scope_key, expires_at=expires_at)
    if scope == "private":
        if scope_key is not None:
            raise BundleVerificationError(
                "Bundle memory has scope='private' with unexpected scope_key."
            )
        return WriteScope(scope="private")
    if scope == "shared":
        if scope_key is not None:
            raise BundleVerificationError(
                "Bundle memory has scope='shared' with unexpected scope_key."
            )
        return WriteScope(scope="shared")
    raise BundleVerificationError(f"Bundle memory has unknown scope {scope!r}.")


def _relation_exists(
    store: Any,
    src_id: str,
    rel: str,
    tgt_id: str,
    memory_id: str,
) -> bool:
    sql = (
        "SELECT 1 FROM entity_relations "
        "WHERE source_entity = %s AND relation = %s AND target_entity = %s AND memory_id = %s "
        "LIMIT 1"
        if _is_pg_store(store)
        else "SELECT 1 FROM entity_relations "
        "WHERE source_entity = ? AND relation = ? AND target_entity = ? AND memory_id = ? "
        "LIMIT 1"
    )
    if _is_pg_store(store):
        try:
            row = store._fetchone(sql, (src_id, rel, tgt_id, memory_id))
            return row is not None
        except Exception:
            return False
    try:
        with store._read_scope():
            return (
                store._conn.execute(sql, (src_id, rel, tgt_id, memory_id)).fetchone()
                is not None
            )
    except Exception:
        return False


def import_bundle(
    store: Any,
    bundle_path: Path,
    *,
    verify_key_path: Path,
    trust_owner_words: bool = False,
    client_id: str = "fleet",
) -> dict[str, Any]:
    """Verify, DLP-screen, and idempotently import a signed .rkbundle into `store`."""
    manifest, payload = _verify_bundle_full(
        bundle_path, verify_key_path=verify_key_path
    )
    memories: list[dict[str, Any]] = payload["memories"]
    entities: list[dict[str, Any]] = payload["entities"]
    relations: list[dict[str, Any]] = payload["entity_relations"]

    # Validate scopes and DLP-screen all entities and memories before any store writes.
    for idx, ent in enumerate(entities):
        if not isinstance(ent, dict):
            raise BundleVerificationError(f"Bundle entity[{idx}] must be an object.")
        check_no_secrets(
            str(ent.get("name") or ""),
            str(ent.get("description") or ""),
            *_aliases_list(ent.get("aliases")),
        )
    prevalidated_scopes: list[WriteScope] = []
    for mem in memories:
        tags = _tags_list(mem.get("tags"))
        check_no_secrets(
            mem.get("content"),
            _opt_str(mem, "subject"),
            _opt_str(mem, "source_ref"),
            *tags,
        )
        prevalidated_scopes.append(_write_scope_from_record(mem))

    existing_by_id, existing_by_name = _existing_entity_index(store, client_id=client_id)
    entity_id_map: dict[str, str] = {}
    entities_imported = 0
    entities_reused = 0

    for ent in entities:
        old_eid = str(ent.get("id") or "")
        name = str(ent.get("name") or "").strip()
        if not old_eid or not name:
            continue
        match = existing_by_id.get(old_eid) or existing_by_name.get(name.lower())
        if match is not None:
            entity_id_map[old_eid] = match
            entities_reused += 1
            continue
        created = store.add_entity(
            name,
            str(ent.get("type") or "thing"),
            _aliases_list(ent.get("aliases")),
            str(ent.get("description") or ""),
            viewer=None,
            client_id=client_id,
        )
        new_eid = str(created["id"])
        entity_id_map[old_eid] = new_eid
        existing_by_id[new_eid] = new_eid
        existing_by_name[name.lower()] = new_eid
        entities_imported += 1

    memory_id_map: dict[str, str] = {}
    memory_bot_map: dict[str, str] = {}
    memories_imported = 0
    memories_skipped = 0
    owner_words_downgraded = 0

    for mem, write_scope in zip(memories, prevalidated_scopes, strict=True):
        old_mid = str(mem["id"])
        source_bot = str(mem.get("source_bot") or "system")
        provenance = str(mem.get("provenance") or "bot_inferred")
        if provenance == "owner_words" and not trust_owner_words:
            provenance = "imported"
            owner_words_downgraded += 1
        mapped_entities = [
            entity_id_map[eid]
            for eid in _aliases_list(mem.get("entities"))
            if eid in entity_id_map
        ]
        res = store.remember_detailed(
            content=str(mem["content"]),
            kind=str(mem.get("kind") or "note"),
            source_bot=source_bot,
            tags=_tags_list(mem.get("tags")),
            subject=_opt_str(mem, "subject"),
            entities=mapped_entities or None,
            provenance=provenance,
            source_ref=_opt_str(mem, "source_ref"),
            event_date=_opt_str(mem, "event_date"),
            sensitivity=_opt_str(mem, "sensitivity"),
            client_id=client_id,
            write_scope=write_scope,
            valid_from=_opt_str(mem, "valid_from"),
            valid_until=_opt_str(mem, "valid_until"),
        )
        new_mid = str(res["id"])
        memory_id_map[old_mid] = new_mid
        memory_bot_map[old_mid] = source_bot
        if res.get("duplicate"):
            memories_skipped += 1
        else:
            memories_imported += 1

    relations_imported = 0
    relations_skipped = 0
    for rel in relations:
        if not isinstance(rel, dict):
            raise BundleVerificationError("Bundle relation entry must be an object.")
        old_src = str(rel.get("source_entity") or "")
        old_tgt = str(rel.get("target_entity") or "")
        old_mid = _opt_str(rel, "memory_id")
        pred = str(rel.get("relation") or "").strip()
        if (
            not pred
            or old_mid is None
            or old_mid not in memory_id_map
            or old_src not in entity_id_map
            or old_tgt not in entity_id_map
        ):
            relations_skipped += 1
            continue
        new_src = entity_id_map[old_src]
        new_tgt = entity_id_map[old_tgt]
        new_mid = memory_id_map[old_mid]
        if new_src == new_tgt or _relation_exists(store, new_src, pred, new_tgt, new_mid):
            relations_skipped += 1
            continue
        store.add_entity_relation(
            new_src,
            pred,
            new_tgt,
            memory_id=new_mid,
            valid_from=_opt_str(rel, "valid_from"),
            valid_until=_opt_str(rel, "valid_until"),
            weight=float(rel.get("weight") or 1.0),
            created_at=_opt_str(rel, "created_at"),
            viewer=memory_bot_map.get(old_mid),
            client_id=client_id,
        )
        relations_imported += 1

    return {
        "verified": True,
        "algorithm": manifest["algorithm"],
        "payload_sha256": manifest["payload_sha256"],
        "entities_imported": entities_imported,
        "entities_reused": entities_reused,
        "memories_imported": memories_imported,
        "memories_skipped": memories_skipped,
        "relations_imported": relations_imported,
        "relations_skipped": relations_skipped,
        "owner_words_downgraded": owner_words_downgraded,
    }
