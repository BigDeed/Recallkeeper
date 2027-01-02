"""Tests for Wave 5A Post-Quantum Cryptography (CNSA 2.0 / FIPS 203 / FIPS 204)."""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import mldsa

from recallkeeper_mcp.bundles import (
    DEFAULT_KEM_ALGORITHM,
    DEFAULT_SIGNING_ALGORITHM,
    BundleVerificationError,
    _detect_signing_key,
    _sign_manifest,
    export_bundle,
    generate_bundle_kem_keypair,
    generate_bundle_keypair,
    import_bundle,
    verify_bundle,
)
from recallkeeper_mcp.crypto_at_rest import pqc_status
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.oidc_auth import ALLOWED_ALGS, OidcVerifier
from recallkeeper_mcp.secrets_guard import SecretFound
from recallkeeper_mcp.store import MemoryStore


def _fresh_store(db_path: Path) -> MemoryStore:
    return MemoryStore(
        db_path, EmbeddingService(model_name="disabled", enabled=False, _model=None)
    )


def _flip_b64_byte(b64_str: str) -> str:
    raw = bytearray(base64.b64decode(b64_str.encode("ascii")))
    raw[0] ^= 0x01
    return base64.b64encode(bytes(raw)).decode("ascii")


def _synth_secret() -> str:
    return "sk_" + "live_" + "1234567890abcdefghijklmnop"


def test_pqc_status_reports_cnsa_2_0_ready() -> None:
    status = pqc_status()
    assert status["cnsa_2_0_ready"] is True
    assert status["symmetric_at_rest"] == "AES-256-GCM"
    assert status["kdf_hash"] == "HKDF-SHA-384"
    assert status["default_bundle_signing"] == DEFAULT_SIGNING_ALGORITHM == "hybrid-mldsa87-ed25519"
    assert status["default_bundle_kem"] == DEFAULT_KEM_ALGORITHM == "hybrid-mlkem1024-x25519"
    for alg in ("hybrid-mldsa87-ed25519", "mldsa87", "ed25519", "hmac-sha256"):
        assert alg in status["supported_signing_algorithms"]
    for alg in ("hybrid-mlkem1024-x25519", "mlkem1024"):
        assert alg in status["supported_kem_algorithms"]
    assert status["supported_oidc_pqc_jwt_algorithms"] == ["ML-DSA-65", "ML-DSA-87"]
    assert isinstance(status["openssl_version"], str) and status["openssl_version"]


def test_hybrid_signature_both_halves_and_sha384_required(
    store: MemoryStore, tmp_path: Path
) -> None:
    priv = tmp_path / "sig-priv.json"
    pub = tmp_path / "sig-pub.json"
    meta = generate_bundle_keypair(priv, pub)
    assert meta["algorithm"] == "hybrid-mldsa87-ed25519"
    if os.name != "nt":
        assert (priv.stat().st_mode & 0o077) == 0
        assert (pub.stat().st_mode & 0o777) == 0o644

    store.remember("Hybrid PQC signed memory.", "fact", "juno")
    bundle_path = tmp_path / "hybrid.rkbundle"
    summary = export_bundle(store, bundle_path, signing_key_path=priv)
    assert summary["algorithm"] == "hybrid-mldsa87-ed25519"
    assert summary["encrypted"] is False
    assert len(summary["payload_sha384"]) == 96
    assert len(summary["payload_sha256"]) == 64

    verified = verify_bundle(bundle_path, verify_key_path=pub)
    assert verified["valid"] is True
    assert verified["decrypted_verified"] is True
    assert verified["payload_sha384"] == summary["payload_sha384"]

    # Flip 1 bit in ML-DSA-87 half -> fail closed.
    doc = json.loads(bundle_path.read_text(encoding="utf-8"))
    pq_sig, cl_sig = doc["signature"].split(".")
    doc_pq = dict(doc, signature=f"{_flip_b64_byte(pq_sig)}.{cl_sig}")
    bad_pq = tmp_path / "bad-pq.rkbundle"
    bad_pq.write_text(json.dumps(doc_pq), encoding="utf-8")
    with pytest.raises(BundleVerificationError, match="ML-DSA-87"):
        verify_bundle(bad_pq, verify_key_path=pub)

    # Flip 1 bit in Ed25519 half -> fail closed.
    doc_cl = dict(doc, signature=f"{pq_sig}.{_flip_b64_byte(cl_sig)}")
    bad_cl = tmp_path / "bad-cl.rkbundle"
    bad_cl.write_text(json.dumps(doc_cl), encoding="utf-8")
    with pytest.raises(BundleVerificationError, match="Ed25519"):
        verify_bundle(bad_cl, verify_key_path=pub)

    # Removing payload_sha384 (even re-signed) is rejected for PQC algorithms.
    no_384 = json.loads(bundle_path.read_text(encoding="utf-8"))
    no_384["manifest"].pop("payload_sha384")
    alg, sk = _detect_signing_key(priv)
    no_384["signature"] = _sign_manifest(alg, sk, no_384["manifest"])
    bad_384 = tmp_path / "no-sha384.rkbundle"
    bad_384.write_text(json.dumps(no_384), encoding="utf-8")
    with pytest.raises(BundleVerificationError, match="payload_sha384"):
        verify_bundle(bad_384, verify_key_path=pub)


@pytest.mark.parametrize(
    ("sig_alg", "kem_alg"),
    [
        ("hybrid-mldsa87-ed25519", "hybrid-mlkem1024-x25519"),
        ("mldsa87", "mlkem1024"),
    ],
)
def test_pqc_kem_encrypted_bundle_round_trip_and_tamper(
    store: MemoryStore, tmp_path: Path, sig_alg: str, kem_alg: str
) -> None:
    sig_priv = tmp_path / f"sig-{sig_alg}.priv"
    sig_pub = tmp_path / f"sig-{sig_alg}.pub"
    kem_priv = tmp_path / f"kem-{kem_alg}.priv"
    kem_pub = tmp_path / f"kem-{kem_alg}.pub"
    wrong_kem_priv = tmp_path / f"wrong-kem-{kem_alg}.priv"
    wrong_kem_pub = tmp_path / f"wrong-kem-{kem_alg}.pub"
    generate_bundle_keypair(sig_priv, sig_pub, algorithm=sig_alg)
    generate_bundle_kem_keypair(kem_priv, kem_pub, algorithm=kem_alg)
    generate_bundle_kem_keypair(wrong_kem_priv, wrong_kem_pub, algorithm=kem_alg)
    if os.name != "nt":
        assert (kem_priv.stat().st_mode & 0o077) == 0
        assert (kem_pub.stat().st_mode & 0o777) == 0o644

    marker = "QUANTUM_SAFE_PAYLOAD_MARKER_9812"
    store.remember(f"Encrypted bundle carries {marker}.", "fact", "juno")
    bundle_path = tmp_path / f"enc-{sig_alg}-{kem_alg}.rkbundle"
    exp = export_bundle(
        store,
        bundle_path,
        signing_key_path=sig_priv,
        encrypt_to_public_key_path=kem_pub,
    )
    assert exp["encrypted"] is True
    assert exp["kem_algorithm"] == kem_alg
    assert marker.encode("utf-8") not in bundle_path.read_bytes()

    doc = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert "payload" not in doc
    assert "encrypted_payload" in doc

    # Outer verification without decrypt key succeeds with decrypted_verified=False.
    outer = verify_bundle(bundle_path, verify_key_path=sig_pub)
    assert outer["valid"] is True
    assert outer["encrypted"] is True
    assert outer["decrypted_verified"] is False
    assert outer["kem_algorithm"] == kem_alg

    # Full verification with decrypt key succeeds.
    full = verify_bundle(bundle_path, verify_key_path=sig_pub, decrypt_key_path=kem_priv)
    assert full["valid"] is True
    assert full["decrypted_verified"] is True

    # Wrong decrypt key fails closed.
    with pytest.raises(BundleVerificationError):
        verify_bundle(bundle_path, verify_key_path=sig_pub, decrypt_key_path=wrong_kem_priv)

    # Insecure 0644 decrypt key fails closed on POSIX.
    if os.name != "nt":
        os.chmod(kem_priv, 0o644)
        with pytest.raises(BundleVerificationError, match="Insecure permissions"):
            verify_bundle(bundle_path, verify_key_path=sig_pub, decrypt_key_path=kem_priv)
        os.chmod(kem_priv, 0o600)

    # 1-byte tamper on kem_ciphertext_b64, ephemeral_x25519_pub_b64 (hybrid), and ciphertext_b64.
    tamper_fields = ["kem_ciphertext_b64", "ciphertext_b64"]
    if kem_alg == "hybrid-mlkem1024-x25519":
        tamper_fields.append("ephemeral_x25519_pub_b64")
    for field in tamper_fields:
        t_doc = json.loads(bundle_path.read_text(encoding="utf-8"))
        t_doc["encrypted_payload"][field] = _flip_b64_byte(t_doc["encrypted_payload"][field])
        t_path = tmp_path / f"tamper-{field}.rkbundle"
        t_path.write_text(json.dumps(t_doc), encoding="utf-8")
        with pytest.raises(BundleVerificationError):
            verify_bundle(t_path, verify_key_path=sig_pub, decrypt_key_path=kem_priv)

    # Import requires decrypt_key_path; succeeds with valid key.
    target = _fresh_store(tmp_path / f"target-{sig_alg}.db")
    try:
        with pytest.raises(BundleVerificationError, match="decrypt_key_path"):
            import_bundle(target, bundle_path, verify_key_path=sig_pub)
        imp = import_bundle(
            target, bundle_path, verify_key_path=sig_pub, decrypt_key_path=kem_priv
        )
        assert imp["encrypted"] is True
        assert imp["memories_imported"] == 1
        rows = target.recall("QUANTUM_SAFE_PAYLOAD_MARKER_9812", viewer="juno", client_id="fleet")
        assert len(rows) == 1
        assert marker in rows[0]["content"]
    finally:
        target.close()


def test_encrypted_bundle_import_enforces_prewrite_dlp(tmp_path: Path) -> None:
    sig_priv = tmp_path / "dlp-sig.priv"
    sig_pub = tmp_path / "dlp-sig.pub"
    kem_priv = tmp_path / "dlp-kem.priv"
    kem_pub = tmp_path / "dlp-kem.pub"
    generate_bundle_keypair(sig_priv, sig_pub)
    generate_bundle_kem_keypair(kem_priv, kem_pub)

    # Build encrypted bundle whose memory content contains a synthetic secret bypassed at src write.
    src = _fresh_store(tmp_path / "dlp-src.db")
    try:
        mid = src.remember("Clean placeholder.", "fact", "juno")
        with src._hold_write_lock():
            with src._write_transaction():
                src._conn.execute(
                    "UPDATE memories SET content = ? WHERE id = ?",
                    (f"token {_synth_secret()}", mid),
                )
        enc_bundle = tmp_path / "dlp-enc.rkbundle"
        export_bundle(
            src, enc_bundle, signing_key_path=sig_priv, encrypt_to_public_key_path=kem_pub
        )
    finally:
        src.close()

    target = _fresh_store(tmp_path / "dlp-dst.db")
    try:
        with pytest.raises(SecretFound):
            import_bundle(
                target, enc_bundle, verify_key_path=sig_pub, decrypt_key_path=kem_priv
            )
        assert target.recall("", viewer="juno", client_id="fleet") == []
    finally:
        target.close()


@pytest.mark.parametrize(
    ("alg", "priv_cls", "expected_pub_len"),
    [
        ("ML-DSA-65", mldsa.MLDSA65PrivateKey, 1952),
        ("ML-DSA-87", mldsa.MLDSA87PrivateKey, 2592),
    ],
)
def test_oidc_verifier_mldsa_akp_jwt(
    alg: str, priv_cls: type[Any], expected_pub_len: int
) -> None:
    assert alg in ALLOWED_ALGS
    sk = priv_cls.generate()
    pub_raw = sk.public_key().public_bytes_raw()
    assert len(pub_raw) == expected_pub_len
    pub_b64 = base64.urlsafe_b64encode(pub_raw).decode("ascii").rstrip("=")
    kid = f"pqc-{alg.lower()}"
    jwks = {"keys": [{"kty": "AKP", "alg": alg, "use": "sig", "kid": kid, "pub": pub_b64}]}

    verifier = OidcVerifier(
        issuer="https://idp.example.test",
        audience="recallkeeper",
        jwks_url="https://idp.example.test/.well-known/jwks.json",
        jwks_fetcher=lambda _url: jwks,
        claim_map={
            "rules": [
                {
                    "match": {"email": "alice@example.test"},
                    "policy": {"allowed_bots": ["juno"], "write": False, "owner_words": False},
                }
            ]
        },
    )
    now = int(time.time())
    token = jwt.encode(
        {
            "iss": "https://idp.example.test",
            "aud": "recallkeeper",
            "sub": "alice",
            "email": "alice@example.test",
            "iat": now,
            "exp": now + 300,
        },
        sk,
        algorithm=alg,
        headers={"kid": kid},
    )
    res = verifier.verify_jwt(token)
    assert res is not None
    access, policy = res
    assert access.client_id.startswith("oidc:")
    assert policy.allowed_bots == frozenset({"juno"})
    assert policy.ephemeral is True

    # Tampered signature fails closed.
    head_p, body_p, sig_p = token.split(".")
    sig_bytes = bytearray(base64.urlsafe_b64decode(sig_p + "=" * ((4 - len(sig_p) % 4) % 4)))
    sig_bytes[0] ^= 0x01
    tampered_sig = base64.urlsafe_b64encode(bytes(sig_bytes)).decode("ascii").rstrip("=")
    assert verifier.verify_jwt(f"{head_p}.{body_p}.{tampered_sig}") is None

    # Wrong JWK alg fails closed.
    wrong_alg = "ML-DSA-87" if alg == "ML-DSA-65" else "ML-DSA-65"
    bad_alg_verifier = OidcVerifier(
        issuer="https://idp.example.test",
        audience="recallkeeper",
        jwks_url="https://idp.example.test/.well-known/jwks.json",
        jwks_fetcher=lambda _url: {
            "keys": [{"kty": "AKP", "alg": wrong_alg, "use": "sig", "kid": kid, "pub": pub_b64}]
        },
        claim_map={"rules": [{"match": {"email": "alice@example.test"}, "policy": {"allowed_bots": ["juno"]}}]},
    )
    assert bad_alg_verifier.verify_jwt(token) is None

    # Wrong raw pubkey length fails closed.
    short_b64 = base64.urlsafe_b64encode(pub_raw[:-1]).decode("ascii").rstrip("=")
    short_verifier = OidcVerifier(
        issuer="https://idp.example.test",
        audience="recallkeeper",
        jwks_url="https://idp.example.test/.well-known/jwks.json",
        jwks_fetcher=lambda _url: {
            "keys": [{"kty": "AKP", "alg": alg, "use": "sig", "kid": kid, "pub": short_b64}]
        },
        claim_map={"rules": [{"match": {"email": "alice@example.test"}, "policy": {"allowed_bots": ["juno"]}}]},
    )
    assert short_verifier.verify_jwt(token) is None

    # Malformed base64url (padding '=' or invalid char '!') fails closed.
    for bad_pub in (pub_b64 + "=", pub_b64 + "!"):
        def _fetcher(_url: str, bp: str = bad_pub) -> dict[str, Any]:
            return {
                "keys": [{"kty": "AKP", "alg": alg, "use": "sig", "kid": kid, "pub": bp}]
            }

        malformed_verifier = OidcVerifier(
            issuer="https://idp.example.test",
            audience="recallkeeper",
            jwks_url="https://idp.example.test/.well-known/jwks.json",
            jwks_fetcher=_fetcher,
            claim_map={"rules": [{"match": {"email": "alice@example.test"}, "policy": {"allowed_bots": ["juno"]}}]},
        )
        assert malformed_verifier.verify_jwt(token) is None


def test_wave5a_files_have_no_em_or_en_dashes() -> None:
    root = Path(__file__).resolve().parents[1]
    for rel in (
        "src/recallkeeper_mcp/crypto_at_rest.py",
        "src/recallkeeper_mcp/bundles.py",
        "src/recallkeeper_mcp/oidc_auth.py",
        "tests/test_v120_wave4_crypto_bundles.py",
        "tests/test_v120_wave5_pqc.py",
    ):
        text = (root / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, rel
