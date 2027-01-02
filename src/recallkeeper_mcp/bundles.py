"""Signed and optionally KEM-encrypted portable knowledge bundles (.rkbundle).

Bundles export decrypted visible memories, linked entities, and backing-memory
entity_relations into canonical JSON signed over a manifest carrying both
payload_sha384 (CNSA 2.0) and payload_sha256, per-section counts, and
algorithm. Default signing uses hybrid ML-DSA-87 + Ed25519; default envelope
encryption uses hybrid ML-KEM-1024 + X25519 + HKDF-SHA-384 + AES-256-GCM
(Encrypt-then-Sign).

Outer signature and digest verification run strictly before any decapsulation.
Pre-write secret screening and scope validation run strictly before any store
mutation on import, and owner_words provenance is downgraded to imported unless
trust_owner_words=True.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.asymmetric.mldsa import (
    MLDSA87PrivateKey,
    MLDSA87PublicKey,
)
from cryptography.hazmat.primitives.asymmetric.mlkem import (
    MLKEM1024PrivateKey,
    MLKEM1024PublicKey,
)
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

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

DEFAULT_SIGNING_ALGORITHM = "hybrid-mldsa87-ed25519"
DEFAULT_KEM_ALGORITHM = "hybrid-mlkem1024-x25519"

_BUNDLE_FORMAT = "rkbundle"
_BUNDLE_VERSION = 1
_ALG_HYBRID_SIG = "hybrid-mldsa87-ed25519"
_ALG_MLDSA87 = "mldsa87"
_ALG_ED25519 = "ed25519"
_ALG_HMAC = "hmac-sha256"
_PQC_SIG_ALGS = frozenset({_ALG_HYBRID_SIG, _ALG_MLDSA87})
_SUPPORTED_SIG_KEYGEN_ALGS = (_ALG_HYBRID_SIG, _ALG_MLDSA87, _ALG_ED25519)

_ALG_HYBRID_KEM = "hybrid-mlkem1024-x25519"
_ALG_MLKEM1024 = "mlkem1024"
_SUPPORTED_KEM_ALGS = (_ALG_HYBRID_KEM, _ALG_MLKEM1024)

_KTY_SIG_PRIV = "rk-pqc-sig-priv-v1"
_KTY_SIG_PUB = "rk-pqc-sig-pub-v1"
_KTY_KEM_PRIV = "rk-pqc-kem-priv-v1"
_KTY_KEM_PUB = "rk-pqc-kem-pub-v1"

_KEY_BYTES = 32
_NONCE_BYTES = 12
_TAG_BYTES = 16
_ZERO_X25519_SECRET = b"\x00" * 32
_B64STD_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")

_SigningKey = tuple[MLDSA87PrivateKey, Ed25519PrivateKey] | MLDSA87PrivateKey | Ed25519PrivateKey | bytes
_VerifyKey = tuple[MLDSA87PublicKey, Ed25519PublicKey] | MLDSA87PublicKey | Ed25519PublicKey | bytes
_KemPublicKey = tuple[MLKEM1024PublicKey, X25519PublicKey] | MLKEM1024PublicKey
_KemPrivateKey = tuple[MLKEM1024PrivateKey, X25519PrivateKey] | MLKEM1024PrivateKey


class BundleVerificationError(ValueError):
    """Raised when a bundle or signing/verification/KEM key fails validation."""


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _strict_b64decode(text: Any, label: str) -> bytes:
    if (
        not isinstance(text, str)
        or not text
        or not text.isascii()
        or not _B64STD_RE.fullmatch(text)
        or len(text) % 4 != 0
    ):
        raise BundleVerificationError(f"{label} is not valid strict base64.")
    try:
        return base64.b64decode(text.encode("ascii"), validate=True)
    except (ValueError, binascii.Error):
        raise BundleVerificationError(f"{label} is not valid strict base64.") from None


def _b64encode(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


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


def _priv_pem(key: Any) -> bytes:
    return bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )


def _pub_pem(key: Any) -> bytes:
    return bytes(
        key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )


def _load_json_key(raw: bytes, path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise BundleVerificationError(f"Invalid JSON key file at {path}.") from None
    if not isinstance(doc, dict):
        raise BundleVerificationError(f"JSON key file at {path} must be an object.")
    return doc


def _load_pem_priv(pem_text: str, expected_cls: type[Any], label: str) -> Any:
    try:
        loaded = serialization.load_pem_private_key(pem_text.encode("utf-8"), password=None)
    except Exception as exc:
        raise BundleVerificationError(f"Invalid {label} PEM private key: {exc}") from None
    if not isinstance(loaded, expected_cls):
        raise BundleVerificationError(f"Expected {expected_cls.__name__} for {label}.")
    return loaded


def _load_pem_pub(pem_text: str, expected_cls: type[Any], label: str) -> Any:
    try:
        loaded = serialization.load_pem_public_key(pem_text.encode("utf-8"))
    except Exception as exc:
        raise BundleVerificationError(f"Invalid {label} PEM public key: {exc}") from None
    if not isinstance(loaded, expected_cls):
        raise BundleVerificationError(f"Expected {expected_cls.__name__} for {label}.")
    return loaded


def _detect_signing_key(path: Path) -> tuple[str, _SigningKey]:
    raw, _mode = _read_secure_bytes(
        Path(path), check_mode=True, error_cls=BundleVerificationError
    )
    stripped = raw.strip()
    if stripped.startswith(b"{"):
        doc = _load_json_key(stripped, Path(path))
        if doc.get("kty") != _KTY_SIG_PRIV or doc.get("algorithm") != _ALG_HYBRID_SIG:
            raise BundleVerificationError(f"Unsupported signing key JSON at {path}.")
        pq_pem = doc.get("mldsa87_private_pem")
        cl_pem = doc.get("ed25519_private_pem")
        if not isinstance(pq_pem, str) or not isinstance(cl_pem, str):
            raise BundleVerificationError(f"Hybrid signing key JSON at {path} is incomplete.")
        pq_key = _load_pem_priv(pq_pem, MLDSA87PrivateKey, "mldsa87")
        cl_key = _load_pem_priv(cl_pem, Ed25519PrivateKey, "ed25519")
        return _ALG_HYBRID_SIG, (pq_key, cl_key)
    if stripped.startswith(b"-----BEGIN "):
        try:
            loaded = serialization.load_pem_private_key(stripped, password=None)
        except Exception as exc:
            raise BundleVerificationError(
                f"Invalid PEM private key at {path}: {exc}"
            ) from None
        if isinstance(loaded, MLDSA87PrivateKey):
            return _ALG_MLDSA87, loaded
        if isinstance(loaded, Ed25519PrivateKey):
            return _ALG_ED25519, loaded
        raise BundleVerificationError(
            f"Signing key at {path} must be ML-DSA-87 or Ed25519."
        )
    try:
        key_bytes = _decode_key_material(stripped.decode("utf-8"))
    except (UnicodeDecodeError, EncryptionKeyError) as exc:
        raise BundleVerificationError(
            f"Invalid HMAC signing key at {path}: {exc}"
        ) from None
    return _ALG_HMAC, key_bytes


def _detect_verify_key(path: Path) -> tuple[str, _VerifyKey]:
    target = Path(path)
    raw, mode = _read_secure_bytes(
        target, check_mode=False, error_cls=BundleVerificationError
    )
    stripped = raw.strip()
    if stripped.startswith(b"{"):
        doc = _load_json_key(stripped, target)
        if doc.get("kty") != _KTY_SIG_PUB or doc.get("algorithm") != _ALG_HYBRID_SIG:
            raise BundleVerificationError(f"Unsupported verification key JSON at {target}.")
        pq_pem = doc.get("mldsa87_public_pem")
        cl_pem = doc.get("ed25519_public_pem")
        if not isinstance(pq_pem, str) or not isinstance(cl_pem, str):
            raise BundleVerificationError(
                f"Hybrid verification key JSON at {target} is incomplete."
            )
        pq_key = _load_pem_pub(pq_pem, MLDSA87PublicKey, "mldsa87")
        cl_key = _load_pem_pub(cl_pem, Ed25519PublicKey, "ed25519")
        return _ALG_HYBRID_SIG, (pq_key, cl_key)
    if stripped.startswith(b"-----BEGIN "):
        try:
            loaded = serialization.load_pem_public_key(stripped)
        except Exception as exc:
            raise BundleVerificationError(
                f"Invalid PEM public key at {target}: {exc}"
            ) from None
        if isinstance(loaded, MLDSA87PublicKey):
            return _ALG_MLDSA87, loaded
        if isinstance(loaded, Ed25519PublicKey):
            return _ALG_ED25519, loaded
        raise BundleVerificationError(
            f"Verification key at {target} must be ML-DSA-87 or Ed25519."
        )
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


def _detect_kem_public_key(path: Path) -> tuple[str, _KemPublicKey]:
    target = Path(path)
    raw, _mode = _read_secure_bytes(
        target, check_mode=False, error_cls=BundleVerificationError
    )
    stripped = raw.strip()
    if stripped.startswith(b"{"):
        doc = _load_json_key(stripped, target)
        if doc.get("kty") != _KTY_KEM_PUB or doc.get("algorithm") != _ALG_HYBRID_KEM:
            raise BundleVerificationError(f"Unsupported KEM public key JSON at {target}.")
        pq_pem = doc.get("mlkem1024_public_pem")
        cl_pem = doc.get("x25519_public_pem")
        if not isinstance(pq_pem, str) or not isinstance(cl_pem, str):
            raise BundleVerificationError(f"Hybrid KEM public key JSON at {target} is incomplete.")
        pq_pub = _load_pem_pub(pq_pem, MLKEM1024PublicKey, "mlkem1024")
        cl_pub = _load_pem_pub(cl_pem, X25519PublicKey, "x25519")
        return _ALG_HYBRID_KEM, (pq_pub, cl_pub)
    if stripped.startswith(b"-----BEGIN "):
        pq_pub = _load_pem_pub(stripped.decode("utf-8"), MLKEM1024PublicKey, "mlkem1024")
        return _ALG_MLKEM1024, pq_pub
    raise BundleVerificationError(f"Unsupported KEM public key format at {target}.")


def _detect_kem_private_key(path: Path) -> tuple[str, _KemPrivateKey]:
    target = Path(path)
    raw, _mode = _read_secure_bytes(
        target, check_mode=True, error_cls=BundleVerificationError
    )
    stripped = raw.strip()
    if stripped.startswith(b"{"):
        doc = _load_json_key(stripped, target)
        if doc.get("kty") != _KTY_KEM_PRIV or doc.get("algorithm") != _ALG_HYBRID_KEM:
            raise BundleVerificationError(f"Unsupported KEM private key JSON at {target}.")
        pq_pem = doc.get("mlkem1024_private_pem")
        cl_pem = doc.get("x25519_private_pem")
        if not isinstance(pq_pem, str) or not isinstance(cl_pem, str):
            raise BundleVerificationError(f"Hybrid KEM private key JSON at {target} is incomplete.")
        pq_priv = _load_pem_priv(pq_pem, MLKEM1024PrivateKey, "mlkem1024")
        cl_priv = _load_pem_priv(cl_pem, X25519PrivateKey, "x25519")
        return _ALG_HYBRID_KEM, (pq_priv, cl_priv)
    if stripped.startswith(b"-----BEGIN "):
        pq_priv = _load_pem_priv(stripped.decode("utf-8"), MLKEM1024PrivateKey, "mlkem1024")
        return _ALG_MLKEM1024, pq_priv
    raise BundleVerificationError(f"Unsupported KEM private key format at {target}.")


def generate_bundle_keypair(
    private_key_path: Path,
    public_key_path: Path,
    *,
    algorithm: str = DEFAULT_SIGNING_ALGORITHM,
) -> dict[str, str]:
    """Generate a bundle signing keypair (hybrid ML-DSA-87+Ed25519 by default)."""
    if algorithm not in _SUPPORTED_SIG_KEYGEN_ALGS:
        raise BundleVerificationError(
            f"Unsupported signing algorithm {algorithm!r}; choose from {_SUPPORTED_SIG_KEYGEN_ALGS}."
        )
    priv_path = Path(private_key_path)
    pub_path = Path(public_key_path)
    if algorithm == _ALG_HYBRID_SIG:
        pq_priv = MLDSA87PrivateKey.generate()
        cl_priv = Ed25519PrivateKey.generate()
        priv_bytes = (
            json.dumps(
                {
                    "kty": _KTY_SIG_PRIV,
                    "algorithm": _ALG_HYBRID_SIG,
                    "mldsa87_private_pem": _priv_pem(pq_priv).decode("ascii"),
                    "ed25519_private_pem": _priv_pem(cl_priv).decode("ascii"),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        pub_bytes = (
            json.dumps(
                {
                    "kty": _KTY_SIG_PUB,
                    "algorithm": _ALG_HYBRID_SIG,
                    "mldsa87_public_pem": _pub_pem(pq_priv.public_key()).decode("ascii"),
                    "ed25519_public_pem": _pub_pem(cl_priv.public_key()).decode("ascii"),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
    elif algorithm == _ALG_MLDSA87:
        pq_priv = MLDSA87PrivateKey.generate()
        priv_bytes = _priv_pem(pq_priv)
        pub_bytes = _pub_pem(pq_priv.public_key())
    else:
        cl_priv = Ed25519PrivateKey.generate()
        priv_bytes = _priv_pem(cl_priv)
        pub_bytes = _pub_pem(cl_priv.public_key())

    _atomic_write_bytes(priv_path, priv_bytes, mode=0o600, error_cls=BundleVerificationError)
    _atomic_write_bytes(pub_path, pub_bytes, mode=0o644, error_cls=BundleVerificationError)
    return {
        "algorithm": algorithm,
        "private_key": str(priv_path),
        "public_key": str(pub_path),
    }


def generate_bundle_kem_keypair(
    private_key_path: Path,
    public_key_path: Path,
    *,
    algorithm: str = DEFAULT_KEM_ALGORITHM,
) -> dict[str, str]:
    """Generate a bundle KEM keypair (hybrid ML-KEM-1024+X25519 by default)."""
    if algorithm not in _SUPPORTED_KEM_ALGS:
        raise BundleVerificationError(
            f"Unsupported KEM algorithm {algorithm!r}; choose from {_SUPPORTED_KEM_ALGS}."
        )
    priv_path = Path(private_key_path)
    pub_path = Path(public_key_path)
    if algorithm == _ALG_HYBRID_KEM:
        pq_priv = MLKEM1024PrivateKey.generate()
        cl_priv = X25519PrivateKey.generate()
        priv_bytes = (
            json.dumps(
                {
                    "kty": _KTY_KEM_PRIV,
                    "algorithm": _ALG_HYBRID_KEM,
                    "mlkem1024_private_pem": _priv_pem(pq_priv).decode("ascii"),
                    "x25519_private_pem": _priv_pem(cl_priv).decode("ascii"),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        pub_bytes = (
            json.dumps(
                {
                    "kty": _KTY_KEM_PUB,
                    "algorithm": _ALG_HYBRID_KEM,
                    "mlkem1024_public_pem": _pub_pem(pq_priv.public_key()).decode("ascii"),
                    "x25519_public_pem": _pub_pem(cl_priv.public_key()).decode("ascii"),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
    else:
        pq_priv = MLKEM1024PrivateKey.generate()
        priv_bytes = _priv_pem(pq_priv)
        pub_bytes = _pub_pem(pq_priv.public_key())

    _atomic_write_bytes(priv_path, priv_bytes, mode=0o600, error_cls=BundleVerificationError)
    _atomic_write_bytes(pub_path, pub_bytes, mode=0o644, error_cls=BundleVerificationError)
    return {
        "algorithm": algorithm,
        "private_key": str(priv_path),
        "public_key": str(pub_path),
    }


def generate_hmac_key(key_path: Path) -> None:
    """Generate a 32-byte base64 HMAC-SHA256 key atomically with 0600 on POSIX."""
    payload = base64.b64encode(os.urandom(_KEY_BYTES)) + b"\n"
    _atomic_write_bytes(
        Path(key_path), payload, mode=0o600, error_cls=BundleVerificationError
    )


def _derive_kem_dek_and_aad(
    *,
    kem_alg: str,
    ikm: bytes,
    kem_ct: bytes,
    eph_pub_raw: bytes,
    nonce: bytes,
) -> tuple[bytes, bytes]:
    binding = hashlib.sha384(kem_ct + eph_pub_raw).digest()
    alg_bytes = kem_alg.encode("ascii")
    info = b"recallkeeper-rkbundle-kem-v1:" + alg_bytes + b":" + binding
    dek = HKDF(
        algorithm=hashes.SHA384(),
        length=_KEY_BYTES,
        salt=nonce,
        info=info,
    ).derive(ikm)
    aad = b"rkbundle-v1:" + alg_bytes + b":" + binding
    return dek, aad


def _encrypt_bundle_payload(
    payload: dict[str, Any], kem_alg: str, kem_pub: _KemPublicKey
) -> dict[str, Any]:
    if kem_alg == _ALG_HYBRID_KEM:
        assert isinstance(kem_pub, tuple)
        pq_pub, cl_pub = kem_pub
        ss_pq, kem_ct = pq_pub.encapsulate()
        eph_sk = X25519PrivateKey.generate()
        ss_cl = eph_sk.exchange(cl_pub)
        if hmac.compare_digest(ss_cl, _ZERO_X25519_SECRET):
            raise BundleVerificationError("X25519 shared secret is degenerate.")
        eph_pub_raw = eph_sk.public_key().public_bytes_raw()
        ikm = ss_pq + ss_cl
        eph_pub_b64: str | None = _b64encode(eph_pub_raw)
    elif kem_alg == _ALG_MLKEM1024:
        assert isinstance(kem_pub, MLKEM1024PublicKey)
        ss_pq, kem_ct = kem_pub.encapsulate()
        eph_pub_raw = b""
        ikm = ss_pq
        eph_pub_b64 = None
    else:
        raise BundleVerificationError(f"Unsupported KEM algorithm: {kem_alg!r}")

    nonce = os.urandom(_NONCE_BYTES)
    dek, aad = _derive_kem_dek_and_aad(
        kem_alg=kem_alg,
        ikm=ikm,
        kem_ct=kem_ct,
        eph_pub_raw=eph_pub_raw,
        nonce=nonce,
    )
    ciphertext = AESGCM(dek).encrypt(nonce, _canonical_bytes(payload), aad)
    return {
        "kem_algorithm": kem_alg,
        "kem_ciphertext_b64": _b64encode(kem_ct),
        "ephemeral_x25519_pub_b64": eph_pub_b64,
        "nonce_b64": _b64encode(nonce),
        "ciphertext_b64": _b64encode(ciphertext),
    }


def _decrypt_bundle_payload(
    encrypted_payload: dict[str, Any],
    *,
    manifest_kem_alg: str,
    decrypt_key_path: Path,
) -> dict[str, Any]:
    key_alg, kem_priv = _detect_kem_private_key(Path(decrypt_key_path))
    enc_alg = encrypted_payload.get("kem_algorithm")
    if enc_alg != manifest_kem_alg or key_alg != manifest_kem_alg:
        raise BundleVerificationError(
            f"KEM algorithm mismatch (manifest={manifest_kem_alg!r}, "
            f"envelope={enc_alg!r}, key={key_alg!r})."
        )
    kem_ct = _strict_b64decode(
        encrypted_payload.get("kem_ciphertext_b64"), "kem_ciphertext_b64"
    )
    nonce = _strict_b64decode(encrypted_payload.get("nonce_b64"), "nonce_b64")
    ciphertext = _strict_b64decode(
        encrypted_payload.get("ciphertext_b64"), "ciphertext_b64"
    )
    if len(nonce) != _NONCE_BYTES or len(ciphertext) < _TAG_BYTES:
        raise BundleVerificationError("Encrypted bundle envelope lengths are invalid.")

    raw_eph = encrypted_payload.get("ephemeral_x25519_pub_b64")
    if key_alg == _ALG_HYBRID_KEM:
        assert isinstance(kem_priv, tuple)
        pq_priv, cl_priv = kem_priv
        eph_pub_raw = _strict_b64decode(raw_eph, "ephemeral_x25519_pub_b64")
        if len(eph_pub_raw) != _KEY_BYTES:
            raise BundleVerificationError("ephemeral_x25519_pub_b64 length is invalid.")
        try:
            ss_pq = pq_priv.decapsulate(kem_ct)
            eph_pub = X25519PublicKey.from_public_bytes(eph_pub_raw)
            ss_cl = cl_priv.exchange(eph_pub)
        except Exception:
            raise BundleVerificationError("Hybrid KEM decapsulation failed.") from None
        if hmac.compare_digest(ss_cl, _ZERO_X25519_SECRET):
            raise BundleVerificationError("X25519 shared secret is degenerate.")
        ikm = ss_pq + ss_cl
    elif key_alg == _ALG_MLKEM1024:
        assert isinstance(kem_priv, MLKEM1024PrivateKey)
        if raw_eph is not None:
            raise BundleVerificationError(
                "Pure mlkem1024 envelope must not include ephemeral_x25519_pub_b64."
            )
        eph_pub_raw = b""
        try:
            ikm = kem_priv.decapsulate(kem_ct)
        except Exception:
            raise BundleVerificationError("ML-KEM-1024 decapsulation failed.") from None
    else:
        raise BundleVerificationError(f"Unsupported KEM algorithm: {key_alg!r}")

    dek, aad = _derive_kem_dek_and_aad(
        kem_alg=key_alg,
        ikm=ikm,
        kem_ct=kem_ct,
        eph_pub_raw=eph_pub_raw,
        nonce=nonce,
    )
    try:
        plaintext_bytes = AESGCM(dek).decrypt(nonce, ciphertext, aad)
    except (InvalidTag, ValueError):
        raise BundleVerificationError("Encrypted bundle payload authentication failed.") from None
    try:
        decoded = json.loads(plaintext_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise BundleVerificationError("Decrypted bundle payload is not valid JSON.") from None
    if not isinstance(decoded, dict):
        raise BundleVerificationError("Decrypted bundle payload must be a JSON object.")
    return decoded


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


def _sign_manifest(alg: str, key: _SigningKey, manifest: dict[str, Any]) -> str:
    msg = _canonical_bytes(manifest)
    if alg == _ALG_HYBRID_SIG:
        assert isinstance(key, tuple)
        pq_key, cl_key = key
        return f"{_b64encode(pq_key.sign(msg))}.{_b64encode(cl_key.sign(msg))}"
    if alg == _ALG_MLDSA87:
        assert isinstance(key, MLDSA87PrivateKey)
        return _b64encode(key.sign(msg))
    if alg == _ALG_ED25519:
        assert isinstance(key, Ed25519PrivateKey)
        return _b64encode(key.sign(msg))
    if alg == _ALG_HMAC:
        assert isinstance(key, bytes)
        return _b64encode(hmac.new(key, msg, hashlib.sha256).digest())
    raise BundleVerificationError(f"Unsupported signing algorithm: {alg!r}")


def _verify_signature(
    alg: str, key: _VerifyKey, manifest: dict[str, Any], signature_str: str
) -> None:
    msg = _canonical_bytes(manifest)
    if alg == _ALG_HYBRID_SIG:
        if not isinstance(key, tuple):
            raise BundleVerificationError("Verification key does not match hybrid-mldsa87-ed25519.")
        parts = signature_str.split(".")
        if len(parts) != 2:
            raise BundleVerificationError("Hybrid bundle signature must have two dot-separated parts.")
        sig_pq = _strict_b64decode(parts[0], "mldsa87 signature")
        sig_cl = _strict_b64decode(parts[1], "ed25519 signature")
        pq_key, cl_key = key
        try:
            pq_key.verify(sig_pq, msg)
        except InvalidSignature:
            raise BundleVerificationError("ML-DSA-87 half of hybrid signature failed.") from None
        try:
            cl_key.verify(sig_cl, msg)
        except InvalidSignature:
            raise BundleVerificationError("Ed25519 half of hybrid signature failed.") from None
        return
    sig = _strict_b64decode(signature_str, "Bundle signature")
    if alg == _ALG_MLDSA87:
        if not isinstance(key, MLDSA87PublicKey):
            raise BundleVerificationError("Verification key does not match mldsa87.")
        try:
            key.verify(sig, msg)
        except InvalidSignature:
            raise BundleVerificationError("ML-DSA-87 bundle signature verification failed.") from None
    elif alg == _ALG_ED25519:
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
    encrypt_to_public_key_path: Path | None = None,
) -> dict[str, Any]:
    """Export visible memories, entities, and relations to a signed .rkbundle file."""
    target = Path(out_path)
    alg, signing_key = _detect_signing_key(Path(signing_key_path))
    kem_alg: str | None = None
    kem_pub: _KemPublicKey | None = None
    if encrypt_to_public_key_path is not None:
        kem_alg, kem_pub = _detect_kem_public_key(Path(encrypt_to_public_key_path))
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
    counts = {
        "memories": len(exported_memories),
        "entities": len(exported_entities),
        "entity_relations": len(exported_relations),
    }

    encrypted_payload: dict[str, Any] | None = None
    if kem_alg is not None and kem_pub is not None:
        encrypted_payload = _encrypt_bundle_payload(payload, kem_alg, kem_pub)
        digest_bytes = _canonical_bytes(encrypted_payload)
    else:
        digest_bytes = _canonical_bytes(payload)

    payload_sha256 = hashlib.sha256(digest_bytes).hexdigest()
    payload_sha384 = hashlib.sha384(digest_bytes).hexdigest()
    manifest: dict[str, Any] = {
        "created_at": _utc_now_iso(),
        "project": project_slug,
        "include_superseded": bool(include_superseded),
        "algorithm": alg,
        "encrypted": encrypted_payload is not None,
        "payload_sha256": payload_sha256,
        "payload_sha384": payload_sha384,
        "counts": counts,
    }
    if encrypted_payload is not None and kem_alg is not None:
        manifest["kem_algorithm"] = kem_alg
    signature = _sign_manifest(alg, signing_key, manifest)
    bundle: dict[str, Any] = {
        "format": _BUNDLE_FORMAT,
        "version": _BUNDLE_VERSION,
        "manifest": manifest,
        "signature": signature,
    }
    if encrypted_payload is not None:
        bundle["encrypted_payload"] = encrypted_payload
    else:
        bundle["payload"] = payload

    _atomic_write_bytes(
        target,
        _canonical_bytes(bundle) + b"\n",
        mode=0o600,
        error_cls=BundleVerificationError,
    )
    out: dict[str, Any] = {
        "path": str(target),
        "algorithm": alg,
        "encrypted": encrypted_payload is not None,
        "payload_sha256": payload_sha256,
        "payload_sha384": payload_sha384,
        "counts": counts,
    }
    if kem_alg is not None:
        out["kem_algorithm"] = kem_alg
    return out


def _validate_payload_integrity(manifest: dict[str, Any], payload: dict[str, Any]) -> None:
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


def _verify_bundle_envelope(
    bundle_path: Path, *, verify_key_path: Path
) -> tuple[dict[str, Any], dict[str, Any], bool]:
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
    signature = doc.get("signature")
    if not isinstance(manifest, dict) or not isinstance(signature, str):
        raise BundleVerificationError("Bundle is missing manifest or signature.")

    raw_enc_flag = manifest.get("encrypted", False)
    if type(raw_enc_flag) is not bool:
        raise BundleVerificationError("Bundle manifest 'encrypted' must be a boolean.")
    is_enc = raw_enc_flag

    if is_enc:
        if "payload" in doc:
            raise BundleVerificationError("Encrypted bundle must not carry plaintext payload.")
        body = doc.get("encrypted_payload")
        if not isinstance(body, dict):
            raise BundleVerificationError("Encrypted bundle is missing encrypted_payload.")
    else:
        if "encrypted_payload" in doc:
            raise BundleVerificationError("Plaintext bundle must not carry encrypted_payload.")
        body = doc.get("payload")
        if not isinstance(body, dict):
            raise BundleVerificationError("Bundle is missing payload.")

    alg, verify_key = _detect_verify_key(Path(verify_key_path))
    manifest_alg = manifest.get("algorithm")
    if manifest_alg != alg:
        raise BundleVerificationError(
            f"Bundle algorithm {manifest_alg!r} does not match verify key ({alg!r})."
        )
    _verify_signature(alg, verify_key, manifest, signature)

    digest_bytes = _canonical_bytes(body)
    expected_sha256 = manifest.get("payload_sha256")
    if not isinstance(expected_sha256, str) or not expected_sha256:
        raise BundleVerificationError("Bundle manifest is missing payload_sha256.")
    actual_sha256 = hashlib.sha256(digest_bytes).hexdigest()
    if not hmac.compare_digest(expected_sha256, actual_sha256):
        raise BundleVerificationError("Bundle payload_sha256 mismatch.")

    expected_sha384 = manifest.get("payload_sha384")
    if alg in _PQC_SIG_ALGS:
        if not isinstance(expected_sha384, str) or not expected_sha384:
            raise BundleVerificationError(
                f"Bundle algorithm {alg!r} requires manifest payload_sha384."
            )
    if expected_sha384 is not None:
        if not isinstance(expected_sha384, str) or not expected_sha384:
            raise BundleVerificationError("Bundle manifest payload_sha384 is invalid.")
        actual_sha384 = hashlib.sha384(digest_bytes).hexdigest()
        if not hmac.compare_digest(expected_sha384, actual_sha384):
            raise BundleVerificationError("Bundle payload_sha384 mismatch.")

    return manifest, body, is_enc


def _verify_bundle_full(
    bundle_path: Path,
    *,
    verify_key_path: Path,
    decrypt_key_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest, body, is_enc = _verify_bundle_envelope(
        bundle_path, verify_key_path=verify_key_path
    )
    if is_enc:
        if decrypt_key_path is None:
            raise BundleVerificationError(
                "Encrypted bundle requires decrypt_key_path for decryption."
            )
        kem_alg = manifest.get("kem_algorithm")
        if not isinstance(kem_alg, str) or kem_alg not in _SUPPORTED_KEM_ALGS:
            raise BundleVerificationError(
                f"Encrypted bundle has unsupported kem_algorithm {kem_alg!r}."
            )
        payload = _decrypt_bundle_payload(
            body, manifest_kem_alg=kem_alg, decrypt_key_path=decrypt_key_path
        )
    else:
        payload = body
    _validate_payload_integrity(manifest, payload)
    return manifest, payload


def verify_bundle(
    bundle_path: Path,
    *,
    verify_key_path: Path,
    decrypt_key_path: Path | None = None,
) -> dict[str, Any]:
    """Verify a .rkbundle signature, digests, and (when plaintext or decrypted) payload hashes."""
    manifest, body, is_enc = _verify_bundle_envelope(
        bundle_path, verify_key_path=verify_key_path
    )
    out: dict[str, Any] = {
        "valid": True,
        "encrypted": is_enc,
        "algorithm": manifest["algorithm"],
        "payload_sha256": manifest["payload_sha256"],
        "counts": manifest["counts"],
        "manifest": manifest,
    }
    if "payload_sha384" in manifest:
        out["payload_sha384"] = manifest["payload_sha384"]
    if is_enc:
        kem_alg = manifest.get("kem_algorithm")
        if not isinstance(kem_alg, str) or kem_alg not in _SUPPORTED_KEM_ALGS:
            raise BundleVerificationError(
                f"Encrypted bundle has unsupported kem_algorithm {kem_alg!r}."
            )
        out["kem_algorithm"] = kem_alg
        if decrypt_key_path is None:
            out["decrypted_verified"] = False
            return out
        payload = _decrypt_bundle_payload(
            body, manifest_kem_alg=kem_alg, decrypt_key_path=decrypt_key_path
        )
        _validate_payload_integrity(manifest, payload)
        out["decrypted_verified"] = True
        return out

    _validate_payload_integrity(manifest, body)
    out["decrypted_verified"] = True
    return out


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
    decrypt_key_path: Path | None = None,
    trust_owner_words: bool = False,
    client_id: str = "fleet",
) -> dict[str, Any]:
    """Verify, optionally decrypt, DLP-screen, and idempotently import a .rkbundle."""
    manifest, payload = _verify_bundle_full(
        bundle_path,
        verify_key_path=verify_key_path,
        decrypt_key_path=decrypt_key_path,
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
        "encrypted": bool(manifest.get("encrypted", False)),
        "payload_sha256": manifest["payload_sha256"],
        "entities_imported": entities_imported,
        "entities_reused": entities_reused,
        "memories_imported": memories_imported,
        "memories_skipped": memories_skipped,
        "relations_imported": relations_imported,
        "relations_skipped": relations_skipped,
        "owner_words_downgraded": owner_words_downgraded,
    }
