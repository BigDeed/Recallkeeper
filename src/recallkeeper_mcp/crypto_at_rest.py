"""Envelope AES-256-GCM encryption at rest with rotating keyrings.

Encryption is opt-in: when RECALLKEEPER_ENCRYPTION_KEY_FILE is unset or empty,
load_keyring() returns None and memory content stays plaintext. When enabled,
encrypted rows carry the format:

    rkenc:v1:<kid>:<urlsafe_base64(nonce_12B || ciphertext_and_gcm_tag)>

with associated data (AAD) bound to ``memories:<memory_id>`` so ciphertext
cannot be swapped across memory rows without failing authentication.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from recallkeeper_mcp.config import env

_ENVELOPE_PREFIX = "rkenc:v1:"
_KEY_BYTES = 32
_NONCE_BYTES = 12
_TAG_BYTES = 16
_KID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_HEX_KEY_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_B64URL_RE = re.compile(r"^[A-Za-z0-9\-_]+={0,2}$")
_DEFAULT_SENSITIVITIES = frozenset({"restricted", "medical", "id"})


class EncryptionKeyError(ValueError):
    """Raised when an encryption keyring or envelope is missing, unsafe, or invalid."""


@dataclass(frozen=True)
class Keyring:
    """In-memory AES-256 keyring mapping key ids to 32-byte raw keys."""

    active_kid: str
    keys: dict[str, bytes]

    def __post_init__(self) -> None:
        if not isinstance(self.active_kid, str) or not _KID_RE.fullmatch(self.active_kid):
            raise EncryptionKeyError(f"Invalid active key id: {self.active_kid!r}")
        if not isinstance(self.keys, dict) or not self.keys:
            raise EncryptionKeyError("Keyring must contain at least one key.")
        for kid, raw in self.keys.items():
            if not isinstance(kid, str) or not _KID_RE.fullmatch(kid):
                raise EncryptionKeyError(f"Invalid key id: {kid!r}")
            if not isinstance(raw, bytes) or len(raw) != _KEY_BYTES:
                raise EncryptionKeyError(
                    f"Key {kid!r} must be strictly {_KEY_BYTES} bytes."
                )
        if self.active_kid not in self.keys:
            raise EncryptionKeyError(
                f"Active key id {self.active_kid!r} is missing from keyring."
            )


def _read_secure_bytes(
    path: Path,
    *,
    check_mode: bool = True,
    error_cls: type[ValueError] = EncryptionKeyError,
) -> tuple[bytes, int]:
    """Read a regular non-symlink file, enforcing 0600-style POSIX mode when requested."""
    if path.is_symlink():
        raise error_cls(f"Refusing symlinked file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise error_cls(f"Could not open file {path}: {exc}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise error_cls(f"Refusing non-regular file: {path}")
        if check_mode and os.name != "nt" and (st.st_mode & 0o077) != 0:
            raise error_cls(
                f"Insecure permissions on {path}; expected owner-only (0600)."
            )
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks), st.st_mode
    finally:
        os.close(fd)


def _atomic_write_bytes(
    path: Path,
    payload: bytes,
    *,
    mode: int = 0o600,
    error_cls: type[ValueError] = EncryptionKeyError,
) -> None:
    """Atomically write bytes to a non-symlink target with fsync and POSIX mode."""
    if path.is_symlink():
        raise error_cls(f"Refusing symlinked target file: {path}")
    parent = path.parent
    if parent.is_symlink():
        raise error_cls(f"Refusing symlinked parent directory: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink():
        raise error_cls(f"Refusing symlinked parent directory: {parent}")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            if os.name != "nt":
                os.chmod(tmp_path, mode)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if path.is_symlink():
            raise error_cls(f"Refusing symlinked target file: {path}")
        os.replace(str(tmp_path), str(path))
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _decode_key_material(raw: str) -> bytes:
    """Decode a 32-byte key from 64-char hex or base64/urlsafe-base64 text."""
    text = raw.strip()
    if not text:
        raise EncryptionKeyError("Key material must not be empty.")
    if _HEX_KEY_RE.fullmatch(text):
        return bytes.fromhex(text)
    padded = text + ("=" * ((4 - (len(text) % 4)) % 4))
    raw_ascii = padded.encode("ascii") if text.isascii() else b""
    if raw_ascii:
        try:
            decoded = base64.b64decode(raw_ascii, validate=True)
            if len(decoded) == _KEY_BYTES:
                return decoded
        except (ValueError, binascii.Error):
            pass
        if re.fullmatch(r"[A-Za-z0-9\-_]+={0,2}", padded):
            try:
                decoded = base64.urlsafe_b64decode(raw_ascii)
                if len(decoded) == _KEY_BYTES:
                    return decoded
            except (ValueError, binascii.Error):
                pass
    raise EncryptionKeyError(
        f"Key material must decode to strictly {_KEY_BYTES} bytes (hex or base64)."
    )


def _serialize_keyring(keyring: Keyring) -> bytes:
    doc = {
        "active_kid": keyring.active_kid,
        "keys": {
            kid: base64.b64encode(raw).decode("ascii")
            for kid, raw in sorted(keyring.keys.items())
        },
    }
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _aad_for_memory(memory_id: str) -> bytes:
    if not isinstance(memory_id, str) or not memory_id.strip():
        raise EncryptionKeyError("memory_id must be a non-empty string.")
    return f"memories:{memory_id}".encode("utf-8")


def _parse_envelope(stored: str) -> tuple[str, bytes]:
    if not is_encrypted(stored):
        raise EncryptionKeyError("Value is not an encrypted envelope.")
    rest = stored[len(_ENVELOPE_PREFIX) :]
    kid, sep, blob_b64 = rest.partition(":")
    if not sep or not _KID_RE.fullmatch(kid) or not blob_b64 or ":" in blob_b64:
        raise EncryptionKeyError("Malformed encrypted envelope header.")
    if not blob_b64.isascii() or not _B64URL_RE.fullmatch(blob_b64) or len(blob_b64) % 4 == 1:
        raise EncryptionKeyError("Malformed encrypted envelope payload.")
    padded = blob_b64 + ("=" * ((4 - (len(blob_b64) % 4)) % 4))
    try:
        blob = base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, binascii.Error, UnicodeEncodeError):
        raise EncryptionKeyError("Malformed encrypted envelope payload.") from None
    if len(blob) < _NONCE_BYTES + _TAG_BYTES:
        raise EncryptionKeyError("Encrypted envelope payload is truncated.")
    return kid, blob


def load_keyring(path: Path | None = None) -> Keyring | None:
    """Load the active keyring from `path` or RECALLKEEPER_ENCRYPTION_KEY_FILE.

    Returns None when `path` is None and RECALLKEEPER_ENCRYPTION_KEY_FILE is unset.
    """
    if path is None:
        raw_env = (env("ENCRYPTION_KEY_FILE") or "").strip()
        if not raw_env:
            return None
        target = Path(raw_env)
    else:
        target = Path(path)

    raw_bytes, _mode = _read_secure_bytes(
        target, check_mode=True, error_cls=EncryptionKeyError
    )
    try:
        text = raw_bytes.decode("utf-8").strip()
    except UnicodeDecodeError:
        raise EncryptionKeyError(f"Key file {target} is not valid UTF-8.") from None
    if not text:
        raise EncryptionKeyError(f"Key file {target} is empty.")
    if text.startswith("{"):
        try:
            doc = json.loads(text)
        except json.JSONDecodeError:
            raise EncryptionKeyError(f"Key file {target} is not valid JSON.") from None
        if not isinstance(doc, dict):
            raise EncryptionKeyError(f"Key file {target} must contain a JSON object.")
        active_kid = doc.get("active_kid")
        raw_keys = doc.get("keys")
        if not isinstance(active_kid, str) or not isinstance(raw_keys, dict):
            raise EncryptionKeyError(
                f"Keyring JSON in {target} must include 'active_kid' and 'keys'."
            )
        keys: dict[str, bytes] = {}
        for kid, val in raw_keys.items():
            if not isinstance(kid, str) or not isinstance(val, str):
                raise EncryptionKeyError("Keyring entries must map string ids to strings.")
            keys[kid] = _decode_key_material(val)
        return Keyring(active_kid=active_kid, keys=keys)

    key_bytes = _decode_key_material(text)
    return Keyring(active_kid="k1", keys={"k1": key_bytes})


def generate_key_file(path: Path, *, kid: str = "k1") -> Keyring:
    """Create a new 32-byte JSON keyring file atomically with owner-only permissions."""
    target = Path(path)
    keyring = Keyring(active_kid=kid, keys={kid: os.urandom(_KEY_BYTES)})
    _atomic_write_bytes(
        target, _serialize_keyring(keyring), mode=0o600, error_cls=EncryptionKeyError
    )
    return keyring


def add_rotation_key(
    path: Path, *, new_kid: str | None = None
) -> tuple[Keyring, Keyring]:
    """Append a new active 32-byte key to an existing keyring atomically."""
    target = Path(path)
    old_keyring = load_keyring(target)
    if old_keyring is None:
        raise EncryptionKeyError(f"No keyring found at {target}.")
    if new_kid is None:
        max_num = 0
        for existing in old_keyring.keys:
            if existing.startswith("k") and existing[1:].isdigit():
                max_num = max(max_num, int(existing[1:]))
        candidate = f"k{max_num + 1}"
        while candidate in old_keyring.keys:
            max_num += 1
            candidate = f"k{max_num + 1}"
        chosen_kid = candidate
    else:
        if not _KID_RE.fullmatch(new_kid):
            raise EncryptionKeyError(f"Invalid key id: {new_kid!r}")
        if new_kid in old_keyring.keys:
            raise EncryptionKeyError(f"Key id {new_kid!r} already exists in keyring.")
        chosen_kid = new_kid

    merged = dict(old_keyring.keys)
    merged[chosen_kid] = os.urandom(_KEY_BYTES)
    new_keyring = Keyring(active_kid=chosen_kid, keys=merged)
    _atomic_write_bytes(
        target, _serialize_keyring(new_keyring), mode=0o600, error_cls=EncryptionKeyError
    )
    return old_keyring, new_keyring


def should_encrypt_sensitivity(
    sensitivity: str, *, keyring: Keyring | None = None
) -> bool:
    """Return True when `sensitivity` should be encrypted under the active keyring."""
    active = keyring if keyring is not None else load_keyring()
    if active is None:
        return False
    raw = (env("ENCRYPT_SENSITIVITY") or "").strip().lower()
    if not raw:
        tiers = _DEFAULT_SENSITIVITIES
    else:
        parts = {part.strip() for part in raw.split(",") if part.strip()}
        if "all" in parts or "*" in parts:
            return True
        tiers = frozenset(parts)
    return (sensitivity or "normal").strip().lower() in tiers


def is_encrypted(text: str) -> bool:
    """Return True when `text` uses the rkenc:v1 envelope prefix."""
    return isinstance(text, str) and text.startswith(_ENVELOPE_PREFIX)


def decrypt_content(
    stored: str, *, memory_id: str, keyring: Keyring | None = None
) -> str:
    """Decrypt an rkenc:v1 envelope bound to `memory_id`, passing plaintext through."""
    if not is_encrypted(stored):
        return stored
    active = keyring if keyring is not None else load_keyring()
    if active is None:
        raise EncryptionKeyError(
            "Encrypted memory content cannot be decrypted without a keyring."
        )
    kid, blob = _parse_envelope(stored)
    key = active.keys.get(kid)
    if key is None:
        raise EncryptionKeyError(f"Key id {kid!r} not found in keyring.")
    nonce = blob[:_NONCE_BYTES]
    ciphertext = blob[_NONCE_BYTES:]
    aad = _aad_for_memory(memory_id)
    try:
        plaintext_bytes = AESGCM(key).decrypt(nonce, ciphertext, aad)
    except (InvalidTag, ValueError):
        raise EncryptionKeyError(
            "Encrypted memory content failed authentication."
        ) from None
    try:
        return plaintext_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise EncryptionKeyError("Decrypted memory content is not valid UTF-8.") from None


def encrypt_content(
    plaintext: str, *, memory_id: str, keyring: Keyring | None = None
) -> str:
    """Encrypt `plaintext` with AES-256-GCM bound to `memory_id`.

    Idempotent when `plaintext` is already validly encrypted with `active_kid`.
    Re-wraps when `plaintext` is encrypted with an older key present in `keyring`.
    """
    active = keyring if keyring is not None else load_keyring()
    if active is None:
        raise EncryptionKeyError("No active encryption keyring configured.")
    aad = _aad_for_memory(memory_id)
    if is_encrypted(plaintext):
        kid, _blob = _parse_envelope(plaintext)
        if kid == active.active_kid:
            decrypt_content(plaintext, memory_id=memory_id, keyring=active)
            return plaintext
        plaintext = decrypt_content(plaintext, memory_id=memory_id, keyring=active)
    nonce = os.urandom(_NONCE_BYTES)
    ciphertext = AESGCM(active.keys[active.active_kid]).encrypt(
        nonce, plaintext.encode("utf-8"), aad
    )
    encoded = base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")
    return f"{_ENVELOPE_PREFIX}{active.active_kid}:{encoded}"


def pqc_status() -> dict[str, Any]:
    """Report post-quantum / CNSA 2.0 readiness of the active cryptography backend."""
    has_aesgcm = AESGCM is not None
    has_sha384 = hasattr(hashes, "SHA384")
    has_mldsa65 = False
    has_mldsa87 = False
    has_mlkem768 = False
    has_mlkem1024 = False
    has_ed25519 = False
    has_x25519 = False
    openssl_version = "unknown"
    try:
        from cryptography.hazmat.primitives.asymmetric import mldsa

        has_mldsa65 = hasattr(mldsa, "MLDSA65PrivateKey")
        has_mldsa87 = hasattr(mldsa, "MLDSA87PrivateKey")
    except (ImportError, AttributeError):
        pass
    try:
        from cryptography.hazmat.primitives.asymmetric import mlkem

        has_mlkem768 = hasattr(mlkem, "MLKEM768PrivateKey")
        has_mlkem1024 = hasattr(mlkem, "MLKEM1024PrivateKey")
    except (ImportError, AttributeError):
        pass
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519, x25519

        has_ed25519 = hasattr(ed25519, "Ed25519PrivateKey")
        has_x25519 = hasattr(x25519, "X25519PrivateKey")
    except (ImportError, AttributeError):
        pass
    try:
        from cryptography.hazmat.backends.openssl import backend as ossl_backend

        openssl_version = str(ossl_backend.openssl_version_text())
    except (ImportError, AttributeError):
        pass

    supported_signing: list[str] = []
    if has_mldsa87 and has_ed25519:
        supported_signing.append("hybrid-mldsa87-ed25519")
    if has_mldsa87:
        supported_signing.append("mldsa87")
    if has_ed25519:
        supported_signing.append("ed25519")
    supported_signing.append("hmac-sha256")

    supported_kem: list[str] = []
    if has_mlkem1024 and has_x25519:
        supported_kem.append("hybrid-mlkem1024-x25519")
    if has_mlkem1024:
        supported_kem.append("mlkem1024")
    if has_mlkem768:
        supported_kem.append("mlkem768")

    supported_oidc_jwt: list[str] = []
    if has_mldsa65:
        supported_oidc_jwt.append("ML-DSA-65")
    if has_mldsa87:
        supported_oidc_jwt.append("ML-DSA-87")

    return {
        "cnsa_2_0_ready": bool(has_aesgcm and has_sha384 and has_mldsa87 and has_mlkem1024),
        "symmetric_at_rest": "AES-256-GCM",
        "kdf_hash": "HKDF-SHA-384",
        "default_bundle_signing": "hybrid-mldsa87-ed25519",
        "default_bundle_kem": "hybrid-mlkem1024-x25519",
        "supported_signing_algorithms": supported_signing,
        "supported_kem_algorithms": supported_kem,
        "supported_oidc_pqc_jwt_algorithms": supported_oidc_jwt,
        "openssl_version": openssl_version,
    }
