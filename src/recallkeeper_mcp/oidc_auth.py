"""Enterprise OIDC SSO and CI workload JWT authentication (optional, fail-closed)."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import ipaddress
import json
import logging
import re
import secrets
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload
from urllib.parse import urlencode, urlsplit, urlunsplit

import httpx
import jwt
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed448, ed25519, mldsa, rsa
from jwt.algorithms import Algorithm
from mcp.server.auth.provider import AccessToken

from recallkeeper_mcp.client_policy import ClientPolicy, _parse_policy_body
from recallkeeper_mcp.config import env

if TYPE_CHECKING:
    from recallkeeper_mcp.config import Settings

logger = logging.getLogger(__name__)

ALLOWED_ALGS: tuple[str, ...] = ("RS256", "ES256", "EdDSA", "ML-DSA-65", "ML-DSA-87")
_B64URL_UNPADDED_RE = re.compile(r"^[A-Za-z0-9\-_]+$")
_MLDSA_SPECS: dict[str, tuple[type[Any], type[Any], int]] = {
    "ML-DSA-65": (mldsa.MLDSA65PrivateKey, mldsa.MLDSA65PublicKey, 1952),
    "ML-DSA-87": (mldsa.MLDSA87PrivateKey, mldsa.MLDSA87PublicKey, 2592),
}


def _strict_b64url_decode(raw: Any) -> bytes:
    if (
        not isinstance(raw, str)
        or not raw
        or not raw.isascii()
        or not _B64URL_UNPADDED_RE.fullmatch(raw)
        or len(raw) % 4 == 1
    ):
        raise ValueError("Invalid unpadded base64url value")
    padded = raw + ("=" * ((4 - (len(raw) % 4)) % 4))
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Invalid unpadded base64url value") from exc
    if base64.urlsafe_b64encode(decoded).decode("ascii").rstrip("=") != raw:
        raise ValueError("Non-canonical base64url value")
    return decoded


class _MLDSAAlgorithm(Algorithm):
    """PyJWT Algorithm adapter for FIPS 204 ML-DSA-65 and ML-DSA-87."""

    def __init__(self, alg_name: str) -> None:
        self._alg_name = alg_name
        self._priv_cls, self._pub_cls, self._pub_len = _MLDSA_SPECS[alg_name]
        self._crypto_key_types = (self._priv_cls, self._pub_cls)

    def prepare_key(self, key: Any) -> Any:
        if isinstance(key, (self._priv_cls, self._pub_cls)):
            return key
        if isinstance(key, str):
            raw = key.encode("utf-8")
        elif isinstance(key, bytes):
            raw = key
        else:
            raise jwt.InvalidKeyError(f"Unsupported key type for {self._alg_name}")
        if raw.lstrip().startswith(b"-----BEGIN "):
            try:
                loaded: Any = serialization.load_pem_public_key(raw)
            except Exception:
                try:
                    loaded = serialization.load_pem_private_key(raw, password=None)
                except Exception as exc:
                    raise jwt.InvalidKeyError(f"Invalid PEM key for {self._alg_name}") from exc
            if isinstance(loaded, (self._priv_cls, self._pub_cls)):
                return loaded
        raise jwt.InvalidKeyError(f"Key does not match {self._alg_name}")

    def sign(self, msg: bytes, key: Any) -> bytes:
        if not isinstance(key, self._priv_cls):
            raise jwt.InvalidKeyError(f"Signing requires {self._priv_cls.__name__}")
        return bytes(key.sign(msg))

    def verify(self, msg: bytes, key: Any, sig: bytes) -> bool:
        if not isinstance(key, self._pub_cls):
            return False
        try:
            key.verify(sig, msg)
            return True
        except (InvalidSignature, ValueError):
            return False

    @overload
    @staticmethod
    def to_jwk(key_obj: Any, as_dict: Literal[True]) -> dict[str, Any]: ...

    @overload
    @staticmethod
    def to_jwk(key_obj: Any, as_dict: Literal[False] = False) -> str: ...

    @staticmethod
    def to_jwk(key_obj: Any, as_dict: bool = False) -> dict[str, Any] | str:
        alg_name: str | None = None
        pub_obj: Any = key_obj
        for candidate, (priv_cls, pub_cls, _pub_len) in _MLDSA_SPECS.items():
            if isinstance(key_obj, priv_cls):
                alg_name = candidate
                pub_obj = key_obj.public_key()
                break
            if isinstance(key_obj, pub_cls):
                alg_name = candidate
                break
        if alg_name is None:
            raise jwt.InvalidKeyError("Unsupported key object for ML-DSA JWK export")
        jwk = {
            "kty": "AKP",
            "alg": alg_name,
            "use": "sig",
            "pub": base64.urlsafe_b64encode(pub_obj.public_bytes_raw())
            .decode("ascii")
            .rstrip("="),
        }
        return jwk if as_dict else json.dumps(jwk)

    @staticmethod
    def from_jwk(jwk: str | dict[str, Any]) -> Any:
        data = json.loads(jwk) if isinstance(jwk, str) else jwk
        if not isinstance(data, dict) or data.get("kty") != "AKP":
            raise jwt.InvalidKeyError("ML-DSA JWK must have kty='AKP'")
        if data.get("use") not in (None, "sig"):
            raise jwt.InvalidKeyError("ML-DSA JWK use must be 'sig'")
        alg = data.get("alg")
        if not isinstance(alg, str) or alg not in _MLDSA_SPECS:
            raise jwt.InvalidKeyError("ML-DSA JWK alg must be ML-DSA-65 or ML-DSA-87")
        _priv_cls, pub_cls, pub_len = _MLDSA_SPECS[alg]
        try:
            raw_pub = _strict_b64url_decode(data.get("pub"))
        except ValueError as exc:
            raise jwt.InvalidKeyError("ML-DSA JWK pub is not valid base64url") from exc
        if len(raw_pub) != pub_len:
            raise jwt.InvalidKeyError(f"{alg} JWK pub must be {pub_len} bytes")
        return pub_cls.from_public_bytes(raw_pub)


def _register_pqc_jwt_algorithms() -> None:
    for alg_name in _MLDSA_SPECS:
        try:
            jwt.get_algorithm_by_name(alg_name)
        except NotImplementedError:
            jwt.register_algorithm(alg_name, _MLDSAAlgorithm(alg_name))


_register_pqc_jwt_algorithms()
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_JWT_BYTES = 16384
_MAX_JWKS_BYTES = 262_144
_JWKS_TIMEOUT_S = 5.0
_JWKS_REFRESH_COOLDOWN_S = 10.0
_JWKS_FAILURE_BACKOFF_S = 1.0
_MAX_MISSING_KIDS = 256


def looks_like_jwt(token: str) -> bool:
    """Quick structural check for a compact 3-part JWS before attempting JWT parsing."""
    if not token or len(token) > _MAX_JWT_BYTES:
        return False
    parts = token.split(".")
    return len(parts) == 3 and all(bool(p) for p in parts)


def _allow_private_endpoints() -> bool:
    return (env("OIDC_ALLOW_PRIVATE") or "").strip().lower() in {"1", "true", "yes", "on"}


def _is_disallowed_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_unspecified
        or addr.is_reserved
    )


def _check_resolved_host(
    host: str, port: int, *, what: str, allow_private: bool
) -> list[tuple[int, str]]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"{what} host could not be resolved") from exc
    targets: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()
    for info in infos:
        family = info[0]
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue
        raw_ip = str(info[4][0])
        if "%" in raw_ip:
            if not allow_private:
                raise ValueError(f"{what} must not resolve to a private, loopback, or link-local address")
        else:
            try:
                addr = ipaddress.ip_address(raw_ip)
            except ValueError:
                continue
            if not allow_private and _is_disallowed_ip(addr):
                raise ValueError(f"{what} must not resolve to a private, loopback, or link-local address")
        key = (int(family), raw_ip)
        if key not in seen:
            seen.add(key)
            targets.append(key)
    if not targets:
        raise ValueError(f"{what} host resolved to no usable addresses")
    return targets


def _build_pinned_request_target(
    url: str, ip_str: str
) -> tuple[str, dict[str, str], dict[str, Any]]:
    parts = urlsplit(url)
    orig_host = (parts.hostname or "").lower()
    default_port = 443 if parts.scheme == "https" else 80
    port_suffix = f":{parts.port}" if parts.port is not None and parts.port != default_port else ""
    netloc_ip = f"[{ip_str}]" if ":" in ip_str else ip_str
    host_header = f"[{orig_host}]{port_suffix}" if ":" in orig_host else f"{orig_host}{port_suffix}"
    pinned_url = urlunsplit((parts.scheme, f"{netloc_ip}{port_suffix}", parts.path, parts.query, ""))
    extensions: dict[str, Any] = {"sni_hostname": orig_host} if parts.scheme == "https" else {}
    return pinned_url, {"Host": host_header}, extensions


def _resolve_pinned_target(url: str, *, what: str) -> tuple[str, dict[str, str], dict[str, Any]]:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    is_loopback_http = parts.scheme == "http" and host in _LOOPBACK_HOSTS
    port = parts.port or (443 if parts.scheme == "https" else 80)
    targets = _check_resolved_host(
        host,
        port,
        what=what,
        allow_private=is_loopback_http or _allow_private_endpoints(),
    )
    return _build_pinned_request_target(url, targets[0][1])


def _validate_endpoint_url(
    url: str, *, what: str, allow_private: bool | None = None
) -> str:
    raw = (url or "").strip()
    if not raw or any(ord(c) <= 0x1F or ord(c) == 0x7F or c in " \\" for c in raw):
        raise ValueError(f"{what} must be a valid https URL")
    parts = urlsplit(raw)
    host = (parts.hostname or "").lower()
    if not host or parts.username or parts.password or parts.fragment:
        raise ValueError(f"{what} must not include userinfo or fragment")
    try:
        _ = parts.port
    except ValueError as exc:
        raise ValueError(f"{what} has an invalid port") from exc
    is_loopback_http = parts.scheme == "http" and host in _LOOPBACK_HOSTS
    if parts.scheme != "https" and not is_loopback_http:
        raise ValueError(f"{what} must use https (http allowed only for loopback)")
    allow_priv = _allow_private_endpoints() if allow_private is None else allow_private
    if not allow_priv and not is_loopback_http:
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            addr = None
        if addr is not None and _is_disallowed_ip(addr):
            raise ValueError(f"{what} must not target a private, loopback, or link-local IP")
    return raw


def _key_matches_alg(public_key: Any, jwk: dict[str, Any], alg: str) -> bool:
    if jwk.get("use") not in (None, "sig"):
        return False
    kty = jwk.get("kty")
    if alg == "RS256":
        return kty == "RSA" and isinstance(public_key, rsa.RSAPublicKey)
    if alg == "ES256":
        return (
            kty == "EC"
            and jwk.get("crv") == "P-256"
            and isinstance(public_key, ec.EllipticCurvePublicKey)
            and isinstance(public_key.curve, ec.SECP256R1)
        )
    if alg == "EdDSA":
        return (
            kty == "OKP"
            and jwk.get("crv") in ("Ed25519", "Ed448")
            and isinstance(public_key, (ed25519.Ed25519PublicKey, ed448.Ed448PublicKey))
        )
    if alg in _MLDSA_SPECS:
        _priv_cls, pub_cls, _pub_len = _MLDSA_SPECS[alg]
        return kty == "AKP" and jwk.get("alg") == alg and isinstance(public_key, pub_cls)
    return False


def _jwk_to_public_key(jwk: dict[str, Any], alg: str) -> Any | None:
    if not isinstance(jwk, dict):
        return None
    jwk_alg = jwk.get("alg")
    if alg in _MLDSA_SPECS:
        if jwk.get("kty") != "AKP" or jwk.get("use") not in (None, "sig") or jwk_alg != alg:
            return None
        try:
            key = _MLDSAAlgorithm.from_jwk(jwk)
        except Exception:
            return None
        return key if _key_matches_alg(key, jwk, alg) else None
    if jwk_alg is not None and jwk_alg != alg:
        return None
    try:
        if alg == "RS256":
            key = jwt.algorithms.RSAAlgorithm.from_jwk(json.dumps(jwk))
        elif alg == "ES256":
            key = jwt.algorithms.ECAlgorithm.from_jwk(json.dumps(jwk))
        elif alg == "EdDSA":
            key = jwt.algorithms.OKPAlgorithm.from_jwk(json.dumps(jwk))
        else:
            return None
    except Exception:
        return None
    return key if _key_matches_alg(key, jwk, alg) else None


def _sanitize_principal(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 128:
        return None
    if any(ord(c) < 32 or ord(c) == 127 for c in cleaned):
        return None
    return cleaned


def _is_claim_scalar(value: Any) -> bool:
    return isinstance(value, str) or type(value) is bool


def _claim_matches(claims: dict[str, Any], key: str, expected: Any) -> bool:
    if key not in claims:
        return False
    actual = claims[key]
    wanted = [expected] if _is_claim_scalar(expected) else expected
    if (
        not isinstance(wanted, list)
        or not wanted
        or not all(_is_claim_scalar(v) for v in wanted)
    ):
        return False
    if _is_claim_scalar(actual):
        return any(type(actual) is type(target) and actual == target for target in wanted)
    if isinstance(actual, list):
        return any(
            _is_claim_scalar(item) and type(item) is type(target) and item == target
            for item in actual
            for target in wanted
        )
    return False


def _read_bounded_json_response(resp: httpx.Response, *, limit: int = _MAX_JWKS_BYTES, what: str) -> Any:
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_bytes():
        total += len(chunk)
        if total > limit:
            raise ValueError(f"{what} exceeds size limit")
        chunks.append(chunk)
    return json.loads(b"".join(chunks))


def _fetch_jwks_http(url: str, *, transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    checked = _validate_endpoint_url(url, what="oidc_jwks_url")
    if transport is not None:
        with httpx.Client(
            follow_redirects=False, timeout=_JWKS_TIMEOUT_S, transport=transport
        ) as client:
            with client.stream("GET", checked) as resp:
                resp.raise_for_status()
                data = _read_bounded_json_response(resp, limit=_MAX_JWKS_BYTES, what="JWKS response")
    else:
        pinned_url, headers, extensions = _resolve_pinned_target(checked, what="oidc_jwks_url")
        with httpx.Client(follow_redirects=False, timeout=_JWKS_TIMEOUT_S) as client:
            with client.stream("GET", pinned_url, headers=headers, extensions=extensions) as resp:
                resp.raise_for_status()
                data = _read_bounded_json_response(resp, limit=_MAX_JWKS_BYTES, what="JWKS response")
    if not isinstance(data, dict) or not isinstance(data.get("keys"), list):
        raise ValueError("JWKS document must contain a keys array")
    return data


class OidcVerifier:
    """Verify OIDC / CI workload JWTs and map claims strictly to ClientPolicy."""

    def __init__(
        self,
        *,
        issuer: str,
        audience: str,
        jwks_url: str | None = None,
        jwks_file: Path | None = None,
        claim_map: dict[str, Any] | None = None,
        claim_map_file: Path | None = None,
        jwks_ttl: float = 300.0,
        leeway: int = 30,
        jwks_fetcher: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        if not issuer or not issuer.strip():
            raise ValueError("OIDC issuer is required")
        if not audience or not audience.strip():
            raise ValueError("OIDC audience is required")
        if not jwks_url and not jwks_file:
            raise ValueError("OIDC requires either jwks_url or jwks_file")
        self.issuer = issuer.strip()
        self.audience = audience.strip()
        self.jwks_url = _validate_endpoint_url(jwks_url, what="oidc_jwks_url") if jwks_url else None
        self.jwks_file = jwks_file
        self.jwks_ttl = max(1.0, float(jwks_ttl))
        self.leeway = max(0, int(leeway))
        self._jwks_fetcher = jwks_fetcher or _fetch_jwks_http
        self._claim_map = self._load_claim_map(claim_map, claim_map_file)
        self._lock = threading.Lock()
        self._fetch_lock = threading.Lock()
        self._jwks_keys: list[dict[str, Any]] = []
        self._jwks_expires_at = 0.0
        self._last_force_refresh = 0.0
        self._last_failed_refresh = 0.0
        self._missing_kids: dict[str, float] = {}

    @staticmethod
    def _load_claim_map(
        claim_map: dict[str, Any] | None, claim_map_file: Path | None
    ) -> dict[str, Any]:
        if claim_map is not None:
            data = claim_map
        elif claim_map_file is not None:
            raw = json.loads(claim_map_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("OIDC claim map file must be a JSON object")
            data = raw
        else:
            return {"rules": []}
        rules = data.get("rules", [])
        if not isinstance(rules, list):
            raise ValueError("OIDC claim map 'rules' must be a list")
        return data

    def _get_jwks(
        self, *, force: bool = False, missing_kid: str | None = None
    ) -> list[dict[str, Any]]:
        def _cache_hit(now: float) -> list[dict[str, Any]] | None:
            if not self._jwks_keys:
                return None
            if not force and now < self._jwks_expires_at:
                return list(self._jwks_keys)
            if force:
                if missing_kid is not None and self._missing_kids.get(missing_kid, 0.0) > now:
                    return list(self._jwks_keys)
                if (
                    self._last_force_refresh > 0.0
                    and (now - self._last_force_refresh) < _JWKS_REFRESH_COOLDOWN_S
                ):
                    return list(self._jwks_keys)
                if (
                    self._last_failed_refresh > 0.0
                    and (now - self._last_failed_refresh) < _JWKS_FAILURE_BACKOFF_S
                ):
                    return list(self._jwks_keys)
            return None

        now = time.monotonic()
        with self._lock:
            cached = _cache_hit(now)
            if cached is not None:
                return cached
        with self._fetch_lock:
            now = time.monotonic()
            with self._lock:
                cached = _cache_hit(now)
                if cached is not None:
                    return cached
            try:
                loaded = self._load_jwks_raw()
            except Exception:
                with self._lock:
                    self._last_failed_refresh = time.monotonic()
                raise
            keys = [k for k in loaded.get("keys", []) if isinstance(k, dict)]
            done = time.monotonic()
            with self._lock:
                self._jwks_keys = keys
                self._jwks_expires_at = done + self.jwks_ttl
                self._last_failed_refresh = 0.0
                if force:
                    self._last_force_refresh = done
                present_kids = {str(k["kid"]) for k in keys if isinstance(k.get("kid"), str)}
                self._missing_kids = {
                    k: exp for k, exp in self._missing_kids.items() if exp > done and k not in present_kids
                }
                if missing_kid is not None and missing_kid not in present_kids:
                    if len(self._missing_kids) >= _MAX_MISSING_KIDS:
                        oldest = min(self._missing_kids, key=self._missing_kids.__getitem__)
                        del self._missing_kids[oldest]
                    self._missing_kids[missing_kid] = done + _JWKS_REFRESH_COOLDOWN_S
            return list(keys)

    def _load_jwks_raw(self) -> dict[str, Any]:
        if self.jwks_file is not None:
            if self.jwks_file.is_symlink() or not self.jwks_file.is_file():
                raise ValueError("OIDC JWKS file is unavailable")
            data = json.loads(self.jwks_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("keys"), list):
                raise ValueError("OIDC JWKS file must contain a keys array")
            return data
        assert self.jwks_url is not None
        return self._jwks_fetcher(self.jwks_url)

    def _candidate_keys(self, kid: str | None, alg: str) -> list[Any]:
        keys = self._get_jwks(force=False)
        matched = [k for k in keys if kid is None or k.get("kid") == kid]
        if kid is not None and not matched:
            keys = self._get_jwks(force=True, missing_kid=kid)
            matched = [k for k in keys if k.get("kid") == kid]
        out: list[Any] = []
        for jwk in matched:
            pub = _jwk_to_public_key(jwk, alg)
            if pub is not None:
                out.append(pub)
        return out

    def map_claims_to_policy(self, claims: dict[str, Any], client_id: str) -> ClientPolicy | None:
        """Map verified JWT claims to a ClientPolicy; returns None (fail closed) if unmapped."""
        rules = self._claim_map.get("rules", [])
        principal_claim = str(self._claim_map.get("principal_claim") or "email")
        for rule in rules:
            if not isinstance(rule, dict):
                continue
            match = rule.get("match")
            pol_raw = rule.get("policy")
            if not isinstance(match, dict) or not match or not isinstance(pol_raw, dict):
                continue
            if not all(_claim_matches(claims, str(k), v) for k, v in match.items()):
                continue
            pol_data = dict(pol_raw)
            if "principal" not in pol_data:
                princ = _sanitize_principal(claims.get(principal_claim)) or _sanitize_principal(claims.get("sub"))
                if princ is not None:
                    pol_data["principal"] = princ
            try:
                return _parse_policy_body(client_id, pol_data)
            except ValueError:
                logger.warning("OIDC claim-map rule matched but produced an invalid policy")
                return None
        return None

    def verify_jwt_with_claims(
        self, raw_jwt: str
    ) -> tuple[AccessToken, ClientPolicy, dict[str, Any]] | None:
        """Verify JWT signature/claims and return (AccessToken, ClientPolicy, claims) or None."""
        if not looks_like_jwt(raw_jwt):
            return None
        try:
            header = jwt.get_unverified_header(raw_jwt)
        except jwt.PyJWTError:
            return None
        alg = header.get("alg")
        if not isinstance(alg, str) or alg not in ALLOWED_ALGS:
            return None
        kid = header.get("kid")
        if kid is not None and not isinstance(kid, str):
            return None
        try:
            candidates = self._candidate_keys(kid, alg)
        except Exception:
            logger.warning("OIDC JWKS load failed")
            return None
        claims: dict[str, Any] | None = None
        for pub in candidates:
            try:
                claims = jwt.decode(
                    raw_jwt,
                    pub,
                    algorithms=[alg],
                    issuer=self.issuer,
                    audience=self.audience,
                    leeway=self.leeway,
                    options={"require": ["iss", "aud", "exp", "sub"]},
                )
                break
            except jwt.PyJWTError:
                continue
        if claims is None:
            return None
        sub = _sanitize_principal(claims.get("sub"))
        exp = claims.get("exp")
        if sub is None or not isinstance(exp, (int, float)) or isinstance(exp, bool):
            return None
        digest = hashlib.sha256(f"{self.issuer}|{sub}".encode("utf-8")).hexdigest()[:16]
        client_id = f"oidc:{digest}"
        policy = self.map_claims_to_policy(claims, client_id)
        if policy is None:
            return None
        policy = replace(policy, ephemeral=True)
        access = AccessToken(
            token=raw_jwt,
            client_id=client_id,
            scopes=["mcp"],
            expires_at=int(exp),
            resource=self.audience,
        )
        return access, policy, claims

    def verify_jwt(self, raw_jwt: str) -> tuple[AccessToken, ClientPolicy] | None:
        """Verify a JWT bearer token and return (AccessToken, ClientPolicy) or None."""
        found = self.verify_jwt_with_claims(raw_jwt)
        if found is None:
            return None
        return found[0], found[1]


def generate_pkce_pair() -> tuple[str, str]:
    """Return a fresh RFC 7636 S256 (code_verifier, code_challenge) pair."""
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return verifier, challenge


def build_oidc_login_url(
    *,
    authorization_endpoint: str,
    client_id: str,
    redirect_uri: str,
    state: str,
    nonce: str,
    code_challenge: str,
    scope: str = "openid profile email",
) -> str:
    """Build an Authorization Code + PKCE S256 redirect URL for an upstream OIDC IdP."""
    endpoint = _validate_endpoint_url(authorization_endpoint, what="oidc_authorization_endpoint")
    checked_redirect = _validate_endpoint_url(redirect_uri, what="oidc_redirect_uri")
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": checked_redirect,
        "scope": scope,
        "state": state,
        "nonce": nonce,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    sep = "&" if urlsplit(endpoint).query else "?"
    return f"{endpoint}{sep}{urlencode(params)}"


def validate_oidc_callback(*, returned_state: str, expected_state: str, code: str) -> str:
    """Validate callback state in constant time and return the non-empty authorization code."""
    if (
        not returned_state
        or not expected_state
        or len(returned_state) != len(expected_state)
        or not hmac.compare_digest(returned_state, expected_state)
    ):
        raise ValueError("OIDC state mismatch")
    if not code or len(code) > 2048:
        raise ValueError("OIDC authorization code is missing or invalid")
    return code


def exchange_oidc_code(
    *,
    token_endpoint: str,
    client_id: str,
    code: str,
    redirect_uri: str,
    code_verifier: str,
    verifier: OidcVerifier,
    expected_nonce: str,
    client_secret: str | None = None,
    http_post: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> tuple[AccessToken, ClientPolicy]:
    """Exchange an authorization code with PKCE and verify the returned id_token and nonce."""
    endpoint = _validate_endpoint_url(token_endpoint, what="oidc_token_endpoint")
    checked_redirect = _validate_endpoint_url(redirect_uri, what="oidc_redirect_uri")
    form: dict[str, str] = {
        "grant_type": "authorization_code",
        "client_id": client_id,
        "code": code,
        "redirect_uri": checked_redirect,
        "code_verifier": code_verifier,
    }
    if client_secret:
        form["client_secret"] = client_secret
    if http_post is not None:
        payload = http_post(endpoint, form)
    elif transport is not None:
        with httpx.Client(
            follow_redirects=False, timeout=_JWKS_TIMEOUT_S, transport=transport
        ) as client:
            with client.stream("POST", endpoint, data=form) as resp:
                resp.raise_for_status()
                payload = _read_bounded_json_response(
                    resp, limit=_MAX_JWKS_BYTES, what="OIDC token response"
                )
    else:
        pinned_url, headers, extensions = _resolve_pinned_target(
            endpoint, what="oidc_token_endpoint"
        )
        with httpx.Client(follow_redirects=False, timeout=_JWKS_TIMEOUT_S) as client:
            with client.stream(
                "POST", pinned_url, data=form, headers=headers, extensions=extensions
            ) as resp:
                resp.raise_for_status()
                payload = _read_bounded_json_response(
                    resp, limit=_MAX_JWKS_BYTES, what="OIDC token response"
                )
    if not isinstance(payload, dict):
        raise ValueError("OIDC token response must be a JSON object")
    id_token = payload.get("id_token")
    if not isinstance(id_token, str) or not id_token:
        raise ValueError("OIDC token response missing id_token")
    verified = verifier.verify_jwt_with_claims(id_token)
    if verified is None:
        raise ValueError("OIDC id_token verification failed")
    access, policy, claims = verified
    nonce = claims.get("nonce")
    if (
        not isinstance(nonce, str)
        or not expected_nonce
        or len(nonce) != len(expected_nonce)
        or not hmac.compare_digest(nonce, expected_nonce)
    ):
        raise ValueError("OIDC id_token nonce mismatch")
    return access, policy


def build_oidc_verifier(settings: Settings) -> OidcVerifier | None:
    """Construct an OidcVerifier from Settings when OIDC env vars are configured."""
    issuer = (settings.oidc_issuer or "").strip()
    audience = (settings.oidc_audience or "").strip()
    if not issuer and not audience:
        return None
    if not issuer or not audience:
        raise ValueError("RECALLKEEPER_OIDC_ISSUER and RECALLKEEPER_OIDC_AUDIENCE must both be set")
    return OidcVerifier(
        issuer=issuer,
        audience=audience,
        jwks_url=settings.oidc_jwks_url,
        jwks_file=settings.oidc_jwks_file,
        claim_map_file=settings.oidc_claim_map_file,
    )
