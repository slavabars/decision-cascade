"""Ed25519-подписи манифеста паков: подпись при публикации, проверка при загрузке.

sha256 в манифесте ловит случайную порчу, но не подмену: если атакующий меняет
файлы и манифест согласованно, хэши сойдутся. Подпись закрывает это: манифест
подписывается offline-ключом, а сервис проверяет его встроенным или заданным
публичным ключом. Подписывается канонический JSON без поля ``signature``.

Доверие к ключу задаётся одним из способов:

- ``DECISION_PACK_PUBKEY`` — публичный ключ Ed25519 в base64/hex или PEM;
- ``DECISION_PACK_PUBKEY_FILE`` — файл с одним или несколькими ключами
  (по строке, ``#`` — комментарий);
- встроенный ``PINNED_PUBKEYS`` — ключ проекта, чтобы паки проверялись без
  настройки.

``DECISION_PACK_REQUIRE_SIGNATURE=1`` запрещает неподписанные манифесты;
по умолчанию они принимаются ради совместимости со старыми паками.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

SIGNATURE_ALG = "Ed25519"
SIGNATURE_FIELD = "signature"
KEY_ID_BYTES = 8

#: Публичные ключи проекта: key_id -> raw Ed25519 public key в base64.
#: Приватный ключ в репозитории не хранится; ротация — добавить новую строку,
#: старые ключи оставить, пока живы подписанные ими паки.
PINNED_PUBKEYS: dict[str, str] = {
    # 2026-12: ключ проекта; приватная часть — offline, в репозиторий не входит.
    "b862ead024018e5e": "PoP6XcTi0jYTutNBJplktYEEkr7sa4feVcHBcE2/JBI=",
}


class SignatureError(RuntimeError):
    """Манифест подписан неверно или ключ неизвестен."""


def _raw_public(public_key: Ed25519PublicKey) -> bytes:
    return public_key.public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def key_id(public_key: Ed25519PublicKey) -> str:
    return hashlib.sha256(_raw_public(public_key)).hexdigest()[: KEY_ID_BYTES * 2]


def _decode_raw(value: str, *, what: str) -> bytes:
    text = value.strip()
    if len(text) == 64:
        try:
            raw = bytes.fromhex(text)
        except ValueError:
            raw = b""
        if len(raw) == 32:
            return raw
    try:
        raw = base64.b64decode(text.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError) as exc:
        raise SignatureError(f"{what}: expected base64 or hex") from exc
    if len(raw) != 32:
        raise SignatureError(f"{what}: expected 32 bytes")
    return raw


def parse_public_key(value: str) -> Ed25519PublicKey:
    text = value.strip()
    if text.startswith("-----BEGIN"):
        key = serialization.load_pem_public_key(text.encode("utf-8"))
        if not isinstance(key, Ed25519PublicKey):
            raise SignatureError("public key is not Ed25519")
        return key
    return Ed25519PublicKey.from_public_bytes(_decode_raw(text, what="public key"))


def parse_private_key(value: str) -> Ed25519PrivateKey:
    text = value.strip()
    if text.startswith("-----BEGIN"):
        key = serialization.load_pem_private_key(text.encode("utf-8"), password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise SignatureError("private key is not Ed25519")
        return key
    return Ed25519PrivateKey.from_private_bytes(_decode_raw(text, what="private key"))


def load_private_key(path: Path) -> Ed25519PrivateKey:
    path = Path(path).expanduser()
    try:
        info = path.stat()
    except OSError as exc:
        raise SignatureError(f"cannot read signing key {path}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise SignatureError(f"signing key is not a regular file: {path}")
    if stat.S_IMODE(info.st_mode) & 0o077:
        raise SignatureError(
            f"signing key must not be group/world accessible: {path}"
        )
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SignatureError(f"cannot read signing key {path}: {exc}") from exc
    return parse_private_key(text)


def _add_keys(keys: dict[str, Ed25519PublicKey], text: str, source: str) -> None:
    if "-----BEGIN" in text:
        for block in re.findall(
            r"-----BEGIN [A-Z ]+-----.*?-----END [A-Z ]+-----",
            text,
            flags=re.DOTALL,
        ):
            try:
                key = parse_public_key(block)
            except (SignatureError, ValueError) as exc:
                raise SignatureError(f"{source}: {exc}") from exc
            keys[key_id(key)] = key
        text = re.sub(
            r"-----BEGIN [A-Z ]+-----.*?-----END [A-Z ]+-----",
            "",
            text,
            flags=re.DOTALL,
        )
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            key = parse_public_key(line)
        except (SignatureError, ValueError) as exc:
            raise SignatureError(f"{source}: {exc}") from exc
        keys[key_id(key)] = key


def load_public_keys(
    env: Mapping[str, str] | None = None,
) -> dict[str, Ed25519PublicKey]:
    """Встроенные ключи + ``DECISION_PACK_PUBKEY[_FILE]``."""
    env = os.environ if env is None else env
    keys: dict[str, Ed25519PublicKey] = {}
    for kid, value in PINNED_PUBKEYS.items():
        try:
            keys[kid] = parse_public_key(value)
        except (SignatureError, ValueError) as exc:  # pragma: no cover - ошибка в константе
            raise SignatureError(f"pinned key {kid}: {exc}") from exc
    inline = env.get("DECISION_PACK_PUBKEY", "").strip()
    if inline:
        _add_keys(keys, inline, "DECISION_PACK_PUBKEY")
    file_value = env.get("DECISION_PACK_PUBKEY_FILE", "").strip()
    if file_value:
        path = Path(file_value).expanduser()
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SignatureError(f"cannot read public key file {path}: {exc}") from exc
        _add_keys(keys, text, str(path))
    return keys


def require_signatures(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return env.get("DECISION_PACK_REQUIRE_SIGNATURE", "0").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def canonical_payload(manifest: dict[str, Any]) -> bytes:
    """Канонический JSON без поля подписи: стабильный порядок и разделители."""
    body = {key: value for key, value in manifest.items() if key != SIGNATURE_FIELD}
    return json.dumps(
        body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sign_manifest(
    manifest: dict[str, Any], private_key: Ed25519PrivateKey
) -> dict[str, Any]:
    signed = {key: value for key, value in manifest.items() if key != SIGNATURE_FIELD}
    public_key = private_key.public_key()
    signature = private_key.sign(canonical_payload(signed))
    signed[SIGNATURE_FIELD] = {
        "alg": SIGNATURE_ALG,
        "key_id": key_id(public_key),
        "value": base64.b64encode(signature).decode("ascii"),
    }
    return signed


def verify_manifest_signature(
    manifest: dict[str, Any],
    *,
    keys: Mapping[str, Ed25519PublicKey] | None = None,
    require: bool = False,
) -> str:
    """Проверить подпись; вернуть ``key_id`` или ``""`` для неподписанного.

    ``require=True`` превращает отсутствие подписи в ошибку. Неизвестный ключ
    и неверная подпись — ошибка всегда.
    """
    signature = manifest.get(SIGNATURE_FIELD)
    if signature is None:
        if require:
            raise SignatureError("pack manifest is unsigned")
        return ""
    if not isinstance(signature, dict):
        raise SignatureError("signature must be an object")
    if signature.get("alg") != SIGNATURE_ALG:
        raise SignatureError(f"unsupported signature alg: {signature.get('alg')!r}")
    kid = signature.get("key_id")
    value = signature.get("value")
    if not isinstance(kid, str) or not kid:
        raise SignatureError("signature has no key_id")
    if not isinstance(value, str) or not value:
        raise SignatureError("signature has no value")
    try:
        raw = base64.b64decode(value.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError) as exc:
        raise SignatureError("signature value is not base64") from exc
    keyring = load_public_keys() if keys is None else keys
    public_key = keyring.get(kid)
    if public_key is None:
        raise SignatureError(f"unknown pack signing key: {kid}")
    try:
        public_key.verify(raw, canonical_payload(manifest))
    except InvalidSignature as exc:
        raise SignatureError("pack manifest signature is invalid") from exc
    return kid


def generate_private_key() -> Ed25519PrivateKey:
    return Ed25519PrivateKey.generate()


def private_key_pem(private_key: Ed25519PrivateKey) -> bytes:
    return private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def public_key_text(public_key: Ed25519PublicKey) -> str:
    """Публичный ключ в base64: компактно для env и PINNED_PUBKEYS."""
    return base64.b64encode(_raw_public(public_key)).decode("ascii")


__all__ = [
    "PINNED_PUBKEYS",
    "SIGNATURE_FIELD",
    "SignatureError",
    "canonical_payload",
    "generate_private_key",
    "key_id",
    "load_private_key",
    "load_public_keys",
    "parse_private_key",
    "parse_public_key",
    "private_key_pem",
    "public_key_text",
    "require_signatures",
    "sign_manifest",
    "verify_manifest_signature",
]
