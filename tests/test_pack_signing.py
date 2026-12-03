"""Ed25519-подписи манифеста паков: канонизация, ключи, ошибки."""
from __future__ import annotations

import base64
import json

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.pack_signing import (
    SignatureError,
    canonical_payload,
    generate_private_key,
    key_id,
    load_private_key,
    load_public_keys,
    parse_private_key,
    parse_public_key,
    private_key_pem,
    public_key_text,
    require_signatures,
    sign_manifest,
    verify_manifest_signature,
)


def _manifest() -> dict:
    return {
        "schema_version": "1",
        "library": "decision-cascade",
        "packs": [{"name": "public-gpt2", "files": {"heads.pt": {"sha256": "a" * 64}}}],
    }


def _keyring(key: Ed25519PrivateKey) -> dict:
    return {key_id(key.public_key()): key.public_key()}


def test_sign_and_verify_roundtrip():
    key = generate_private_key()
    signed = sign_manifest(_manifest(), key)
    assert signed["signature"]["alg"] == "Ed25519"
    assert signed["signature"]["key_id"] == key_id(key.public_key())
    assert verify_manifest_signature(signed, keys=_keyring(key)) == key_id(
        key.public_key()
    )


def test_canonical_payload_ignores_signature_and_key_order():
    first = _manifest()
    second = {"packs": first["packs"], "library": first["library"], "schema_version": "1"}
    assert canonical_payload(first) == canonical_payload(
        {**second, "signature": {"value": "x"}}
    )


def test_tampered_manifest_is_rejected():
    key = generate_private_key()
    signed = sign_manifest(_manifest(), key)
    signed["packs"][0]["files"]["heads.pt"]["sha256"] = "b" * 64
    with pytest.raises(SignatureError, match="invalid"):
        verify_manifest_signature(signed, keys=_keyring(key))


def test_unknown_key_is_rejected():
    signed = sign_manifest(_manifest(), generate_private_key())
    with pytest.raises(SignatureError, match="unknown"):
        verify_manifest_signature(signed, keys=_keyring(generate_private_key()))


def test_unsigned_manifest_respects_require():
    assert verify_manifest_signature(_manifest(), keys={}) == ""
    with pytest.raises(SignatureError, match="unsigned"):
        verify_manifest_signature(_manifest(), keys={}, require=True)


def test_malformed_signature_is_rejected():
    key = generate_private_key()
    signed = sign_manifest(_manifest(), key)
    for broken in (
        {"alg": "RSA", "key_id": "x", "value": "x"},
        {"alg": "Ed25519", "value": "x"},
        {"alg": "Ed25519", "key_id": "x"},
        "not-an-object",
    ):
        signed["signature"] = broken
        with pytest.raises(SignatureError):
            verify_manifest_signature(signed, keys=_keyring(key))


def test_public_key_inline_and_file(tmp_path, monkeypatch):
    key = generate_private_key()
    public = public_key_text(key.public_key())
    monkeypatch.setenv("DECISION_PACK_PUBKEY", public)
    keys = load_public_keys()
    assert key_id(key.public_key()) in keys

    pem = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")
    monkeypatch.setenv("DECISION_PACK_PUBKEY", pem)
    assert key_id(key.public_key()) in load_public_keys()

    key_file = tmp_path / "audit.pub"
    key_file.write_text("# project key\n" + public + "\n", encoding="utf-8")
    monkeypatch.delenv("DECISION_PACK_PUBKEY")
    monkeypatch.setenv("DECISION_PACK_PUBKEY_FILE", str(key_file))
    assert key_id(key.public_key()) in load_public_keys()


def test_public_key_hex_and_pem_are_accepted():
    key = generate_private_key()
    raw = base64.b64decode(public_key_text(key.public_key()))
    assert key_id(parse_public_key(raw.hex())) == key_id(key.public_key())
    pem = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    assert key_id(parse_public_key(pem.decode("ascii"))) == key_id(key.public_key())


def test_private_key_pem_roundtrip(tmp_path):
    key = generate_private_key()
    path = tmp_path / "key.pem"
    path.write_bytes(private_key_pem(key))
    path.chmod(0o600)
    assert parse_private_key(path.read_text(encoding="utf-8"))
    loaded = load_private_key(path)
    assert key_id(loaded.public_key()) == key_id(key.public_key())


def test_private_key_permissions_are_enforced(tmp_path):
    key = generate_private_key()
    path = tmp_path / "key.pem"
    path.write_bytes(private_key_pem(key))
    path.chmod(0o644)
    with pytest.raises(SignatureError, match="group/world"):
        load_private_key(path)


def test_require_signatures_env(monkeypatch):
    monkeypatch.delenv("DECISION_PACK_REQUIRE_SIGNATURE", raising=False)
    assert require_signatures() is False
    for value in ("1", "true", "YES"):
        monkeypatch.setenv("DECISION_PACK_REQUIRE_SIGNATURE", value)
        assert require_signatures() is True


def test_signature_value_is_base64():
    key = generate_private_key()
    signed = sign_manifest(_manifest(), key)
    decoded = base64.b64decode(signed["signature"]["value"], validate=True)
    assert len(decoded) == 64


def test_manifest_json_roundtrip_keeps_signature():
    key = generate_private_key()
    signed = sign_manifest(_manifest(), key)
    restored = json.loads(json.dumps(signed))
    assert verify_manifest_signature(restored, keys=_keyring(key)) == key_id(
        key.public_key()
    )
