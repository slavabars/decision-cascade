"""Шифрование ``state`` в аудит-журнале: AES-256-GCM, ключи и ротация."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from api.server.decision_log import DecisionLog
from src.schemas import NoulResult

STATE = "SECRET-STATE-42"


def _entry(decision_id: str = "dec_test") -> dict:
    return {
        "decision_id": decision_id,
        "questions": {"q": "noul"},
        "decisions": {"q": NoulResult(noul=0.7, confidence=0.4)},
        "usage": {"trained": False},
        "trained": False,
        "backend": "local",
        "state": STATE,
    }


def _key_file(tmp_path: Path, *keys: bytes, mode: int = 0o600) -> Path:
    path = tmp_path / "audit.key"
    path.write_text("\n".join(key.hex() for key in keys) + "\n", encoding="utf-8")
    path.chmod(mode)
    return path


def test_state_is_encrypted_on_disk_and_readable(tmp_path):
    key = _key_file(tmp_path, os.urandom(32))
    log = DecisionLog(
        tmp_path / "audit" / "decisions.jsonl",
        store_state=True,
        key_file=key,
    )
    assert log.encrypts_state
    assert log.record(**_entry())

    text = log.path.read_text(encoding="utf-8")
    assert STATE not in text
    raw = json.loads(text.splitlines()[0])
    assert "state" not in raw
    assert raw["state_enc"]["alg"] == "AES-256-GCM"
    assert raw["state_enc"]["v"] == 1

    stored = log.get("dec_test")
    assert stored is not None
    assert stored["state"] == STATE
    assert "state_enc" not in stored


def test_get_many_decrypts_state(tmp_path):
    key = _key_file(tmp_path, os.urandom(32))
    log = DecisionLog(
        tmp_path / "audit" / "decisions.jsonl",
        store_state=True,
        key_file=key,
    )
    for index in range(3):
        assert log.record(**_entry(f"dec_{index}"))
    entries = log.get_many(["dec_0", "dec_2"])
    assert set(entries) == {"dec_0", "dec_2"}
    assert all(entry["state"] == STATE for entry in entries.values())


def test_old_key_still_reads_and_new_key_writes(tmp_path):
    old, new = os.urandom(32), os.urandom(32)
    log = DecisionLog(
        tmp_path / "audit" / "decisions.jsonl",
        store_state=True,
        key_file=_key_file(tmp_path, old),
    )
    assert log.record(**_entry("dec_old"))

    rotated = DecisionLog(
        log.path,
        store_state=True,
        key_file=_key_file(tmp_path, new, old),
    )
    assert rotated.get("dec_old")["state"] == STATE
    assert rotated.record(**_entry("dec_new"))
    assert rotated.get("dec_new")["state"] == STATE

    lines = rotated.path.read_text(encoding="utf-8").splitlines()
    ids = {
        json.loads(line)["decision_id"]: json.loads(line)["state_enc"]["key_id"]
        for line in lines
    }
    assert ids["dec_old"] != ids["dec_new"]


def test_wrong_key_returns_entry_without_state(tmp_path):
    path = tmp_path / "audit" / "decisions.jsonl"
    log = DecisionLog(path, store_state=True, key_file=_key_file(tmp_path, os.urandom(32)))
    assert log.record(**_entry())

    other = DecisionLog(
        path,
        store_state=True,
        key_file=_key_file(tmp_path, os.urandom(32)),
    )
    stored = other.get("dec_test")
    assert stored is not None
    assert "state" not in stored
    assert stored["decisions"]["q"]["noul"] == 0.7


def test_missing_key_file_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="unreadable"):
        DecisionLog(
            tmp_path / "audit" / "decisions.jsonl",
            store_state=True,
            key_file=tmp_path / "missing.key",
        )


def test_key_file_permissions_are_enforced(tmp_path):
    key = _key_file(tmp_path, os.urandom(32), mode=0o644)
    with pytest.raises(RuntimeError, match="group/world"):
        DecisionLog(
            tmp_path / "audit" / "decisions.jsonl",
            store_state=True,
            key_file=key,
        )


def test_invalid_key_line_is_rejected(tmp_path):
    key = tmp_path / "audit.key"
    key.write_text("not-a-key\n", encoding="utf-8")
    key.chmod(0o600)
    with pytest.raises(RuntimeError, match="32 bytes"):
        DecisionLog(
            tmp_path / "audit" / "decisions.jsonl",
            store_state=True,
            key_file=key,
        )


def test_empty_key_file_is_rejected(tmp_path):
    key = tmp_path / "audit.key"
    key.write_text("# only a comment\n", encoding="utf-8")
    key.chmod(0o600)
    with pytest.raises(RuntimeError, match="no keys"):
        DecisionLog(
            tmp_path / "audit" / "decisions.jsonl",
            store_state=True,
            key_file=key,
        )


def test_base64_key_is_accepted(tmp_path):
    import base64

    raw = os.urandom(32)
    key = tmp_path / "audit.key"
    key.write_text(base64.b64encode(raw).decode("ascii") + "\n", encoding="utf-8")
    key.chmod(0o600)
    log = DecisionLog(
        tmp_path / "audit" / "decisions.jsonl",
        store_state=True,
        key_file=key,
    )
    assert log.record(**_entry())
    assert log.get("dec_test")["state"] == STATE


def test_without_key_state_stays_plaintext(tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl", store_state=True)
    assert not log.encrypts_state
    assert log.record(**_entry())
    assert STATE in log.path.read_text(encoding="utf-8")
    assert log.get("dec_test")["state"] == STATE


def test_tampered_ciphertext_is_not_returned(tmp_path):
    path = tmp_path / "audit" / "decisions.jsonl"
    log = DecisionLog(path, store_state=True, key_file=_key_file(tmp_path, os.urandom(32)))
    assert log.record(**_entry())

    entry = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    ciphertext = entry["state_enc"]["ct"]
    entry["state_enc"]["ct"] = ciphertext[:-2] + ("AA" if ciphertext[-2:] != "AA" else "BB")
    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    stored = log.get("dec_test")
    assert stored is not None
    assert "state" not in stored


def test_ciphertext_cannot_move_between_decisions(tmp_path):
    path = tmp_path / "audit" / "decisions.jsonl"
    log = DecisionLog(path, store_state=True, key_file=_key_file(tmp_path, os.urandom(32)))
    assert log.record(**_entry("dec_one"))
    assert log.record(**_entry("dec_two"))

    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    by_id = {line["decision_id"]: line for line in lines}
    by_id["dec_two"]["state_enc"] = by_id["dec_one"]["state_enc"]
    path.write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n",
        encoding="utf-8",
    )

    stored = log.get("dec_two")
    assert stored is not None
    assert "state" not in stored


def test_compaction_keeps_state_encrypted(tmp_path):
    key = _key_file(tmp_path, os.urandom(32))
    log = DecisionLog(
        tmp_path / "audit" / "decisions.jsonl",
        store_state=True,
        key_file=key,
        max_bytes=2_000,
    )
    for index in range(30):
        assert log.record(**_entry(f"dec_{index}"))
    text = log.path.read_text(encoding="utf-8")
    assert STATE not in text
    assert log.get("dec_29")["state"] == STATE


def test_encrypted_entry_without_key_is_returned_without_state(tmp_path):
    path = tmp_path / "audit" / "decisions.jsonl"
    log = DecisionLog(path, store_state=True, key_file=_key_file(tmp_path, os.urandom(32)))
    assert log.record(**_entry())

    without_key = DecisionLog(path, store_state=True)
    stored = without_key.get("dec_test")
    assert stored is not None
    assert "state" not in stored
    assert stored["decisions"]["q"]["noul"] == 0.7


def test_malformed_envelope_is_ignored(tmp_path):
    path = tmp_path / "audit" / "decisions.jsonl"
    log = DecisionLog(path, store_state=True, key_file=_key_file(tmp_path, os.urandom(32)))
    assert log.record(**_entry())

    entry = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    entry["state_enc"] = {"nonce": "!!", "ct": "??"}
    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    stored = log.get("dec_test")
    assert stored is not None
    assert "state" not in stored


def test_from_env_reads_key_file(tmp_path, monkeypatch):
    key = _key_file(tmp_path, os.urandom(32))
    path = tmp_path / "audit" / "decisions.jsonl"
    monkeypatch.setenv("DECISION_DECISION_LOG", str(path))
    monkeypatch.setenv("DECISION_DECISION_LOG_STATE", "1")
    monkeypatch.setenv("DECISION_DECISION_LOG_KEY_FILE", str(key))

    log = DecisionLog.from_env()
    assert log.encrypts_state
    assert log.record(**_entry())
    assert STATE not in path.read_text(encoding="utf-8")
    assert log.get("dec_test")["state"] == STATE
