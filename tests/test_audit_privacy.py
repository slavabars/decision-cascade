"""Аудит-журнал решений: без state по умолчанию, TTL, удаление, права."""
from __future__ import annotations

import json
import stat

from fastapi.testclient import TestClient

from api.server import main as server_main
from api.server.decision_log import DecisionLog
from api.server.main import app
from src.schemas import NoulResult

client = TestClient(app)


def _entry(decision_id: str = "dec_test") -> dict:
    return {
        "decision_id": decision_id,
        "questions": {"q": "noul"},
        "decisions": {"q": NoulResult(noul=0.7, confidence=0.4)},
        "usage": {"trained": False},
        "trained": False,
        "backend": "local",
        "state": "SECRET-STATE",
    }


def test_record_omits_state_by_default(tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl")
    assert log.record(**_entry())
    text = log.path.read_text(encoding="utf-8")
    assert "SECRET-STATE" not in text
    stored = log.get("dec_test")
    assert stored is not None
    assert "state" not in stored
    assert stored["decisions"]["q"]["noul"] == 0.7


def test_record_can_store_state_explicitly(tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl", store_state=True)
    assert log.record(**_entry())
    assert "SECRET-STATE" in log.path.read_text(encoding="utf-8")


def test_ttl_prunes_old_entries(tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl", ttl_hours=1)
    assert log.record(**_entry())
    lines = log.path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[0])
    entry["ts"] = "2000-01-01T00:00:00Z"
    log.path.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    assert log.prune() == 1
    assert log.get("dec_test") is None


def test_compaction_has_hysteresis(monkeypatch, tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl", max_bytes=10_000)
    calls = 0
    original = log._compact_locked

    def counted():
        nonlocal calls
        calls += 1
        original()

    monkeypatch.setattr(log, "_compact_locked", counted)
    for index in range(100):
        assert log.record(**_entry(f"dec_{index}"))
    assert calls < 30
    assert log.path.stat().st_size <= 10_000


def test_get_many_reads_journal_once(monkeypatch, tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl")
    for index in range(3):
        assert log.record(**_entry(f"dec_{index}"))
    calls = 0
    original = log._read_locked

    def counted():
        nonlocal calls
        calls += 1
        return original()

    monkeypatch.setattr(log, "_read_locked", counted)
    entries = log.get_many(["dec_0", "dec_1", "dec_2"])
    assert len(entries) == 3
    assert calls == 1


def test_max_bytes_compacts(tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl", max_bytes=600)
    for index in range(10):
        assert log.record(**_entry(f"dec_{index}"))
    assert log.path.stat().st_size <= 600


def test_from_env_prunes_old_entries(tmp_path, monkeypatch):
    path = tmp_path / "audit" / "decisions.jsonl"
    log = DecisionLog(path)
    assert log.record(**_entry())
    lines = path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[0])
    entry["ts"] = "2000-01-01T00:00:00Z"
    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    monkeypatch.setenv("DECISION_DECISION_LOG", str(path))

    loaded = DecisionLog.from_env()
    assert loaded.get("dec_test") is None


def test_delete_removes_entry(tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl")
    assert log.record(**_entry())
    assert log.delete("dec_test") is True
    assert log.get("dec_test") is None
    assert stat.S_IMODE(log.path.stat().st_mode) == 0o600
    assert log.delete("dec_test") is False


def test_log_is_private(tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl")
    assert log.record(**_entry())
    assert stat.S_IMODE(log.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(log.path.parent.stat().st_mode) == 0o700


def test_endpoint_writes_and_deletes_audit_entry(monkeypatch, tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl")
    monkeypatch.setattr(server_main, "decision_log", log)
    response = client.post(
        "/decisions",
        json={
            "state": "SECRET-STATE",
            "questions": {"q": {"type": "noul", "instructions": "?"}},
        },
    )
    assert response.status_code == 200
    decision_id = response.json()["decision_id"]
    stored = log.get(decision_id)
    assert stored is not None
    assert "state" not in stored

    deleted = client.delete(f"/v1/decisions/{decision_id}")
    assert deleted.status_code == 204
    assert log.get(decision_id) is None
    assert client.delete(f"/v1/decisions/{decision_id}").status_code == 404


def test_delete_requires_stats_token(monkeypatch, tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl")
    monkeypatch.setattr(server_main, "decision_log", log)
    monkeypatch.setenv("DECISION_STATS_TOKEN", "secret")
    response = client.post(
        "/decisions",
        json={"state": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}},
    )
    decision_id = response.json()["decision_id"]
    assert client.delete(f"/v1/decisions/{decision_id}").status_code == 401
    assert (
        client.delete(
            f"/v1/decisions/{decision_id}",
            headers={"Authorization": "Bearer secret"},
        ).status_code
        == 204
    )


def test_delete_without_log_is_409(monkeypatch):
    monkeypatch.setattr(server_main, "decision_log", DecisionLog(None))
    response = client.delete("/v1/decisions/dec_missing")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "DECISION_LOG_DISABLED"
