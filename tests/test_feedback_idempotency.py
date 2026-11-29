"""Фидбэк по decision_id: lookup, TTL и идемпотентность."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from api.server import main as server_main
from api.server.decision_log import DecisionLog
from api.server.main import app
from api.server.stats import Stats
from src.backends.base import BackendResult, Capabilities
from src.schemas import NoulResult

client = TestClient(app)
QUESTION = {"type": "noul", "instructions": "?"}


class _FeedbackBackend:
    name = "fake"
    capabilities = Capabilities(accepts_feedback=True)

    def __init__(self):
        self.counts: dict[str, int] = {}

    def decide(self, _state, _questions, **_kwargs):
        return BackendResult(
            decisions={"q": NoulResult(noul=0.7, confidence=0.4)},
            usage={"trained": False},
        )

    def decide_many(self, states, _questions, **_kwargs):
        return [self.decide(state, _questions) for state in states]

    def add_examples(self, question, decisions, _correct):
        self.counts[question] = self.counts.get(question, 0) + len(decisions)

    @property
    def example_counts(self):
        return dict(self.counts)

    def reference_rows(self, _question):
        return None, None


def _setup(monkeypatch, tmp_path):
    log = DecisionLog(tmp_path / "audit" / "decisions.jsonl")
    backend = _FeedbackBackend()
    monkeypatch.setattr(server_main, "decision_log", log)
    monkeypatch.setattr(server_main, "backend", backend)
    monkeypatch.setattr(server_main, "stats", Stats())
    server_main._feedback_cache.clear()
    response = client.post(
        "/decisions", json={"state": "x", "questions": {"q": QUESTION}}
    )
    assert response.status_code == 200
    return log, backend, response.json()["decision_id"]


def test_feedback_by_decision_id(monkeypatch, tmp_path):
    _log, backend, decision_id = _setup(monkeypatch, tmp_path)
    response = client.post(
        "/v1/feedback",
        json={"items": [{"decision_id": decision_id, "correct": True}]},
    )
    assert response.status_code == 200
    assert response.json()["accepted"] == 1
    assert backend.counts == {"q": 1}


def test_feedback_is_idempotent(monkeypatch, tmp_path):
    _log, backend, decision_id = _setup(monkeypatch, tmp_path)
    payload = {
        "items": [{"decision_id": decision_id, "correct": True}],
        "idempotency_key": "same-key",
    }
    first = client.post("/v1/feedback", json=payload)
    second = client.post("/v1/feedback", json=payload)
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert backend.counts == {"q": 1}


def test_idempotency_key_conflict_on_different_body(monkeypatch, tmp_path):
    _log, _backend, decision_id = _setup(monkeypatch, tmp_path)
    first = {
        "items": [{"decision_id": decision_id, "correct": True}],
        "idempotency_key": "same-key",
    }
    assert client.post("/v1/feedback", json=first).status_code == 200
    second = {
        "items": [{"decision_id": decision_id, "correct": False}],
        "idempotency_key": "same-key",
    }
    response = client.post("/v1/feedback", json=second)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"


def test_feedback_cache_is_bounded():
    from api.server.main import FeedbackResponse

    server_main._feedback_cache.clear()
    response = FeedbackResponse(accepted=0, questions=[])
    for index in range(5000):
        server_main._cache_feedback(f"k{index}", f"h{index}", response)
    assert len(server_main._feedback_cache) <= server_main._FEEDBACK_CACHE_MAX
    server_main._feedback_cache.clear()


def test_feedback_unknown_id_is_404(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    response = client.post(
        "/v1/feedback",
        json={"items": [{"decision_id": "dec_missing", "correct": True}]},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DECISION_NOT_FOUND"


def test_feedback_expired_id_is_410(monkeypatch, tmp_path):
    log, _backend, decision_id = _setup(monkeypatch, tmp_path)
    lines = log.path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[0])
    entry["ts"] = "2000-01-01T00:00:00Z"
    log.path.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    response = client.post(
        "/v1/feedback",
        json={"items": [{"decision_id": decision_id, "correct": True}]},
    )
    assert response.status_code == 410
    assert response.json()["error"]["code"] == "DECISION_EXPIRED"


def test_feedback_requires_question_for_multi_question_decision(monkeypatch, tmp_path):
    _log, _backend, decision_id = _setup(monkeypatch, tmp_path)
    # Перезапишем запись, добавив второй вопрос.
    log = server_main.decision_log
    entry = log.get(decision_id)
    assert entry is not None
    entry["decisions"]["other"] = entry["decisions"]["q"]
    log.delete(decision_id)
    log.record(
        decision_id=entry["decision_id"],
        questions={"q": "noul", "other": "noul"},
        decisions={
            "q": NoulResult(noul=0.7, confidence=0.4),
            "other": NoulResult(noul=0.7, confidence=0.4),
        },
        usage={},
        trained=False,
        backend="fake",
        state="x",
    )
    response = client.post(
        "/v1/feedback",
        json={"items": [{"decision_id": decision_id, "correct": True}]},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "QUESTION_REQUIRED"


def test_feedback_examples_and_items_together_rejected(monkeypatch, tmp_path):
    _log, _backend, decision_id = _setup(monkeypatch, tmp_path)
    response = client.post(
        "/v1/feedback",
        json={
            "examples": [],
            "items": [{"decision_id": decision_id, "correct": True}],
        },
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "REQUEST_INVALID"


def test_feedback_by_id_without_log_is_409(monkeypatch):
    monkeypatch.setattr(server_main, "decision_log", DecisionLog(None))
    response = client.post(
        "/v1/feedback",
        json={"items": [{"decision_id": "dec_x", "correct": True}]},
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "DECISION_LOG_DISABLED"
