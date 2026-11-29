"""Политика запроса: abstain, серверные clamps и неподдерживаемые режимы."""
from __future__ import annotations

from fastapi.testclient import TestClient

from api.server import main as server_main
from api.server.main import app
from src.backends.base import BackendResult, Capabilities
from src.schemas import NoulResult

client = TestClient(app)
QUESTION = {"type": "noul", "instructions": "?"}


class _Backend:
    name = "fake"
    capabilities = Capabilities()

    def __init__(self, decisions: dict[str, NoulResult] | None = None):
        self.decisions = decisions or {"q": NoulResult(noul=0.55, confidence=0.4)}
        self.risk_budget = 0.1

    def decide(self, _state, _questions, **_kwargs):
        return BackendResult(decisions=dict(self.decisions), usage={"trained": False})

    def decide_many(self, states, _questions, **_kwargs):
        return [self.decide(state, _questions) for state in states]


def _post(monkeypatch, policy: dict | None, backend: _Backend | None = None):
    monkeypatch.setattr(server_main, "backend", backend or _Backend())
    payload = {"state": "x", "questions": {"q": QUESTION}}
    if policy is not None:
        payload["policy"] = policy
    return client.post("/decisions", json=payload)


def test_abstain_marks_low_confidence_and_keeps_decision(monkeypatch):
    monkeypatch.setattr(server_main, "backend", _Backend())
    response = client.post(
        "/decisions",
        json={
            "state": "x",
            "questions": {"q": QUESTION},
            "policy": {"mode": "abstain"},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["usage"]["abstained"] == ["q"]
    assert body["usage"]["abstentions"]["q"] == "confidence"
    assert body["decisions"]["q"]["type"] == "noul"


def test_abstain_does_not_mark_high_confidence(monkeypatch):
    class _High(_Backend):
        def __init__(self):
            super().__init__({"q": NoulResult(noul=0.95, confidence=0.9)})

    monkeypatch.setattr(server_main, "backend", _High())
    response = client.post(
        "/decisions",
        json={
            "state": "x",
            "questions": {"q": QUESTION},
            "policy": {"mode": "abstain"},
        },
    )
    assert response.status_code == 200
    assert not response.json()["usage"].get("abstained")


def test_off_policy_has_no_abstentions(monkeypatch):
    response = _post(monkeypatch, {"mode": "off"})
    assert response.status_code == 200
    assert not response.json()["usage"].get("abstained")


def test_policy_limit_is_rejected(monkeypatch):
    response = _post(monkeypatch, {"mode": "risk", "risk_budget": 1.5})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "POLICY_LIMIT_EXCEEDED"


def test_risk_without_model_is_unsupported(monkeypatch):
    response = _post(monkeypatch, {"mode": "risk"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "POLICY_UNSUPPORTED"


def test_conformal_without_backend_is_unsupported(monkeypatch):
    response = _post(monkeypatch, {"mode": "conformal"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "POLICY_UNSUPPORTED"


def test_policy_extra_field_is_rejected(monkeypatch):
    response = _post(monkeypatch, {"mode": "abstain", "unknown": 1})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "REQUEST_INVALID"


def test_batch_aggregates_abstentions(monkeypatch):
    monkeypatch.setattr(server_main, "backend", _Backend())
    response = client.post(
        "/decisions/batch",
        json={
            "states": ["a", "b"],
            "questions": {"q": QUESTION},
            "policy": {"mode": "abstain"},
        },
    )
    assert response.status_code == 200
    assert response.json()["usage"]["abstained"] == ["q"]


def test_systemone_aggregates_abstentions(monkeypatch):
    monkeypatch.setattr(server_main, "backend", _Backend())
    response = client.post(
        "/v1/systemone",
        json={
            "state": "x",
            "questions": {"q": QUESTION},
            "policy": {"mode": "abstain"},
        },
    )
    assert response.status_code == 200
    assert response.json()["usage"]["abstained"] == ["q"]


def test_cost_budget_marks_abstention(monkeypatch):
    from src.backends.cascade import CascadeBackend

    primary = _Backend({"q": NoulResult(noul=0.1, confidence=0.1)})
    fallback = _Backend({"q": NoulResult(noul=0.9, confidence=0.8)})
    cascade = CascadeBackend(primary, fallback, threshold=0.6)
    cascade.escalation_cost = 0.05  # type: ignore[attr-defined]
    response = _post(
        monkeypatch,
        {"mode": "off", "max_cost_units": 0.01},
        cascade,
    )
    assert response.status_code == 200
    assert response.json()["usage"]["abstentions"]["q"] == "cost_budget"


def test_batch_cost_budget_marks_abstention(monkeypatch):
    from src.backends.cascade import CascadeBackend

    primary = _Backend({"q": NoulResult(noul=0.1, confidence=0.1)})
    fallback = _Backend({"q": NoulResult(noul=0.9, confidence=0.8)})
    cascade = CascadeBackend(primary, fallback, threshold=0.6)
    cascade.escalation_cost = 0.05  # type: ignore[attr-defined]
    monkeypatch.setattr(server_main, "backend", cascade)
    response = client.post(
        "/decisions/batch",
        json={
            "states": ["a"],
            "questions": {"q": QUESTION},
            "policy": {"mode": "off", "max_cost_units": 0.01},
        },
    )
    assert response.status_code == 200
    assert response.json()["usage"]["abstentions"]["q"] == "cost_budget"


def test_latency_budget_marks_abstention(monkeypatch):
    response = _post(monkeypatch, {"mode": "off", "latency_ms": 0.0})
    assert response.status_code == 200
    assert response.json()["usage"]["abstentions"]["q"] == "latency"


def test_risk_budget_is_capped_by_backend(monkeypatch):
    seen: list[float] = []

    class _Model:
        def should_escalate(self, _decision, budget):
            seen.append(budget)
            return False

    backend = _Backend()
    backend.risk_model = _Model()  # type: ignore[attr-defined]
    monkeypatch.setattr(server_main, "backend", backend)
    response = client.post(
        "/decisions",
        json={
            "state": "x",
            "questions": {"q": QUESTION},
            "policy": {"mode": "risk", "risk_budget": 0.9},
        },
    )
    assert response.status_code == 200
    assert seen == [0.1]


def test_risk_mode_uses_risk_model(monkeypatch):
    class _Model:
        def should_escalate(self, _decision, _budget):
            return True

    backend = _Backend()
    backend.risk_model = _Model()  # type: ignore[attr-defined]
    monkeypatch.setattr(server_main, "backend", backend)
    response = client.post(
        "/decisions",
        json={
            "state": "x",
            "questions": {"q": QUESTION},
            "policy": {"mode": "risk", "risk_budget": 0.05},
        },
    )
    assert response.status_code == 200
    assert response.json()["usage"]["abstentions"]["q"] == "risk_budget"
