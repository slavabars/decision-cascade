"""usage.route/cost_units/latency_ms отражают фактический путь решения."""
from __future__ import annotations

from fastapi.testclient import TestClient

from api.server import main as server_main
from api.server.main import app
from src.backends.base import BackendResult, Capabilities
from src.backends.cascade import CascadeBackend
from src.schemas import NoulResult

client = TestClient(app)
Q = {"type": "noul", "instructions": "?"}


class _FakeBackend:
    name = "fake"
    capabilities = Capabilities()

    def __init__(self, decisions: dict[str, NoulResult], usage: dict | None = None):
        self.decisions = decisions
        self.usage = usage or {"trained": False}

    def decide(self, _state, _questions, **_kwargs):
        return BackendResult(decisions=dict(self.decisions), usage=dict(self.usage))

    def decide_many(self, states, questions, **_kwargs):
        return [self.decide(state, questions) for state in states]


def _post(monkeypatch, backend, questions: dict[str, dict]) -> dict:
    monkeypatch.setattr(server_main, "backend", backend)
    response = client.post(
        "/decisions", json={"state": "x", "questions": questions}
    )
    assert response.status_code == 200
    return response.json()["usage"]


def test_local_route_has_zero_cost(monkeypatch):
    backend = _FakeBackend({"q": NoulResult(noul=0.9, confidence=0.8)})
    usage = _post(monkeypatch, backend, {"q": Q})
    assert usage["route"] == "local"
    assert usage["cost_units"] == 0.0
    assert usage["latency_ms"] >= 0.0


def test_cascade_fallback_route_and_cost(monkeypatch):
    primary = _FakeBackend({"q": NoulResult(noul=0.1, confidence=0.1)})
    fallback = _FakeBackend({"q": NoulResult(noul=0.9, confidence=0.8)})
    cascade = CascadeBackend(primary, fallback, threshold=0.6)
    cascade.escalation_cost = 0.05  # type: ignore[attr-defined]
    usage = _post(monkeypatch, cascade, {"q": Q})
    assert usage["route"] == "fallback"
    assert usage["cost_units"] == 0.05
    assert usage["latency_ms"] >= 0.0


def test_backend_abstention_flags_are_not_echoed(monkeypatch):
    backend = _FakeBackend(
        {"q": NoulResult(noul=0.9, confidence=0.8)},
        {"trained": False, "abstained": 5, "abstentions": {"q": "confidence"}},
    )
    usage = _post(monkeypatch, backend, {"q": Q})
    assert "abstained" not in usage
    assert "abstentions" not in usage


def test_batch_keeps_fallback_route_and_cost(monkeypatch):
    primary = _FakeBackend({"q": NoulResult(noul=0.1, confidence=0.1)})
    fallback = _FakeBackend({"q": NoulResult(noul=0.9, confidence=0.8)})
    cascade = CascadeBackend(primary, fallback, threshold=0.6)
    cascade.escalation_cost = 0.05  # type: ignore[attr-defined]
    monkeypatch.setattr(server_main, "backend", cascade)
    response = client.post(
        "/decisions/batch",
        json={"states": ["a", "b"], "questions": {"q": Q}},
    )
    assert response.status_code == 200
    usage = response.json()["usage"]
    assert usage["route"] == "fallback"
    assert usage["cost_units"] == 0.1


def test_cascade_mixed_route(monkeypatch):
    primary = _FakeBackend(
        {
            "a": NoulResult(noul=0.9, confidence=0.8),
            "b": NoulResult(noul=0.1, confidence=0.1),
        }
    )
    fallback = _FakeBackend({"b": NoulResult(noul=0.9, confidence=0.8)})
    cascade = CascadeBackend(primary, fallback, threshold=0.6)
    usage = _post(monkeypatch, cascade, {"a": Q, "b": Q})
    assert usage["route"] == "mixed"
    assert usage["cost_units"] == 0.0
