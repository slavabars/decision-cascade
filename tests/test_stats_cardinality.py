"""`/v1/stats`: агрегаты без пользовательских строк и рискованной кардинальности."""
from __future__ import annotations

from fastapi.testclient import TestClient

from api.server import main as server_main
from api.server.main import app
from api.server.stats import Stats
from src.backends.base import BackendResult, Capabilities
from src.schemas import NoulResult

client = TestClient(app)


class _Backend:
    name = "fake"
    capabilities = Capabilities()

    def decide(self, _state, _questions, **_kwargs):
        return BackendResult(
            decisions={"q": NoulResult(noul=0.55, confidence=0.4)},
            usage={"trained": False},
        )


def test_stats_counts_decisions_and_abstentions(monkeypatch):
    monkeypatch.setattr(server_main, "stats", Stats())
    monkeypatch.setattr(server_main, "backend", _Backend())
    client.post(
        "/decisions",
        json={
            "state": "SECRET",
            "questions": {"q": {"type": "noul", "instructions": "?"}},
            "policy": {"mode": "abstain"},
        },
    )
    body = client.get("/v1/stats").json()
    assert body["decisions"] == 1
    assert body["abstained"] == 1
    assert body["abstain_rate"] == 1.0
    assert body["routes"]["local"] == 1
    assert "SECRET" not in str(body)
    assert "question" not in body


def test_stats_token_is_checked(monkeypatch):
    monkeypatch.setenv("DECISION_STATS_TOKEN", "secret")
    assert client.get("/v1/stats").status_code == 401
    assert (
        client.get(
            "/v1/stats", headers={b"Authorization": b"Bearer \xfc"}
        ).status_code
        == 401
    )
    response = client.get(
        "/v1/stats", headers={"Authorization": "Bearer secret"}
    )
    assert response.status_code == 200


def test_stats_does_not_store_question_names():
    stats = Stats()
    for index in range(1000):
        stats.observe(
            {f"q{index}": NoulResult(noul=0.5, confidence=0.0)},
            {"route": "local", "escalated": 0},
            {f"q{index}": "confidence"},
        )
    body = stats.snapshot()
    assert body["decisions"] == 1000
    assert body["abstained"] == 1000
    assert "q0" not in str(body)
