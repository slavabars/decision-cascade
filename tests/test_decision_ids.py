"""decision_id: непрозрачный идентификатор выданного решения."""
from __future__ import annotations

from fastapi.testclient import TestClient

from api.server.main import app

client = TestClient(app)
QUESTION = {"type": "noul", "instructions": "?"}


def _is_decision_id(value: str) -> bool:
    return value.startswith("dec_") and len(value) == 36 and all(
        char in "0123456789abcdef" for char in value[4:]
    )


def test_decision_id_is_returned_and_well_formed():
    response = client.post(
        "/decisions", json={"state": "x", "questions": {"q": QUESTION}}
    )
    assert response.status_code == 200
    assert _is_decision_id(response.json()["decision_id"])


def test_decision_ids_are_unique():
    first = client.post(
        "/decisions", json={"state": "x", "questions": {"q": QUESTION}}
    ).json()["decision_id"]
    second = client.post(
        "/decisions", json={"state": "x", "questions": {"q": QUESTION}}
    ).json()["decision_id"]
    assert first != second


def test_batch_returns_one_id_per_state():
    response = client.post(
        "/decisions/batch",
        json={"states": ["a", "b", "c"], "questions": {"q": QUESTION}},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["decision_ids"]) == len(body["results"]) == 3
    assert len(set(body["decision_ids"])) == 3
    assert all(_is_decision_id(value) for value in body["decision_ids"])


def test_systemone_returns_decision_id_header():
    response = client.post(
        "/v1/systemone", json={"state": "x", "questions": {"q": QUESTION}}
    )
    assert response.status_code == 200
    assert _is_decision_id(response.headers["X-Decision-Id"])
    assert "decision_id" not in response.json()
