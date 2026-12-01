"""``explain=true``: варианты, соседи и калибровка без ``state``/PII."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.server import main as server_main
from api.server.service import DecisionService
from src.backends.base import BackendResult, Capabilities
from src.backends.local import LocalHeadsBackend
from src.explain import neighbor_matches, option_scores
from src.sampler.questions import ChoiceSpec, NoulSpec, ScoreSpec
from src.schemas import ChoiceResult, NoulResult, ScoreResult
from training.recipe.pack_init import build_pack

SECRET = "SECRET-TOKEN"


def _pack(tmp_path: Path, *, keep_dataset: bool = True) -> Path:
    source = tmp_path / "feedback.jsonl"
    rows = []
    for index in range(12):
        positive = index % 2 == 0
        state = (
            f"{SECRET} please refund payment {index}"
            if positive
            else f"{SECRET} no refund keep order {index}"
        )
        rows.append(
            json.dumps(
                {"state": state, "labels": {"refund": 1 if positive else 0}}
            )
        )
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")
    out = tmp_path / "packs" / "refund"
    build_pack(source, out, question="refund", steps=60, min_new_gain=-1.0)
    if not keep_dataset:
        (out / "dataset.jsonl").unlink()
    return out


def _service(tmp_path: Path, *, keep_dataset: bool = True) -> DecisionService:
    service = DecisionService(
        dim=64,
        checkpoint_dir=_pack(tmp_path, keep_dataset=keep_dataset),
        decision_threshold=0.6,
    )
    service.warmup()
    return service


def _spec() -> NoulSpec:
    return NoulSpec(instructions="Ответьте на вопрос: refund")


def _post(client: TestClient, explain: bool) -> dict:
    response = client.post(
        "/decisions",
        json={
            "state": f"{SECRET} please refund my payment",
            "questions": {
                "refund": {
                    "type": "noul",
                    "instructions": "Ответьте на вопрос: refund",
                }
            },
            "explain": explain,
        },
    )
    assert response.status_code == 200
    return response.json()


def test_explain_is_opt_in(tmp_path, monkeypatch):
    service = _service(tmp_path)
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))
    with TestClient(server_main.app) as client:
        payload = _post(client, explain=False)
    assert "explanations" not in payload


def test_explain_returns_options_neighbors_and_calibration(tmp_path, monkeypatch):
    service = _service(tmp_path)
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))
    with TestClient(server_main.app) as client:
        payload = _post(client, explain=True)

    explanation = payload["explanations"]["refund"]
    labels = {item["label"] for item in explanation["options"]}
    assert labels == {"yes", "no"}
    assert abs(sum(item["score"] for item in explanation["options"]) - 1.0) < 1e-6
    assert 1 <= len(explanation["neighbors"]) <= 5
    for neighbor in explanation["neighbors"]:
        assert set(neighbor) == {"question", "correct", "distance"}
        assert neighbor["question"] == "refund"
        assert neighbor["distance"] >= 0.0
    calibration = explanation["calibration"]
    assert isinstance(calibration["ece"], float)
    assert calibration["temperature"] > 0.0
    assert calibration["threshold"] == 0.6


def test_explain_does_not_leak_state_or_paths(tmp_path, monkeypatch):
    service = _service(tmp_path)
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))
    with TestClient(server_main.app) as client:
        response = client.post(
            "/decisions",
            json={
                "state": f"{SECRET} please refund my payment",
                "questions": {
                    "refund": {
                        "type": "noul",
                        "instructions": "Ответьте на вопрос: refund",
                    }
                },
                "explain": True,
            },
        )
    body = response.text
    assert SECRET not in body
    assert str(tmp_path) not in body
    assert "dataset.jsonl" not in body
    assert "state" not in body
    # Соседи не содержат ни текста примеров, ни их id/метки целиком.
    for neighbor in response.json()["explanations"]["refund"]["neighbors"]:
        assert isinstance(neighbor["correct"], bool)


def test_explain_without_dataset_has_no_neighbors(tmp_path, monkeypatch):
    service = _service(tmp_path, keep_dataset=False)
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))
    with TestClient(server_main.app) as client:
        payload = _post(client, explain=True)
    explanation = payload["explanations"]["refund"]
    assert "neighbors" not in explanation
    assert explanation["options"]


def test_explain_limited_by_dataset_size(tmp_path):
    service = _service(tmp_path)
    decisions = service.decide(f"{SECRET} refund please", {"refund": _spec()})
    explanations = service.explain(
        f"{SECRET} refund please", {"refund": _spec()}, decisions, neighbors=2
    )
    assert len(explanations["refund"]["neighbors"]) == 2
    # Запрос больше доступного не ошибка: соседей не больше, чем примеров.
    many = service.explain(
        f"{SECRET} refund please", {"refund": _spec()}, decisions, neighbors=50
    )
    assert 1 <= len(many["refund"]["neighbors"]) <= 12


class _Remote:
    name = "remote"
    capabilities = Capabilities()

    def __init__(self, decisions):
        self._decisions = decisions

    def decide(self, state, questions, **kwargs):
        return BackendResult(decisions=dict(self._decisions), usage={})

    def decide_many(self, states, questions, **kwargs):
        return [self.decide(state, questions) for state in states]


def test_explain_not_available_for_remote_backend(tmp_path, monkeypatch):
    service = _service(tmp_path)
    decisions = service.decide(f"{SECRET} refund please", {"refund": _spec()})
    monkeypatch.setattr(server_main, "backend", _Remote(decisions))
    with TestClient(server_main.app) as client:
        payload = _post(client, explain=True)
    assert "explanations" not in payload


@pytest.mark.parametrize("error", [ValueError, KeyError, IndexError, RuntimeError])
def test_explain_failure_does_not_break_decision(tmp_path, monkeypatch, error):
    service = _service(tmp_path)

    def boom(*args, **kwargs):
        raise error("broken explain")

    monkeypatch.setattr(service, "explain", boom)
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))
    with TestClient(server_main.app) as client:
        payload = _post(client, explain=True)
    assert "refund" in payload["decisions"]
    assert "explanations" not in payload


def test_explain_follows_question_router(tmp_path):
    service = DecisionService(
        dim=64,
        checkpoint_dir=_pack(tmp_path),
        question_router="exact",
        decision_threshold=0.6,
    )
    service.warmup()
    spec = _spec()
    questions = {"refund_please": spec}
    state = f"{SECRET} please refund my payment"
    backend = LocalHeadsBackend(service)
    decisions = backend.decide(state, questions).decisions
    explanations = service.explain(state, questions, decisions)

    # Парафраз имени объясняется головой пака, а не случайной ad-hoc головой.
    entry = explanations["refund_please"]
    assert entry["calibration"]["ece"] is not None
    assert entry["neighbors"]
    assert entry["options"]


def test_explain_calibration_keeps_explicit_nulls(monkeypatch):
    service = DecisionService(dim=64)
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))
    with TestClient(server_main.app) as client:
        payload = _post(client, explain=True)
    calibration = payload["explanations"]["refund"]["calibration"]
    # Неизвестные значения остаются явными null, а не исчезают из ответа.
    assert "ece" in calibration and calibration["ece"] is None
    assert "threshold" in calibration and calibration["threshold"] is None
    assert calibration["temperature"] is not None


def test_explain_invalid_payload_does_not_break_decision(tmp_path, monkeypatch):
    service = _service(tmp_path)

    def broken(*args, **kwargs):
        return {"refund": {"options": "broken", "calibration": {}}}

    monkeypatch.setattr(service, "explain", broken)
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))
    with TestClient(server_main.app) as client:
        payload = _post(client, explain=True)
    assert "refund" in payload["decisions"]
    assert "explanations" not in payload


def test_decision_threshold_parsing(monkeypatch):
    monkeypatch.delenv("DECISION_CASCADE_THRESHOLD", raising=False)
    assert server_main._decision_threshold() is None
    monkeypatch.setenv("DECISION_CASCADE_THRESHOLD", "  ")
    assert server_main._decision_threshold() is None
    monkeypatch.setenv("DECISION_CASCADE_THRESHOLD", "0.6")
    assert server_main._decision_threshold() == 0.6
    monkeypatch.setenv("DECISION_CASCADE_THRESHOLD", "0.6.0")
    assert server_main._decision_threshold() is None
    monkeypatch.setenv("DECISION_CASCADE_THRESHOLD", "1.5")
    assert server_main._decision_threshold() is None
    monkeypatch.setenv("DECISION_CASCADE_THRESHOLD", "nan")
    assert server_main._decision_threshold() is None


def test_option_scores_for_all_types():
    noul = option_scores(NoulResult(noul=0.8, confidence=0.6))
    assert noul == [{"label": "yes", "score": 0.8}, {"label": "no", "score": pytest.approx(0.2)}]
    choice = option_scores(
        ChoiceResult(choice="a", probabilities={"a": 0.7, "b": 0.3})
    )
    assert choice == [{"label": "a", "score": 0.7}, {"label": "b", "score": 0.3}]
    score = option_scores(
        ScoreResult(score=0.4, probabilities={"low": 0.6, "high": 0.4})
    )
    assert score == [{"label": "low", "score": 0.6}, {"label": "high", "score": 0.4}]


def test_neighbor_matches_by_type():
    noul = NoulResult(noul=0.7, confidence=0.4)
    assert neighbor_matches(noul, 1) is True
    assert neighbor_matches(noul, 0) is False
    choice = ChoiceResult(choice="b", probabilities={"a": 0.2, "b": 0.8})
    assert neighbor_matches(choice, "b") is True
    assert neighbor_matches(choice, "a") is False
    score = ScoreResult(score=1.0, probabilities={"low": 0.1, "high": 0.9})
    assert neighbor_matches(score, 1) is True
    assert neighbor_matches(score, 0) is False


def test_explain_choice_and_score(tmp_path):
    service = DecisionService(dim=64)
    choice_spec = ChoiceSpec(
        instructions="Куда направить тикет?", options=("billing", "tech")
    )
    score_spec = ScoreSpec(
        instructions="Насколько срочно?", levels=("low", "mid", "high")
    )
    questions = {"route": choice_spec, "urgency": score_spec}
    decisions = service.decide("ticket", questions)
    explanations = service.explain("ticket", questions, decisions, neighbors=0)

    route_labels = {item["label"] for item in explanations["route"]["options"]}
    assert route_labels == {"billing", "tech"}
    urgency_labels = {item["label"] for item in explanations["urgency"]["options"]}
    assert urgency_labels == {"low", "mid", "high"}
    assert "neighbors" not in explanations["route"]
