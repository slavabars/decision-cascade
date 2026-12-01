"""Дрейф-монитор: accuracy/ECE по вопросам в `/v1/stats`, без `state`."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from api.server import main
from api.server.stats import _expected_calibration_error, drift_report
from src.feedback_store import predicted_probability
from src.schemas import ChoiceResult, NoulResult, ScoreResult


def _noul(probability: float, correct: bool = True):
    return (NoulResult(noul=probability, confidence=probability), correct)


@pytest.mark.parametrize(
    ("decision", "expected"),
    [
        (NoulResult(noul=0.2, confidence=0.2), 0.8),
        (NoulResult(noul=0.5, confidence=0.5), 0.5),
        (NoulResult(noul=0.95, confidence=0.9), 0.95),
        (NoulResult(noul=5.0, confidence=0.9), 1.0),
        (ChoiceResult(choice="a", confidence=0.7), 0.7),
        (
            ScoreResult(
                score=0.5, probabilities={"a": 0.3, "b": 0.9}, confidence=0.7
            ),
            0.9,
        ),
    ],
)
def test_predicted_probability_branches(decision, expected):
    assert predicted_probability(decision) == pytest.approx(expected)


def test_ece_of_empty_rows_is_zero():
    assert _expected_calibration_error([]) == 0.0


def test_ece_zero_when_confident_and_correct():
    assert _expected_calibration_error([(0.95, True)] * 20) < 0.06


def test_ece_high_when_confident_and_wrong():
    assert _expected_calibration_error([(0.95, False)] * 20) > 0.9


def test_drift_report_flags_question_and_hides_unpacked_names():
    examples = {
        "refund": [_noul(0.95, correct=False)] * 20,
        "secret_q": [_noul(0.6, correct=True)],
    }
    report = drift_report(
        examples, known={"refund"}, ece_threshold=0.15, min_examples=20
    )

    assert report["questions"]["refund"]["examples"] == 20
    assert report["questions"]["refund"]["drift"] is True
    assert report["questions"]["refund"]["accuracy"] == 0.0
    assert report["unpacked"] == {"questions": 1, "examples": 1}
    assert "secret_q" not in json.dumps(report)


def test_drift_is_unknown_below_min_examples():
    report = drift_report(
        {"refund": [_noul(0.95, correct=False)] * 3},
        known={"refund"},
        min_examples=20,
    )
    assert report["questions"]["refund"]["drift"] is None


def test_drift_report_skips_broken_decisions():
    report = drift_report(
        {"refund": [(object(), True), _noul(0.9, correct=True)]},
        known={"refund"},
        min_examples=1,
    )
    assert report["questions"]["refund"]["examples"] == 1


def test_drift_report_skips_malformed_bucket_items():
    report = drift_report(
        {"refund": [None, _noul(0.9, correct=True)]},
        known={"refund"},
        min_examples=1,
    )
    assert report["questions"]["refund"]["examples"] == 1
    assert report["questions"]["refund"]["drift"] is False


def test_drift_uses_max_probability_for_choice_and_score():
    rows = [
        (
            ChoiceResult(
                choice="a", probabilities={"a": 0.8, "b": 0.2}, confidence=0.6
            ),
            True,
        ),
        (
            ScoreResult(
                score=0.5,
                probabilities={"low": 0.2, "high": 0.8},
                confidence=0.6,
                legend=("low", "high"),
            ),
            True,
        ),
    ]
    report = drift_report({"q": rows}, known={"q"}, min_examples=1)
    item = report["questions"]["q"]
    assert item["accuracy"] == 1.0
    assert item["ece"] == pytest.approx(0.2)


class _Engine:
    def __init__(self, catalog: list[dict]):
        self._catalog = catalog

    def info(self) -> dict:
        return {"heads": [], "heads_cache": None}

    def catalog(self) -> list[dict]:
        return list(self._catalog)


class _Counters:
    def __init__(self, engine, counts, examples):
        self.engine = engine
        self.example_counts = counts
        self.few_shot_questions = []
        self.few_shot_n = 10
        self._examples = examples

    def feedback_examples(self):
        return self._examples


def _payload_with_drift():
    engine = _Engine([{"name": "refund", "ece": 0.05, "gate": "ok"}])
    counters = _Counters(
        engine,
        {"refund": 20, "secret_q": 1},
        {
            "refund": [_noul(0.9, correct=True)] * 20,
            "secret_q": [_noul(0.9, correct=False)],
        },
    )
    return engine, counters


def test_stats_payload_contains_drift_without_state(monkeypatch):
    _, counters = _payload_with_drift()
    monkeypatch.setattr(main, "backend", counters)

    payload = main._stats_payload()

    drift = payload["calibration"]["drift"]
    assert drift["questions"]["refund"]["examples"] == 20
    assert drift["questions"]["refund"]["drift"] is False
    assert drift["unpacked"] == {"questions": 1, "examples": 1}
    body = json.dumps(payload)
    assert "secret_q" not in body
    assert "state" not in body


def test_stats_endpoint_exposes_drift(monkeypatch):
    _, counters = _payload_with_drift()
    monkeypatch.setattr(main, "backend", counters)

    response = TestClient(main.app).get("/v1/stats")

    assert response.status_code == 200
    assert response.json()["calibration"]["drift"]["questions"]["refund"]


def test_drift_threshold_comes_from_environment(monkeypatch):
    monkeypatch.setenv("DECISION_DRIFT_ECE", "0.0")
    monkeypatch.setenv("DECISION_DRIFT_MIN_EXAMPLES", "1")
    engine, counters = _payload_with_drift()
    monkeypatch.setattr(main, "backend", counters)

    drift = main._calibration_payload(engine)["drift"]

    assert drift["ece_threshold"] == 0.0
    assert drift["min_examples"] == 1
    assert drift["questions"]["refund"]["drift"] is True


def test_no_feedback_examples_means_no_drift(monkeypatch):
    engine = _Engine([{"name": "refund", "ece": 0.05, "gate": "ok"}])
    counters = _Counters(engine, {"refund": 0}, {})
    monkeypatch.setattr(main, "backend", counters)

    assert main._calibration_payload(engine)["drift"] is None


@pytest.mark.parametrize("value", ["abc", "nan", "2.0", ""])
def test_drift_ece_invalid_value_falls_back(monkeypatch, value):
    monkeypatch.setenv("DECISION_DRIFT_ECE", value)
    assert main._drift_options()[0] == 0.15


@pytest.mark.parametrize("value", ["abc", "0", "20.5", "5000"])
def test_drift_min_examples_invalid_value_falls_back(monkeypatch, value):
    monkeypatch.setenv("DECISION_DRIFT_MIN_EXAMPLES", value)
    assert main._drift_options()[1] == 20


def test_drift_failure_does_not_break_stats(monkeypatch):
    engine = _Engine([{"name": "refund", "ece": 0.05, "gate": "ok"}])

    class _Broken(_Counters):
        def feedback_examples(self):
            raise RuntimeError("broken drift")

    counters = _Broken(engine, {"refund": 1}, {})
    monkeypatch.setattr(main, "backend", counters)

    assert main._calibration_payload(engine)["drift"] is None
    assert TestClient(main.app).get("/v1/stats").status_code == 200


def test_stats_survives_invalid_drift_env(monkeypatch):
    monkeypatch.setenv("DECISION_DRIFT_MIN_EXAMPLES", "abc")
    _, counters = _payload_with_drift()
    monkeypatch.setattr(main, "backend", counters)

    response = TestClient(main.app).get("/v1/stats")

    assert response.status_code == 200
    assert response.json()["calibration"]["drift"]["min_examples"] == 20
