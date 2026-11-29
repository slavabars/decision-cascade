"""Ответ внешнего SystemOne недоверенный: диапазоны, finite, типы."""
from __future__ import annotations

import json

import httpx
import pytest

from src.backends.http import HttpSystemOneBackend
from src.errors import RemoteBackendError
from src.sampler.questions import ChoiceSpec, NoulSpec, ScoreSpec


def _backend(payload: object) -> HttpSystemOneBackend:
    body = json.dumps(payload, allow_nan=True)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=body, headers={"content-type": "application/json"}
        )

    return HttpSystemOneBackend(
        "http://systemone.test", transport=httpx.MockTransport(handler)
    )


def _noul() -> dict[str, NoulSpec]:
    return {"q": NoulSpec("?")}


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "noul", "probability": 5.0, "confidence": 1.0},
        {"type": "noul", "probability": -0.1, "confidence": 0.5},
        {"type": "noul", "probability": float("nan"), "confidence": 0.5},
        {"type": "noul", "probability": float("inf"), "confidence": 0.5},
        {"type": "noul", "probability": 0.5, "confidence": 2.0},
        {"type": "choice", "choice": 42, "probabilities": {"a": 1.0}},
        {"type": "choice", "choice": "c", "probabilities": {"a": 0.5, "b": 0.5}},
        {"type": "choice", "choice": "a", "probabilities": {"a": float("nan")}},
        {"type": "score", "score": 1.0, "probabilities": {"a": 1.0}, "legend": []},
        {
            "type": "score",
            "score": -1.0,
            "probabilities": {"low": 0.5, "high": 0.5},
            "legend": ["low", "high"],
        },
        {
            "type": "score",
            "score": 2.0,
            "probabilities": {"low": 0.5, "high": 0.5},
            "legend": ["low", "high"],
        },
        {"type": "unknown"},
        "not-an-object",
    ],
)
def test_invalid_external_answer_is_rejected(answer):
    backend = _backend({"answers": {"q": answer}})
    with pytest.raises(RemoteBackendError):
        backend.decide("state", _noul())


@pytest.mark.parametrize(
    "payload",
    [
        {"answers": []},
        {"answers": None},
        {"usage": []},
        [],
    ],
)
def test_invalid_envelope_is_rejected(payload):
    backend = _backend(payload)
    with pytest.raises(RemoteBackendError):
        backend.decide("state", _noul())


@pytest.mark.parametrize(
    "usage",
    [
        {"escalated": "x"},
        {"escalated": -1},
        {"escalated": 1.5},
        {"trained": "yes"},
        {"reason": 42},
    ],
)
def test_invalid_usage_is_rejected(usage):
    backend = _backend(
        {
            "answers": {"q": {"type": "noul", "probability": 0.7}},
            "usage": usage,
        }
    )
    with pytest.raises(RemoteBackendError):
        backend.decide("state", _noul())


def test_unknown_usage_keys_are_preserved_for_compatibility():
    backend = _backend(
        {
            "answers": {"q": {"type": "noul", "probability": 0.7}},
            "usage": {"trained": False, "tokens": 3},
        }
    )
    result = backend.decide("state", _noul())
    assert result.usage == {"trained": False, "tokens": 3}


def test_valid_noul_response_is_accepted():
    backend = _backend({"answers": {"q": {"type": "noul", "probability": 0.7}}})
    result = backend.decide("state", _noul())
    assert result.decisions["q"].noul == pytest.approx(0.7)
    assert result.decisions["q"].confidence == pytest.approx(0.4)


def test_rounded_choice_probabilities_are_normalized():
    backend = _backend(
        {
            "answers": {
                "q": {
                    "type": "choice",
                    "choice": "a",
                    "probabilities": {"a": 0.50005, "b": 0.5},
                }
            }
        }
    )
    result = backend.decide("state", {"q": ChoiceSpec("?", ("a", "b"))})
    probabilities = result.decisions["q"].probabilities
    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_valid_score_response_is_accepted():
    backend = _backend(
        {
            "answers": {
                "q": {
                    "type": "score",
                    "score": 1.0,
                    "probabilities": {"low": 0.2, "high": 0.8},
                    "legend": ["low", "high"],
                }
            }
        }
    )
    result = backend.decide("state", {"q": ScoreSpec("?", ("low", "high"))})
    assert result.decisions["q"].legend == ("low", "high")
    assert result.decisions["q"].confidence == pytest.approx(0.8)
