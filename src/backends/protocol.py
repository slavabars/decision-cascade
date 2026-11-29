"""Чистые конвертеры протокола Jev/SystemOne (без pydantic).

Внутренние типизированные решения <-> словари ответов протокола, а также
внутренние спецификации вопросов -> тело запроса к внешнему SystemOne-сервису.
"""
from __future__ import annotations

import math
from typing import Any

from src.sampler.questions import ChoiceSpec, NoulSpec, QuestionSpec, ScoreSpec
from src.schemas import (
    ChoiceResult,
    DecisionResult,
    NoulResult,
    ScoreResult,
    confidence_max,
    confidence_noul,
    normalize_probabilities,
    validate_noul,
)


def result_to_answer(result: DecisionResult) -> dict[str, Any]:
    """Внутреннее решение -> ответ протокола (noul использует ключ ``probability``)."""
    if isinstance(result, NoulResult):
        return {
            "type": "noul",
            "probability": result.noul,
            "confidence": result.confidence,
        }
    if isinstance(result, ChoiceResult):
        return {
            "type": "choice",
            "choice": result.choice,
            "confidence": result.confidence,
            "probabilities": dict(result.probabilities or {}),
        }
    if isinstance(result, ScoreResult):
        return {
            "type": "score",
            "score": result.score,
            "confidence": result.confidence,
            "probabilities": dict(result.probabilities or {}),
            "legend": list(result.legend),
        }
    raise TypeError(f"unsupported decision result: {type(result).__name__}")


def _number(value: Any, field: str) -> float:
    """Конечное число из недоверенного ответа; bool и строки-мусор отклоняются."""
    if isinstance(value, bool):
        raise TypeError(f"{field} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _unit(value: Any, field: str) -> float:
    number = _number(value, field)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{field} must be in [0.0, 1.0]")
    return number


def _probabilities(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        raise TypeError("probabilities must be an object")
    weights: dict[str, float] = {}
    for key, raw in value.items():
        if not isinstance(key, str):
            raise TypeError("probability keys must be strings")
        weights[key] = _number(raw, f"probability for {key!r}")
    return normalize_probabilities(weights)


def answer_to_result(answer: dict[str, Any]) -> DecisionResult:
    """Ответ протокола -> внутреннее типизированное решение.

    Ответ внешнего сервиса недоверенный: диапазоны, конечность и типы
    проверяются здесь, а не в момент использования решения.
    """
    if not isinstance(answer, dict):
        raise TypeError("answer must be an object")
    kind = answer.get("type")
    if kind == "noul":
        probability = answer.get("probability", answer.get("noul"))
        if probability is None:
            raise ValueError("noul answer requires 'probability'")
        noul = validate_noul(_number(probability, "probability"))
        raw_confidence = answer.get("confidence")
        confidence = (
            confidence_noul(noul)
            if raw_confidence is None
            else _unit(raw_confidence, "confidence")
        )
        return NoulResult(noul=noul, confidence=confidence)
    if kind == "choice":
        # Внешний сервис может прислать вероятности, округлённые до 4 знаков
        # (сумма 1.0001): нормализуем сразу, иначе собственный /v1/feedback
        # отклонит решение, которое клиент нам же и вернул.
        choice = answer.get("choice")
        if not isinstance(choice, str):
            raise TypeError("choice must be a string")
        probabilities = _probabilities(answer.get("probabilities"))
        if choice not in probabilities:
            raise ValueError("choice must be one of probability keys")
        raw_confidence = answer.get("confidence")
        confidence = (
            confidence_max(probabilities)
            if raw_confidence is None
            else _unit(raw_confidence, "confidence")
        )
        return ChoiceResult(
            choice=choice,
            probabilities=probabilities,
            confidence=confidence,
        )
    if kind == "score":
        score = _number(answer.get("score"), "score")
        probabilities = _probabilities(answer.get("probabilities"))
        raw_legend = answer.get("legend")
        if not isinstance(raw_legend, (list, tuple)) or not all(
            isinstance(item, str) for item in raw_legend
        ):
            raise TypeError("legend must be a list of strings")
        legend = tuple(raw_legend)
        if len(legend) != len(probabilities):
            raise ValueError("legend length must match probabilities")
        if not 0.0 <= score <= len(legend) - 1:
            raise ValueError("score must be within legend range")
        raw_confidence = answer.get("confidence")
        confidence = (
            confidence_max(probabilities)
            if raw_confidence is None
            else _unit(raw_confidence, "confidence")
        )
        return ScoreResult(
            score=score,
            probabilities=probabilities,
            confidence=confidence,
            legend=legend,
        )
    raise ValueError(f"unsupported answer type: {kind!r}")


def spec_to_request(spec: QuestionSpec) -> dict[str, Any]:
    """Внутренняя спецификация вопроса -> тело вопроса для SystemOne-сервиса."""
    request: dict[str, Any] = {"type": _spec_type(spec), "instructions": spec.instructions}
    if isinstance(spec, NoulSpec):
        if spec.criteria:
            request["criteria"] = list(spec.criteria)
    elif isinstance(spec, ChoiceSpec):
        request["options"] = list(spec.options)
        if spec.criteria:
            request["criteria"] = dict(spec.criteria)
    elif isinstance(spec, ScoreSpec):
        request["levels"] = list(spec.levels)
        if spec.criteria:
            request["criteria"] = list(spec.criteria)
    return request


def _spec_type(spec: QuestionSpec) -> str:
    if isinstance(spec, NoulSpec):
        return "noul"
    if isinstance(spec, ChoiceSpec):
        return "choice"
    if isinstance(spec, ScoreSpec):
        return "score"
    raise TypeError(f"unsupported question spec: {type(spec).__name__}")
