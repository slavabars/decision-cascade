"""Счётчики `/v1/stats`: агрегаты без пользовательских строк и `state`."""
from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.feedback_store import predicted_probability

#: Границы ECE-бина и пороги оповещения о дрейфе по умолчанию.
DRIFT_BINS = 10
DEFAULT_DRIFT_ECE = 0.15
DEFAULT_DRIFT_MIN_EXAMPLES = 20


def _expected_calibration_error(rows: Sequence[tuple[float, bool]]) -> float:
    """ECE по парам (вероятность предсказанного класса, корректность)."""
    if not rows:
        return 0.0
    counts = [0] * DRIFT_BINS
    correct = [0] * DRIFT_BINS
    confidence = [0.0] * DRIFT_BINS
    for probability, ok in rows:
        index = min(DRIFT_BINS - 1, max(0, int(probability * DRIFT_BINS)))
        counts[index] += 1
        correct[index] += 1 if ok else 0
        confidence[index] += probability
    total = len(rows)
    error = 0.0
    for index in range(DRIFT_BINS):
        if not counts[index]:
            continue
        average = confidence[index] / counts[index]
        accuracy = correct[index] / counts[index]
        error += counts[index] / total * abs(accuracy - average)
    return error


def drift_report(
    examples: Mapping[str, Sequence[tuple[Any, bool]]],
    *,
    known: set[str],
    ece_threshold: float = DEFAULT_DRIFT_ECE,
    min_examples: int = DEFAULT_DRIFT_MIN_EXAMPLES,
) -> dict[str, Any] | None:
    """Дрейф по накопленным примерам: accuracy, ECE и флаг превышения порога.

    ``known`` — имена вопросов из паков: только для них отдаются имена.
    Вопросы вне паков сворачиваются в агрегат ``unpacked`` без имён, как и в
    остальном ``/v1/stats``. Решения и метки остаются на сервере.
    """
    buckets: dict[str, list[tuple[float, bool]]] = {}
    for name, items in examples.items():
        question = str(name)
        for item in items:
            try:
                decision, flag = item
                probability = predicted_probability(decision)
            except (TypeError, ValueError, AttributeError):
                continue
            buckets.setdefault(question, []).append((probability, bool(flag)))
    if not buckets:
        return None
    questions: dict[str, dict[str, Any]] = {}
    unpacked_questions = 0
    unpacked_examples = 0
    for name in sorted(buckets):
        rows = buckets[name]
        if name not in known:
            unpacked_questions += 1
            unpacked_examples += len(rows)
            continue
        accuracy = sum(1 for _, ok in rows if ok) / len(rows)
        ece = _expected_calibration_error(rows)
        questions[name] = {
            "examples": len(rows),
            "accuracy": round(accuracy, 6),
            "ece": round(ece, 6),
            "drift": (ece > ece_threshold) if len(rows) >= min_examples else None,
        }
    return {
        "ece_threshold": ece_threshold,
        "min_examples": min_examples,
        "questions": questions,
        "unpacked": {
            "questions": unpacked_questions,
            "examples": unpacked_examples,
        },
    }


@dataclass
class Stats:
    """Потокобезопасные счётчики процесса; перезапуск их обнуляет."""

    decisions: int = 0
    abstained: int = 0
    escalated: int = 0
    routes: Counter[str] = field(default_factory=Counter)
    feedback_events: int = 0
    feedback_questions: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def observe(
        self,
        decisions: dict[str, Any],
        usage: dict[str, Any] | None,
        abstentions: dict[str, str] | None,
    ) -> None:
        payload = usage or {}
        route = str(payload.get("route") or "local")
        escalated = int(payload.get("escalated") or 0)
        with self._lock:
            self.decisions += len(decisions)
            self.abstained += len(abstentions or {})
            self.escalated += escalated
            self.routes[route] += 1

    def observe_feedback(self, questions: list[Any]) -> None:
        accepted = sum(int(getattr(item, "accepted", 0)) for item in questions)
        with self._lock:
            self.feedback_events += accepted
            self.feedback_questions += len(questions)

    def snapshot(
        self,
        *,
        cache: dict[str, Any] | None = None,
        packs: dict[str, Any] | None = None,
        calibration: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            decisions = self.decisions
            events = self.feedback_events
            return {
                "decisions": decisions,
                "abstained": self.abstained,
                "abstain_rate": (self.abstained / decisions) if decisions else 0.0,
                "escalated": self.escalated,
                "escalation_rate": (self.escalated / decisions) if decisions else 0.0,
                "routes": dict(self.routes),
                "feedback": {
                    "events": events,
                    "questions": self.feedback_questions,
                    "coverage": min(1.0, events / decisions) if decisions else 0.0,
                },
                "cache": cache,
                "packs": packs,
                "calibration": calibration,
            }

    def reset(self) -> None:
        with self._lock:
            self.decisions = 0
            self.abstained = 0
            self.escalated = 0
            self.routes.clear()
            self.feedback_events = 0
            self.feedback_questions = 0


__all__ = ["Stats"]
