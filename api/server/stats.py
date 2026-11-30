"""Счётчики `/v1/stats`: агрегаты без пользовательских строк и `state`."""
from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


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
