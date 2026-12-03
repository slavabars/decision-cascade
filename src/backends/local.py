"""Локальный бэкенд: решения считаются встроенными головами на CPU/GPU."""
from __future__ import annotations

from typing import Any

from src import tracing
from src.backends.base import (
    TEXT,
    BackendResult,
    Capabilities,
    LocalEngine,
    backend_readiness,
    decide_many_states,
)
from src.sampler.questions import ChoiceSpec, QuestionSpec


class LocalHeadsBackend:
    """Оборачивает локальный движок голов и объявляет его модальности."""

    def __init__(self, engine: LocalEngine, name: str = "local"):
        self.engine = engine
        self.name = name
        supported = getattr(engine, "modalities", frozenset({TEXT}))
        self.capabilities = Capabilities(modalities=frozenset(supported))

    def readiness(self) -> dict[str, Any]:
        """Готовность локального движка: загружен ли энкодер и есть ли головы."""
        report = backend_readiness(self.engine)
        report.setdefault("backend", self.name)
        return report

    def _trained(self, questions: dict[str, QuestionSpec]) -> bool | None:
        """Обучены ли головы под схему (``None`` — движок не сообщает)."""
        is_trained = getattr(self.engine, "is_trained", None)
        if callable(is_trained):
            return bool(is_trained(questions))
        return None

    def _route(
        self, questions: dict[str, QuestionSpec]
    ) -> tuple[dict[str, QuestionSpec], dict[str, str]]:
        route = getattr(self.engine, "route", None)
        if callable(route):
            return route(questions)
        return questions, {}

    @staticmethod
    def _remap(
        decisions: dict[str, Any], transfers: dict[str, str]
    ) -> dict[str, Any]:
        if not transfers:
            return decisions
        by_target: dict[str, list[str]] = {}
        for original, target in transfers.items():
            by_target.setdefault(target, []).append(original)
        remapped = {
            name: result
            for name, result in decisions.items()
            if name not in by_target
        }
        for target, originals in by_target.items():
            result = decisions[target]
            for original in originals:
                remapped[original] = result
        return remapped

    @staticmethod
    def _usage(
        count: int,
        trained: bool | None,
        transfers: dict[str, str],
    ) -> dict[str, Any]:
        usage: dict[str, Any] = {
            "questions": count,
            "trained": trained,
        }
        if transfers:
            usage["transferred"] = len(transfers)
        return usage

    def decide(
        self,
        state: str,
        questions: dict[str, QuestionSpec],
        *,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        media_kwargs: dict[str, Any] | None = None,
    ) -> BackendResult:
        original_count = len(questions)
        with tracing.span(
            "decision.backend",
            **{"decision.backend": "local", "decision.questions": original_count},
        ) as current:
            routed, transfers = self._route(questions)
            decisions = self.engine.decide(
                state,
                routed,
                images=images,
                videos=videos,
                media_kwargs=media_kwargs,
            )
            usage = self._usage(original_count, self._trained(routed), transfers)
            if getattr(self.engine, "choice_head", None) == "option_scoring" and any(
                isinstance(spec, ChoiceSpec) for spec in routed.values()
            ):
                usage["route"] = "option_scoring"
            current.set_attribute("decision.transfers", len(transfers))
            return BackendResult(
                decisions=self._remap(decisions, transfers),
                usage=usage,
            )

    def decide_many(
        self,
        states: list[str],
        questions: dict[str, QuestionSpec],
        *,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        media_kwargs: dict[str, Any] | None = None,
    ) -> list[BackendResult]:
        """Батч: если движок умеет ``decide_many`` (без медиа) — один прогон энкодера."""
        engine_many = getattr(self.engine, "decide_many", None)
        text_only = images is None and videos is None and media_kwargs is None
        if engine_many is None or not text_only:
            return decide_many_states(
                self,
                states,
                questions,
                images=images,
                videos=videos,
                media_kwargs=media_kwargs,
            )
        original_count = len(questions)
        with tracing.span(
            "decision.backend_many",
            **{
                "decision.backend": "local",
                "decision.states": len(states),
                "decision.questions": original_count,
            },
        ) as current:
            routed, transfers = self._route(questions)
            decisions_list = engine_many(states, routed)
            # trained читаем после прогона: голы могли загрузиться только сейчас.
            usage = self._usage(
                original_count, self._trained(routed), transfers
            )
            if getattr(self.engine, "choice_head", None) == "option_scoring" and any(
                isinstance(spec, ChoiceSpec) for spec in routed.values()
            ):
                usage["route"] = "option_scoring"
            current.set_attribute("decision.transfers", len(transfers))
            return [
                BackendResult(
                    decisions=self._remap(decisions, transfers),
                    usage=dict(usage),
                )
                for decisions in decisions_list
            ]
