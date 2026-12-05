"""Python SDK для decision-cascade API: типизированный клиент с валидацией."""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self

import httpx
from pydantic import BaseModel, Field

from src.schemas import SCHEMA_VERSION
from src.versioning import is_compatible

QuestionPayload = dict[str, Any]
StatePayload = str | Mapping[str, Any]


def canonical_state(value: StatePayload) -> str:
    """Приводит состояние к строке, которую сервер увидит без изменений.

    Сервер не парсит ``state``: это непрозрачная строка, и её содержимое —
    включая порядок ключей и пробелы — входит в промпт энкодера. Если состояние
    задано JSON-объектом, клиент сериализует его канонически (``sort_keys``,
    компактные разделители), чтобы одинаковые данные с разным порядком ключей
    давали один и тот же промпт. Строка возвращается как есть: обычный текст и
    уже сериализованный JSON клиент не трогает.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return json.dumps(
            dict(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
    raise TypeError(
        "canonical_state expects str or Mapping, "
        f"got {type(value).__name__}"
    )


class _NoulOut(BaseModel):
    type: Literal["noul"] = "noul"
    noul: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)


class _ChoiceOut(BaseModel):
    type: Literal["choice"] = "choice"
    choice: str
    probabilities: dict[str, float]
    confidence: float = Field(..., ge=0.0, le=1.0)


class _ScoreOut(BaseModel):
    type: Literal["score"] = "score"
    score: float
    probabilities: dict[str, float]
    confidence: float = Field(..., ge=0.0, le=1.0)
    legend: list[str]


_Out = Annotated[
    _NoulOut | _ChoiceOut | _ScoreOut, Field(discriminator="type")
]


class _Response(BaseModel):
    schema_version: str
    decision_id: str | None = None
    decisions: dict[str, _Out]
    explanations: dict[str, Any] | None = None


class _FeedbackQuestion(BaseModel):
    question: str
    accepted: int = Field(..., ge=0)
    examples: int = Field(..., ge=0)
    reference: int = Field(..., ge=0)
    retrained: bool


class _FeedbackResponse(BaseModel):
    accepted: int = Field(..., ge=0)
    questions: list[_FeedbackQuestion]


def validate_response(payload: dict[str, Any]) -> list[str] | None:
    """Проверяет ответ API на соответствие типизированному контракту.

    Версия схемы должна быть совместима по major (аддитивные minor-изменения не
    ломают клиент), см. ``src/versioning.py``.
    """
    schema_version = payload.get("schema_version")
    if not isinstance(schema_version, str) or not is_compatible(
        SCHEMA_VERSION, schema_version
    ):
        raise ValueError(
            f"schema_version mismatch: expected major of {SCHEMA_VERSION}, "
            f"got {schema_version!r}"
        )
    _Response.model_validate(payload)
    for name, res in payload["decisions"].items():
        probs = res.get("probabilities")
        if probs is not None:
            if abs(sum(probs.values()) - 1.0) > 1e-6:
                raise ValueError(f"decision {name!r}: probabilities must sum to 1.0")
            if any(p < 0.0 for p in probs.values()):
                raise ValueError(f"decision {name!r}: probabilities must be non-negative")
    return None


def decisions_payload(
    state: StatePayload,
    questions: dict[str, QuestionPayload],
    *,
    explain: bool = False,
    images: list[str] | None = None,
    videos: list[str] | None = None,
    media_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Тело ``POST /decisions``; ``state`` канонизируется один раз."""
    payload: dict[str, Any] = {
        "state": canonical_state(state),
        "questions": questions,
    }
    if explain:
        payload["explain"] = True
    if images is not None:
        payload["images"] = images
    if videos is not None:
        payload["videos"] = videos
    if media_kwargs is not None:
        payload["media_kwargs"] = media_kwargs
    return payload


def parse_decisions(body: dict[str, Any]) -> dict[str, Any]:
    """Проверить типизированный ответ и вернуть его без изменений."""
    validate_response(body)
    return body


def parse_feedback(body: dict[str, Any]) -> dict[str, Any]:
    """Проверить ответ ``POST /v1/feedback``."""
    _FeedbackResponse.model_validate(body)
    return body


class DecisionClient:
    """Синхронный клиент; потокобезопасен на уровне ``httpx.Client``."""
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self._client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def decisions(
        self,
        state: StatePayload,
        questions: dict[str, QuestionPayload],
        *,
        explain: bool = False,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        media_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Решения по вопросам; ``explain=True`` добавляет ``explanations``.

        ``state`` — непрозрачная строка. Словарь сериализуется канонически
        (:func:`canonical_state`), чтобы порядок ключей не менял промпт.
        ``images``/``videos`` — пути внутри ``DECISION_MEDIA_ROOT`` или data-URI;
        видео требует ffmpeg на сервере.
        """
        resp = self._client.post(
            "/decisions",
            json=decisions_payload(
                state,
                questions,
                explain=explain,
                images=images,
                videos=videos,
                media_kwargs=media_kwargs,
            ),
        )
        resp.raise_for_status()
        return parse_decisions(resp.json())

    def feedback(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        """Прислать размеченные примеры решений (few-shot риск-модели).

        ``examples`` — список вида
        ``{"question": ..., "decision": <решение из decisions()>, "correct": bool}``:
        повторяется именно решение, которое сервер уже отдавал, состояние кодировать
        заново не нужно. В ответе — сколько примеров накоплено по вопросу и не
        достигнут ли порог `DECISION_RISK_FEW_SHOT_N` (тогда риск-модель вопроса
        переобучена). Если бэкенд обратную связь не принимает, сервер отвечает
        ``409 FEEDBACK_UNSUPPORTED`` — это ``httpx.HTTPStatusError``.
        """
        resp = self._client.post("/v1/feedback", json={"examples": examples})
        resp.raise_for_status()
        return parse_feedback(resp.json())

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

class AsyncDecisionClient:
    """Асинхронный клиент с тем же контрактом, что и :class:`DecisionClient`."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._client = httpx.AsyncClient(
            base_url=base_url, timeout=timeout, transport=transport
        )

    async def decisions(
        self,
        state: StatePayload,
        questions: dict[str, QuestionPayload],
        *,
        explain: bool = False,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        media_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Асинхронный ``POST /decisions``; контракт совпадает с sync-клиентом."""
        resp = await self._client.post(
            "/decisions",
            json=decisions_payload(
                state,
                questions,
                explain=explain,
                images=images,
                videos=videos,
                media_kwargs=media_kwargs,
            ),
        )
        resp.raise_for_status()
        return parse_decisions(resp.json())

    async def feedback(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        """Асинхронный ``POST /v1/feedback``; контракт совпадает с sync-клиентом."""
        resp = await self._client.post("/v1/feedback", json={"examples": examples})
        resp.raise_for_status()
        return parse_feedback(resp.json())

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()
