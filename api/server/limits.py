"""Лимиты запроса: размеры полей, число вопросов/медиа и тело запроса."""
from __future__ import annotations

import json
import math
import os
from typing import Annotated

from pydantic import Field


def parse_dim(name: str, raw: str | None, *, default: int, lo: int, hi: int) -> int:
    """Разбирает размерность/лимит из окружения и держит её в разумных границах."""
    value = default if raw is None else raw
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"{name} must be an int in [{lo}, {hi}], got {value!r}"
        ) from exc
    if not lo <= parsed <= hi:
        raise RuntimeError(f"{name} must be in [{lo}, {hi}], got {parsed}")
    return parsed


MAX_STATE_CHARS = parse_dim(
    "DECISION_MAX_STATE_CHARS",
    os.environ.get("DECISION_MAX_STATE_CHARS"),
    default=32768,
    lo=1,
    hi=10_000_000,
)
MAX_INSTRUCTIONS_CHARS = parse_dim(
    "DECISION_MAX_INSTRUCTIONS_CHARS",
    os.environ.get("DECISION_MAX_INSTRUCTIONS_CHARS"),
    default=4096,
    lo=1,
    hi=1_000_000,
)
MAX_QUESTIONS = parse_dim(
    "DECISION_MAX_QUESTIONS",
    os.environ.get("DECISION_MAX_QUESTIONS"),
    default=256,
    lo=1,
    hi=4096,
)
MAX_OPTIONS = parse_dim(
    "DECISION_MAX_OPTIONS",
    os.environ.get("DECISION_MAX_OPTIONS"),
    default=255,
    lo=2,
    hi=4096,
)
MAX_OPTION_CHARS = parse_dim(
    "DECISION_MAX_OPTION_CHARS",
    os.environ.get("DECISION_MAX_OPTION_CHARS"),
    default=1024,
    lo=1,
    hi=1_000_000,
)
MAX_MEDIA_ITEMS = parse_dim(
    "DECISION_MAX_MEDIA_ITEMS",
    os.environ.get("DECISION_MAX_MEDIA_ITEMS"),
    default=8,
    lo=1,
    hi=1024,
)
MAX_BODY_BYTES = parse_dim(
    "DECISION_MAX_BODY_BYTES",
    os.environ.get("DECISION_MAX_BODY_BYTES"),
    default=2_097_152,
    lo=0,
    hi=1_000_000_000,
)


def parse_float(
    name: str, raw: str | None, *, default: float, lo: float, hi: float
) -> float:
    """Разбирает вещественный лимит из окружения."""
    value = default if raw is None else raw
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{name} must be a number in [{lo}, {hi}]") from exc
    if not math.isfinite(parsed) or not lo <= parsed <= hi:
        raise RuntimeError(f"{name} must be a number in [{lo}, {hi}]")
    return parsed


MAX_RISK_BUDGET = parse_float(
    "DECISION_MAX_RISK_BUDGET",
    os.environ.get("DECISION_MAX_RISK_BUDGET"),
    default=1.0,
    lo=0.0,
    hi=1.0,
)
MAX_COST_UNITS = parse_float(
    "DECISION_MAX_COST_UNITS",
    os.environ.get("DECISION_MAX_COST_UNITS"),
    default=1.0,
    lo=0.0,
    hi=1_000_000.0,
)
MAX_COST_USD = parse_float(
    "DECISION_MAX_COST_USD",
    os.environ.get("DECISION_MAX_COST_USD"),
    default=1.0,
    lo=0.0,
    hi=1_000_000.0,
)
MAX_LATENCY_MS = parse_float(
    "DECISION_MAX_LATENCY_MS",
    os.environ.get("DECISION_MAX_LATENCY_MS"),
    default=5000.0,
    lo=0.0,
    hi=600_000.0,
)
ABSTAIN_CONFIDENCE = parse_float(
    "DECISION_ABSTAIN_CONFIDENCE",
    os.environ.get("DECISION_ABSTAIN_CONFIDENCE"),
    default=0.6,
    lo=0.0,
    hi=1.0,
)

StateText = Annotated[str, Field(max_length=MAX_STATE_CHARS)]
InstructionText = Annotated[str, Field(max_length=MAX_INSTRUCTIONS_CHARS)]
ShortText = Annotated[str, Field(max_length=MAX_OPTION_CHARS)]


async def _send_too_large(send) -> None:
    body = json.dumps(
        {
            "error": {
                "code": "REQUEST_TOO_LARGE",
                "message": "request body is too large",
            }
        },
        ensure_ascii=False,
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class BodySizeLimitMiddleware:
    """Ограничивает тело запроса до ``max_bytes``; 0 отключает проверку.

    Тело буферизуется до лимита и затем отдаётся приложению одним сообщением.
    Это надёжнее, чем надеяться на ``Content-Length``: chunked-запросы тоже
    ограничены.
    """

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or self.max_bytes <= 0:
            await self.app(scope, receive, send)
            return
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        raw_length = headers.get(b"content-length")
        if raw_length is not None:
            try:
                length = int(raw_length)
            except ValueError:
                length = None
            if length is not None and length > self.max_bytes:
                await _send_too_large(send)
                return
        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > self.max_bytes:
                await _send_too_large(send)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        replayed = False

        async def replay():
            nonlocal replayed
            if replayed:
                return {"type": "http.disconnect"}
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)


__all__ = [
    "ABSTAIN_CONFIDENCE",
    "MAX_BODY_BYTES",
    "MAX_COST_UNITS",
    "MAX_COST_USD",
    "MAX_INSTRUCTIONS_CHARS",
    "MAX_LATENCY_MS",
    "MAX_MEDIA_ITEMS",
    "MAX_OPTIONS",
    "MAX_OPTION_CHARS",
    "MAX_QUESTIONS",
    "MAX_RISK_BUDGET",
    "MAX_STATE_CHARS",
    "BodySizeLimitMiddleware",
    "InstructionText",
    "ShortText",
    "StateText",
    "parse_dim",
    "parse_float",
]
