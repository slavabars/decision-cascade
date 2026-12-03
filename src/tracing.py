"""OpenTelemetry-трейсы: HTTP-запрос, энкодер, головы, сэмплинг и внешний вызов.

Инструментирование построено на ``opentelemetry-api``: без настроенного
провайдера все спаны — no-op, поэтому библиотека не навязывает экспортёр.
Приложение включает трейсы явно:

- ``DECISION_OTEL=1`` — включить;
- ``DECISION_OTEL_ENDPOINT`` (или стандартный ``OTEL_EXPORTER_OTLP_ENDPOINT``) —
  OTLP HTTP-экспортёр (нужен extra ``decision-cascade[otel]``);
- ``DECISION_OTEL_EXPORTER=console`` — вывод в stdout без лишних зависимостей;
- ``DECISION_OTEL_SAMPLE_RATIO`` — доля трейсов, по умолчанию 1.0;
- ``DECISION_OTEL_SERVICE_NAME`` — имя сервиса, по умолчанию ``decision-cascade``.

В атрибуты попадают только счётчики, типы, бэкенд и длительности. ``state``,
изображения, тексты вопросов и ответы не пишутся никогда.
"""
from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace

from src import __version__

TRACER_NAME = "decision-cascade"
DEFAULT_SERVICE_NAME = "decision-cascade"

_TRACER: trace.Tracer = trace.get_tracer(TRACER_NAME)


def enabled(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return env.get("DECISION_OTEL", "0").strip().lower() in {"1", "true", "yes"}


def _sample_ratio(env: Mapping[str, str]) -> float:
    raw = env.get("DECISION_OTEL_SAMPLE_RATIO", "1.0").strip() or "1.0"
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(
            f"DECISION_OTEL_SAMPLE_RATIO must be a number in [0, 1], got {raw!r}"
        ) from exc
    if not 0.0 <= value <= 1.0:
        raise RuntimeError(
            f"DECISION_OTEL_SAMPLE_RATIO must be in [0, 1], got {raw!r}"
        )
    return value


def build_provider(
    env: Mapping[str, str] | None = None,
    *,
    exporter: Any | None = None,
):
    """Собрать ``TracerProvider``; ``exporter`` подставляется в тестах."""
    env = os.environ if env is None else env
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

    if exporter is None:
        name = env.get("DECISION_OTEL_EXPORTER", "").strip().lower()
        endpoint = (
            env.get("DECISION_OTEL_ENDPOINT", "").strip()
            or env.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
        )
        if name == "console":
            from opentelemetry.sdk.trace.export import ConsoleSpanExporter

            exporter = ConsoleSpanExporter()
        elif endpoint and name in ("", "otlp", "otlp-http"):
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "DECISION_OTEL needs the OTLP HTTP exporter: "
                    "pip install 'decision-cascade[otel]' or set "
                    "DECISION_OTEL_EXPORTER=console"
                ) from exc
            exporter = OTLPSpanExporter(endpoint=endpoint)
        else:
            raise RuntimeError(
                "DECISION_OTEL=1 requires DECISION_OTEL_ENDPOINT "
                "(OTLP HTTP) or DECISION_OTEL_EXPORTER=console"
            )
    service_name = env.get("DECISION_OTEL_SERVICE_NAME", DEFAULT_SERVICE_NAME)
    provider = TracerProvider(
        resource=Resource.create(
            {"service.name": service_name, "service.version": __version__}
        ),
        sampler=ParentBased(TraceIdRatioBased(_sample_ratio(env))),
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


def configure_tracing(
    env: Mapping[str, str] | None = None, *, exporter: Any | None = None
) -> bool:
    """Включить провайдер из окружения; ``False`` — трейсы выключены."""
    global _TRACER
    env = os.environ if env is None else env
    if not enabled(env):
        return False
    provider = build_provider(env, exporter=exporter)
    trace.set_tracer_provider(provider)
    _TRACER = trace.get_tracer(TRACER_NAME)
    return True


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[trace.Span]:
    """Спан с атрибутами; ``None``-атрибуты пропускаются."""
    with _TRACER.start_as_current_span(name) as current:
        for key, value in attributes.items():
            if value is not None:
                current.set_attribute(key, value)
        yield current


__all__ = [
    "DEFAULT_SERVICE_NAME",
    "TRACER_NAME",
    "build_provider",
    "configure_tracing",
    "enabled",
    "span",
]
