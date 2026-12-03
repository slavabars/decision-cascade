"""OpenTelemetry: спаны запроса, энкодера/голов и внешнего вызова без PII."""
from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from api.server.main import app
from api.server.service import DecisionService
from eval.competitors.mocks import mock_systemone_transport
from src import tracing
from src.backends.http import HttpSystemOneBackend
from src.backends.local import LocalHeadsBackend
from src.sampler.questions import NoulSpec


@pytest.fixture
def span_exporter(monkeypatch) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_TRACER", provider.get_tracer("test"))
    return exporter


def _questions() -> dict[str, Any]:
    return {"urgent": NoulSpec(instructions="Is it urgent?")}


def _by_name(exporter: InMemorySpanExporter) -> dict[str, Any]:
    return {span.name: span for span in exporter.get_finished_spans()}


def _attributes(span: Any) -> dict[str, Any]:
    return dict(span.attributes or {})


def test_service_emits_stage_spans_without_state(span_exporter):
    service = DecisionService(seed=0)
    state = "SECRET-STATE"

    service.decide(state, _questions())

    spans = _by_name(span_exporter)
    assert {
        "decision.decide",
        "decision.encode",
        "decision.encode_media",
        "decision.fuse",
        "decision.heads",
        "decision.sample",
    } <= set(spans)
    root = _attributes(spans["decision.decide"])
    assert root["decision.questions"] == 1
    assert root["decision.media"] is False
    assert _attributes(spans["decision.encode"])["decision.feature_dim"] == 64
    for span in spans.values():
        assert state not in str(_attributes(span))


def test_decide_many_reports_states(span_exporter):
    service = DecisionService(seed=0)

    service.decide_many(["one", "two"], _questions())

    spans = _by_name(span_exporter)
    assert _attributes(spans["decision.decide_many"])["decision.states"] == 2
    assert _attributes(spans["decision.encode"])["decision.prompts"] == 2


def test_local_backend_span(span_exporter):
    backend = LocalHeadsBackend(DecisionService(seed=0))

    backend.decide("SECRET-STATE", _questions())

    span = _by_name(span_exporter)["decision.backend"]
    attributes = _attributes(span)
    assert attributes["decision.backend"] == "local"
    assert attributes["decision.questions"] == 1
    assert "SECRET-STATE" not in str(attributes)


def test_remote_backend_span_has_status_and_no_state(span_exporter):
    backend = HttpSystemOneBackend(
        "http://remote.test",
        model="mock",
        transport=mock_systemone_transport(seed=0),
    )
    state = "SECRET-STATE"

    backend.decide(state, _questions())

    span = _by_name(span_exporter)["decision.remote"]
    attributes = _attributes(span)
    assert attributes["decision.backend"] == "mock"
    assert attributes["server.address"] == "remote.test"
    assert attributes["http.response.status_code"] == 200
    assert state not in str(attributes)


def test_http_request_span(span_exporter):
    response = TestClient(app).get("/info")

    assert response.status_code == 200
    span = _by_name(span_exporter)["http.server"]
    attributes = _attributes(span)
    assert attributes["http.request.method"] == "GET"
    assert attributes["http.route"] == "/info"
    assert attributes["http.response.status_code"] == 200
    assert "state" not in str(attributes)


def test_span_skips_none_attributes(span_exporter):
    with tracing.span("test.span", present=1, missing=None):
        pass

    attributes = _attributes(_by_name(span_exporter)["test.span"])
    assert attributes == {"present": 1}


def test_enabled_parses_env():
    assert tracing.enabled({"DECISION_OTEL": "1"}) is True
    assert tracing.enabled({"DECISION_OTEL": "yes"}) is True
    assert tracing.enabled({"DECISION_OTEL": "0"}) is False
    assert tracing.enabled({}) is False


def test_build_provider_requires_exporter_or_endpoint():
    with pytest.raises(RuntimeError, match="DECISION_OTEL_ENDPOINT"):
        tracing.build_provider({"DECISION_OTEL": "1"})


def test_build_provider_validates_sample_ratio():
    with pytest.raises(RuntimeError, match="SAMPLE_RATIO"):
        tracing.build_provider(
            {
                "DECISION_OTEL": "1",
                "DECISION_OTEL_EXPORTER": "console",
                "DECISION_OTEL_SAMPLE_RATIO": "1.5",
            }
        )


def test_build_provider_accepts_injected_exporter():
    provider = tracing.build_provider(
        {"DECISION_OTEL": "1", "DECISION_OTEL_SERVICE_NAME": "test-service"},
        exporter=InMemorySpanExporter(),
    )
    assert provider.resource.attributes["service.name"] == "test-service"
    provider.shutdown()


def test_configure_tracing_is_off_by_default(monkeypatch):
    monkeypatch.delenv("DECISION_OTEL", raising=False)
    assert tracing.configure_tracing() is False
