"""Таблица цен провайдеров, usage.cost_usd и policy.max_cost_usd."""
from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from api.server import main as server_main
from api.server import policy as policy_module
from api.server.main import app
from src.backends.base import BackendResult, Capabilities
from src.backends.cascade import CascadeBackend
from src.backends.http import HttpSystemOneBackend
from src.pricing import PriceTable, load_price_table
from src.schemas import NoulResult

client = TestClient(app)
Q = {"type": "noul", "instructions": "?"}


class _FakeBackend:
    capabilities = Capabilities()

    def __init__(
        self,
        decisions: dict[str, NoulResult],
        *,
        usage: dict | None = None,
        name: str = "fake",
    ):
        self.decisions = decisions
        self.usage = usage or {"trained": False}
        self.name = name

    def decide(self, _state, _questions, **_kwargs):
        decisions = {
            name: self.decisions[name] for name in _questions if name in self.decisions
        }
        return BackendResult(decisions=decisions, usage=dict(self.usage))

    def decide_many(self, states, questions, **_kwargs):
        return [self.decide(state, questions) for state in states]


def _cascade(primary_usage: dict | None = None, *, fallback_name: str = "clef-flash"):
    class _Primary(_FakeBackend):
        def __init__(self):
            super().__init__(
                {
                    "a": NoulResult(noul=0.9, confidence=0.95),
                    "b": NoulResult(noul=0.1, confidence=0.1),
                }
            )

    class _Fallback(_FakeBackend):
        def __init__(self):
            super().__init__(
                {
                    "a": NoulResult(noul=0.9, confidence=0.95),
                    "b": NoulResult(noul=0.9, confidence=0.95),
                },
                usage=primary_usage,
                name=fallback_name,
            )

    return CascadeBackend(_Primary(), _Fallback(), threshold=0.6)


def _post(monkeypatch, backend, questions: dict[str, dict], policy: dict | None = None):
    monkeypatch.setattr(server_main, "backend", backend)
    payload: dict = {"state": "x", "questions": questions}
    if policy is not None:
        payload["policy"] = policy
    return client.post("/decisions", json=payload)


def test_price_table_parses_models_object_and_default():
    table = PriceTable.from_value(
        {
            "models": {"a": 0.1, "b": {"per_call_usd": 0.2}},
            "default_per_call_usd": 0.3,
        }
    )
    assert table.price("a") == pytest.approx(0.1)
    assert table.price("b") == pytest.approx(0.2)
    assert table.price("missing") == pytest.approx(0.3)
    assert table.as_dict() == {
        "models": {"a": 0.1, "b": 0.2},
        "default_per_call_usd": 0.3,
    }


def test_price_table_accepts_flat_mapping():
    table = PriceTable.from_value({"clef-flash": 0.0002})
    assert table.price("clef-flash") == pytest.approx(0.0002)
    assert table.price("other") is None


def test_price_table_reads_file_and_inline_json(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({"models": {"m": 0.5}}), encoding="utf-8")
    assert PriceTable.from_value(path).price("m") == pytest.approx(0.5)
    assert PriceTable.from_value(path.as_posix()).price("m") == pytest.approx(0.5)
    assert PriceTable.from_value('{"m": 0.7}').price("m") == pytest.approx(0.7)


def test_load_price_table_disables_empty_value():
    assert load_price_table(None) is None
    assert load_price_table("   ") is None
    assert load_price_table({"m": 0.1}).price("m") == pytest.approx(0.1)


def test_empty_inline_json_is_rejected():
    with pytest.raises(ValueError):
        PriceTable.from_value("   ")


@pytest.mark.parametrize(
    "value",
    [
        {"models": {"m": -0.1}},
        {"models": {"m": float("nan")}},
        {"models": {"m": True}},
        {"models": {"m": "0.1"}},
        {"models": {"m": {}}},
        {"models": {"": 0.1}},
        {"models": []},
        {"models": {}},
        {"models": {"m": 0.1}, "default_per_call_usd": -1.0},
        {"models": {"m": 0.1}, "extra": 1},
        {"m": 0.1, "models": {"n": 0.2}},
        {"models": {"m": {"price": 0.1}}},
    ],
)
def test_price_table_rejects_invalid_values(value):
    with pytest.raises((TypeError, ValueError)):
        PriceTable.from_value(value)


def test_price_table_rejects_non_object_json():
    with pytest.raises((TypeError, ValueError)):
        PriceTable.from_value("[0.1]")
    with pytest.raises(ValueError):
        PriceTable.from_value("not json and not a file")


def test_local_route_has_zero_cost_usd(monkeypatch):
    monkeypatch.setattr(server_main, "price_table", PriceTable.from_value({"m": 0.5}))
    usage = _post(monkeypatch, _FakeBackend({"q": NoulResult(noul=0.9, confidence=0.9)}), {"q": Q}).json()["usage"]
    assert usage["route"] == "local"
    assert usage["cost_usd"] == 0.0


def test_fallback_cost_is_priced_per_call(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.0002}),
    )
    usage = _post(monkeypatch, _cascade(), {"a": Q, "b": Q}).json()["usage"]
    assert usage["route"] == "mixed"
    assert usage["cost_usd"] == pytest.approx(0.0002)
    assert usage["cost_units"] == 0.0


def test_cost_usd_is_absent_without_price_table(monkeypatch):
    monkeypatch.setattr(server_main, "price_table", None)
    usage = _post(monkeypatch, _cascade(), {"b": Q}).json()["usage"]
    assert usage["route"] == "fallback"
    assert "cost_usd" not in usage


def test_cost_usd_is_absent_for_unpriced_model(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"another-model": 0.5}),
    )
    usage = _post(monkeypatch, _cascade(), {"b": Q}).json()["usage"]
    assert "cost_usd" not in usage


def test_priced_benefit_counts_cost_units_by_calls(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.0002}),
    )
    backend = _cascade()
    backend.price_per_call_usd = 0.0002  # type: ignore[attr-defined]
    usage = _post(monkeypatch, backend, {"a": Q, "b": Q}).json()["usage"]
    assert usage["route"] == "mixed"
    assert usage["cost_usd"] == pytest.approx(0.0002)
    assert usage["cost_units"] == pytest.approx(0.0002)


def test_batch_cost_sums_external_calls(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.0002}),
    )
    monkeypatch.setattr(server_main, "backend", _cascade())
    response = client.post(
        "/decisions/batch",
        json={"states": ["x", "y"], "questions": {"b": Q}},
    )
    assert response.status_code == 200
    usage = response.json()["usage"]
    assert usage["route"] == "fallback"
    assert usage["cost_usd"] == pytest.approx(0.0004)


def _http_backend(model: str = "clef-flash") -> HttpSystemOneBackend:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answers": {
                    "q": {
                        "type": "noul",
                        "probability": 0.7,
                        "confidence": 0.7,
                    }
                },
                "usage": {"trained": False},
            },
        )

    return HttpSystemOneBackend(
        "http://remote",
        model=model,
        transport=httpx.MockTransport(handler),
    )


def test_http_backend_cost_is_per_call(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.01}),
    )
    backend = _http_backend()
    try:
        usage = _post(monkeypatch, backend, {"q": Q}).json()["usage"]
    finally:
        backend.close()
    assert usage["route"] == "fallback"
    assert usage["cost_usd"] == pytest.approx(0.01)


def test_http_batch_cost_sums_calls(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.01}),
    )
    backend = _http_backend()
    monkeypatch.setattr(server_main, "backend", backend)
    try:
        response = client.post(
            "/decisions/batch",
            json={"states": ["x", "y", "z"], "questions": {"q": Q}},
        )
    finally:
        backend.close()
    assert response.status_code == 200
    assert response.json()["usage"]["cost_usd"] == pytest.approx(0.03)


def test_systemone_usage_has_cost_usd(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.01}),
    )
    backend = _http_backend()
    monkeypatch.setattr(server_main, "backend", backend)
    try:
        response = client.post(
            "/v1/systemone",
            json={"state": "x", "questions": {"q": Q}},
        )
    finally:
        backend.close()
    assert response.status_code == 200
    assert response.json()["usage"]["cost_usd"] == pytest.approx(0.01)


def test_strip_server_usage_handles_missing_usage():
    from api.server.usage import strip_server_usage

    assert strip_server_usage(None) is None


def test_fallback_usage_from_remote_is_sanitized(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.0002}),
    )
    backend = _cascade(
        {
            "trained": False,
            "cost_usd": 99.0,
            "route": "fallback",
            "latency_ms": 5.0,
            "abstained": ["b"],
            "abstentions": {"b": "confidence"},
        }
    )
    usage = _post(monkeypatch, backend, {"b": Q}).json()["usage"]
    assert usage["cost_usd"] == pytest.approx(0.0002)
    assert usage["fallback"] == {"trained": False}


def test_batch_max_cost_usd_uses_aggregate(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.0002}),
    )
    monkeypatch.setattr(server_main, "backend", _cascade())
    response = client.post(
        "/decisions/batch",
        json={
            "states": ["x", "y"],
            "questions": {"b": Q},
            "policy": {"max_cost_usd": 0.0003},
        },
    )
    assert response.status_code == 200
    usage = response.json()["usage"]
    assert usage["cost_usd"] == pytest.approx(0.0004)
    assert usage["abstained"] == ["b"]
    assert usage["abstentions"]["b"] == "cost_budget"


def test_batch_cost_budget_reaches_stats_and_audit(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.0002}),
    )
    monkeypatch.setattr(server_main, "backend", _cascade())
    stats_calls: list[dict] = []
    audit_calls: list[tuple] = []
    monkeypatch.setattr(
        server_main.stats,
        "observe",
        lambda decisions, usage, abstentions: stats_calls.append(dict(abstentions)),
    )
    monkeypatch.setattr(
        server_main,
        "_record_decision",
        lambda *args: audit_calls.append(args),
    )
    response = client.post(
        "/decisions/batch",
        json={
            "states": ["x", "y"],
            "questions": {"b": Q},
            "policy": {"max_cost_usd": 0.0003},
        },
    )
    assert response.status_code == 200
    assert stats_calls and all(call.get("b") == "cost_budget" for call in stats_calls)
    assert audit_calls
    for call in audit_calls:
        usage = call[3]
        assert usage["abstentions"]["b"] == "cost_budget"


def test_max_cost_usd_marks_cost_budget(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.01}),
    )
    response = _post(
        monkeypatch,
        _cascade(),
        {"b": Q},
        policy={"mode": "abstain", "max_cost_usd": 0.005},
    )
    assert response.status_code == 200
    usage = response.json()["usage"]
    assert usage["abstentions"]["b"] == "cost_budget"


def test_max_cost_usd_within_budget_does_not_abstain(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.01}),
    )
    usage = _post(
        monkeypatch,
        _cascade(),
        {"b": Q},
        policy={"mode": "abstain", "max_cost_usd": 1.0},
    ).json()["usage"]
    assert "abstained" not in usage


def test_max_cost_usd_requires_price_table_for_external_model(monkeypatch):
    monkeypatch.setattr(server_main, "price_table", None)
    response = _post(
        monkeypatch,
        _cascade(),
        {"b": Q},
        policy={"max_cost_usd": 1.0},
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "POLICY_UNSUPPORTED"


def test_max_cost_usd_requires_known_model_when_table_is_set(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"another-model": 0.5}),
    )
    response = _post(
        monkeypatch,
        _cascade(),
        {"b": Q},
        policy={"max_cost_usd": 1.0},
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "POLICY_UNSUPPORTED"


def test_max_cost_usd_is_allowed_on_local_path(monkeypatch):
    monkeypatch.setattr(server_main, "price_table", None)
    response = _post(
        monkeypatch,
        _FakeBackend({"q": NoulResult(noul=0.9, confidence=0.9)}),
        {"q": Q},
        policy={"max_cost_usd": 0.0},
    )
    assert response.status_code == 200
    assert response.json()["usage"]["cost_usd"] == 0.0


def test_max_cost_usd_has_server_limit(monkeypatch):
    monkeypatch.setattr(policy_module, "MAX_COST_USD", 0.5)
    response = _post(
        monkeypatch,
        _FakeBackend({"q": NoulResult(noul=0.9, confidence=0.9)}),
        {"q": Q},
        policy={"max_cost_usd": 1.0},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "POLICY_LIMIT_EXCEEDED"


def test_info_exposes_price_table(monkeypatch):
    monkeypatch.setattr(
        server_main,
        "price_table",
        PriceTable.from_value({"clef-flash": 0.01}),
    )
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["pricing"]["models"] == {"clef-flash": 0.01}


def test_create_cascade_backend_uses_price_as_escalation_cost(monkeypatch):
    from api.server.main import create_cascade_backend
    from api.server.service import DecisionService

    monkeypatch.setenv("DECISION_CASCADE_FALLBACK_URL", "http://fallback")
    monkeypatch.setenv("DECISION_CASCADE_POLICY", "benefit")
    monkeypatch.setenv("DECISION_CASCADE_REMOTE_ACCURACY", "0.86")
    monkeypatch.delenv("DECISION_CASCADE_ESCALATION_COST", raising=False)

    backend = create_cascade_backend(
        DecisionService(seed=0), price_table=PriceTable.from_value({"remote": 0.002})
    )
    assert backend.escalation_cost == pytest.approx(0.002)
    assert backend.price_per_call_usd == pytest.approx(0.002)


def test_explicit_escalation_cost_wins_over_price_table(monkeypatch):
    from api.server.main import create_cascade_backend
    from api.server.service import DecisionService

    monkeypatch.setenv("DECISION_CASCADE_FALLBACK_URL", "http://fallback")
    monkeypatch.setenv("DECISION_CASCADE_POLICY", "benefit")
    monkeypatch.setenv("DECISION_CASCADE_REMOTE_ACCURACY", "0.86")
    monkeypatch.setenv("DECISION_CASCADE_ESCALATION_COST", "0.1")

    backend = create_cascade_backend(
        DecisionService(seed=0), price_table=PriceTable.from_value({"remote": 0.002})
    )
    assert backend.escalation_cost == pytest.approx(0.1)
    assert not hasattr(backend, "price_per_call_usd")


def test_unknown_fallback_model_is_startup_error(monkeypatch):
    from api.server.main import create_cascade_backend
    from api.server.service import DecisionService

    monkeypatch.setenv("DECISION_CASCADE_FALLBACK_URL", "http://fallback")
    monkeypatch.delenv("DECISION_CASCADE_ESCALATION_COST", raising=False)

    with pytest.raises(RuntimeError, match="DECISION_PRICE_TABLE"):
        create_cascade_backend(
            DecisionService(seed=0),
            price_table=PriceTable.from_value({"other": 0.002}),
        )


def test_http_backend_requires_price_for_configured_model(monkeypatch):
    from api.server import main

    monkeypatch.setenv("DECISION_BACKEND", "http")
    monkeypatch.setenv("DECISION_BACKEND_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("DECISION_BACKEND_MODEL", "m")
    with pytest.raises(RuntimeError, match="DECISION_PRICE_TABLE"):
        main.create_backend(price_table=PriceTable.from_value({"other": 0.1}))

    backend = main.create_backend(price_table=PriceTable.from_value({"m": 0.1}))
    backend.close()
