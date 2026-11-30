"""Роутер вопросов: exact/embedding, порог и usage.route=transferred."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.server import main as server_main
from api.server.service import DecisionService
from src.backends.local import LocalHeadsBackend
from src.question_router import route_questions
from src.sampler.questions import NoulSpec
from training.recipe.pack_init import build_pack


def _catalog() -> dict:
    return {
        "refund": NoulSpec(instructions="Refund request"),
        "urgent": NoulSpec(instructions="Is it urgent?"),
    }


def test_exact_router_matches_normalized_instruction():
    incoming = {"refund_request": NoulSpec(instructions="refund   REQUEST!")}
    routed, transfers = route_questions(incoming, _catalog(), mode="exact")
    assert transfers == {"refund_request": "refund"}
    assert list(routed) == ["refund"]


def test_exact_router_does_not_guess_other_text():
    incoming = {"money_back": NoulSpec(instructions="I want my money back")}
    routed, transfers = route_questions(incoming, _catalog(), mode="exact")
    assert transfers == {}
    assert list(routed) == ["money_back"]


def test_off_router_keeps_questions():
    incoming = {"refund_request": NoulSpec(instructions="Refund request")}
    routed, transfers = route_questions(incoming, _catalog(), mode="off")
    assert routed == incoming
    assert transfers == {}


def test_embedding_router_respects_threshold():
    catalog = {"refund": NoulSpec(instructions="refund")}
    incoming = {"alias": NoulSpec(instructions="money back")}

    def encode(texts):
        return [[1.0, 0.0] if "refund" in text else [0.8, 0.2] for text in texts]

    routed, transfers = route_questions(
        incoming, catalog, mode="embedding", threshold=0.9, encode=encode
    )
    assert transfers == {"alias": "refund"}
    assert list(routed) == ["refund"]

    routed, transfers = route_questions(
        incoming, catalog, mode="embedding", threshold=0.99, encode=encode
    )
    assert transfers == {}
    assert list(routed) == ["alias"]


def test_router_rejects_bad_mode_and_threshold():
    with pytest.raises(ValueError, match="mode"):
        route_questions({}, {}, mode="magic")
    with pytest.raises(ValueError, match="threshold"):
        route_questions({}, {}, mode="exact", threshold=2)


def _pack(tmp_path: Path) -> Path:
    source = tmp_path / "feedback.jsonl"
    rows = [
        json.dumps(
            {
                "state": f"refund payment {index}",
                "labels": {"refund": index % 2 == 0},
            }
        )
        for index in range(10)
    ]
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")
    out = tmp_path / "refund"
    build_pack(source, out, question="refund", steps=20, min_new_gain=-1.0)
    return out


def _service(tmp_path: Path, monkeypatch, mode: str) -> DecisionService:
    pack = _pack(tmp_path)
    service = DecisionService(
        dim=64,
        checkpoint_dir=pack,
        question_router=mode,
    )
    service.warmup()
    return service


def _instructions(service: DecisionService) -> str:
    return next(iter(service.known_specs().values())).instructions


def test_service_routes_alias_and_marks_usage(tmp_path, monkeypatch):
    service = _service(tmp_path, monkeypatch, "exact")
    backend = LocalHeadsBackend(service)
    alias = NoulSpec(instructions=_instructions(service))

    result = backend.decide("refund please", {"refund_alias": alias})

    assert list(result.decisions) == ["refund_alias"]
    assert result.usage["transferred"] == 1
    assert result.usage["questions"] == 1


def test_api_usage_route_is_transferred(tmp_path, monkeypatch):
    service = _service(tmp_path, monkeypatch, "exact")
    backend = LocalHeadsBackend(service)
    monkeypatch.setattr(server_main, "backend", backend)
    instructions = _instructions(service)

    with TestClient(server_main.app) as client:
        response = client.post(
            "/decisions",
            json={
                "state": "refund please",
                "questions": {
                    "refund_alias": {
                        "type": "noul",
                        "instructions": instructions,
                    }
                },
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert list(payload["decisions"]) == ["refund_alias"]
    assert payload["usage"]["route"] == "transferred"
    assert payload["usage"]["transferred"] == 1


def test_service_does_not_transfer_below_threshold(tmp_path, monkeypatch):
    service = _service(tmp_path, monkeypatch, "embedding")
    backend = LocalHeadsBackend(service)
    alias = NoulSpec(instructions="absolutely unrelated question")

    result = backend.decide("state", {"other": alias})

    assert list(result.decisions) == ["other"]
    assert "transferred" not in result.usage


def test_explicit_catalog_name_is_not_stolen_by_alias():
    catalog = {"refund": NoulSpec(instructions="Refund request")}
    incoming = {
        "refund": NoulSpec(instructions="Return my money"),
        "refund_alias": NoulSpec(instructions="refund request!"),
    }
    routed, transfers = route_questions(incoming, catalog, mode="exact")
    assert transfers == {}
    assert set(routed) == {"refund", "refund_alias"}


def test_two_aliases_share_one_target_without_losing_answers(tmp_path, monkeypatch):
    service = _service(tmp_path, monkeypatch, "exact")
    backend = LocalHeadsBackend(service)
    instructions = _instructions(service)
    result = backend.decide(
        "refund please",
        {
            "alias_a": NoulSpec(instructions=instructions),
            "alias_b": NoulSpec(instructions=instructions),
        },
    )
    assert set(result.decisions) == {"alias_a", "alias_b"}
    assert result.usage["transferred"] == 2


def test_batch_usage_keeps_transferred(tmp_path, monkeypatch):
    service = _service(tmp_path, monkeypatch, "exact")
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))
    instructions = _instructions(service)

    with TestClient(server_main.app) as client:
        response = client.post(
            "/decisions/batch",
            json={
                "states": ["refund please"],
                "questions": {
                    "refund_alias": {
                        "type": "noul",
                        "instructions": instructions,
                    }
                },
            },
        )

    assert response.status_code == 200
    usage = response.json()["usage"]
    assert usage["route"] == "transferred"
    assert usage["transferred"] == 1


def test_empty_normalization_does_not_match():
    catalog = {"refund": NoulSpec(instructions="退款申请")}
    incoming = {"other": NoulSpec(instructions="完全に別の質問")}
    routed, transfers = route_questions(incoming, catalog, mode="exact")
    assert transfers == {}
    assert list(routed) == ["other"]


def test_router_options_env(monkeypatch):
    from api.server.main import _question_router_options

    monkeypatch.setenv("DECISION_QUESTION_ROUTER", "embedding")
    monkeypatch.setenv("DECISION_QUESTION_ROUTER_THRESHOLD", "")
    assert _question_router_options() == ("embedding", 0.9)

    monkeypatch.setenv("DECISION_QUESTION_ROUTER_THRESHOLD", "0.8")
    assert _question_router_options() == ("embedding", 0.8)

    monkeypatch.setenv("DECISION_QUESTION_ROUTER_THRESHOLD", "2")
    with pytest.raises(RuntimeError, match="in \\[0, 1\\]"):
        _question_router_options()

    monkeypatch.setenv("DECISION_QUESTION_ROUTER", "magic")
    with pytest.raises(RuntimeError, match="DECISION_QUESTION_ROUTER"):
        _question_router_options()


def test_service_validates_router_params():
    with pytest.raises(ValueError, match="question_router"):
        DecisionService(question_router="magic")
    with pytest.raises(ValueError, match="threshold"):
        DecisionService(question_router_threshold=1.5)


def test_known_specs_drops_conflicting_name(tmp_path):
    from api.server.service import HashStateEncoder
    from src.decision_head.heads import DecisionHeads

    service = DecisionService(dim=64, encoder=HashStateEncoder(64))
    good = NoulSpec(instructions="same")
    bad = NoulSpec(instructions="different")
    one = DecisionHeads(64, {"q": good, "keep": good}, seed=0)
    two = DecisionHeads(64, {"q": bad}, seed=0)
    service._heads_cache["64:a"] = one
    service._heads_cache["64:b"] = two
    service._sources["64:a"] = "a"
    service._sources["64:b"] = "b"

    specs = service.known_specs()
    assert "q" not in specs
    assert "keep" in specs


def test_choice_criteria_order_does_not_block_transfer():
    from src.sampler.questions import ChoiceSpec

    catalog = {
        "route": ChoiceSpec(
            instructions="Route ticket",
            options=("billing", "tech"),
            criteria={"billing": "money", "tech": "bug"},
        )
    }
    incoming = {
        "route_alias": ChoiceSpec(
            instructions="route ticket",
            options=("billing", "tech"),
            criteria={"tech": "bug", "billing": "money"},
        )
    }
    _, transfers = route_questions(incoming, catalog, mode="exact")
    assert transfers == {"route_alias": "route"}


def test_batch_without_router_has_no_transferred_field(tmp_path, monkeypatch):
    service = _service(tmp_path, monkeypatch, "off")
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))
    instructions = _instructions(service)

    with TestClient(server_main.app) as client:
        response = client.post(
            "/decisions/batch",
            json={
                "states": ["refund please"],
                "questions": {
                    "refund": {
                        "type": "noul",
                        "instructions": instructions,
                    }
                },
            },
        )

    assert response.status_code == 200
    usage = response.json()["usage"]
    assert usage["route"] == "local"
    assert "transferred" not in usage
