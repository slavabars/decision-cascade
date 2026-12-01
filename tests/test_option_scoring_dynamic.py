"""Динамические option-scoring наборы: новый список вариантов без переобучения."""
from __future__ import annotations

import json
from pathlib import Path

from api.server.service import DecisionService, HashStateEncoder
from src.backends.local import LocalHeadsBackend
from src.decision_head.heads import DecisionHeads, build_option_embeddings
from src.sampler.questions import (
    ChoiceSpec,
    ScoreSpec,
    questions_signature,
    spec_to_dict,
    template_signature,
)

DIM = 16


def _save_pack(pack: Path, specs, seed: int = 7) -> None:
    encoder = HashStateEncoder(DIM)
    heads = DecisionHeads(
        DIM,
        specs,
        seed=seed,
        choice_head="option_scoring",
        option_embeddings=build_option_embeddings(specs, encoder.encode),
    )
    heads.save_checkpoint(pack / "heads.pt")
    metadata = {
        "feature_dim": DIM,
        "encoder": "hash",
        "questions_signature": questions_signature(specs),
        "questions": {name: spec_to_dict(spec) for name, spec in specs.items()},
        "metrics": {},
        "gate": {"accepted": True},
    }
    (pack / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )


def _pack(tmp_path: Path) -> Path:
    specs = {
        "route": ChoiceSpec(
            instructions="Куда направить тикет?", options=("billing", "tech")
        )
    }
    _save_pack(tmp_path / "packs" / "dynamic", specs)
    return tmp_path / "packs"


def test_template_signature_ignores_options_but_not_levels():
    first = ChoiceSpec(instructions="route", options=("a", "b"))
    second = ChoiceSpec(instructions="route", options=("x", "y", "z"))
    assert template_signature({"q": first}) == template_signature({"q": second})
    assert questions_signature({"q": first}) != questions_signature({"q": second})

    low = ScoreSpec(instructions="urgency", levels=("low", "high"))
    high = ScoreSpec(instructions="urgency", levels=("low", "mid", "high"))
    # ScoreHead — Linear(dim, len(levels)): уровни должны оставаться в шаблоне.
    assert template_signature({"q": low}) != template_signature({"q": high})


def test_new_options_reuse_trained_option_scoring_pack(tmp_path):
    service = DecisionService(
        dim=DIM,
        checkpoint_dir=_pack(tmp_path),
        choice_head="option_scoring",
        untrained_policy="allow",
    )
    new_spec = ChoiceSpec(
        instructions="Куда направить тикет?",
        options=("sales", "support", "billing"),
    )

    result = service.decide("клиент не может войти", {"route": new_spec})["route"]

    assert result.choice in new_spec.options
    assert set(result.probabilities) == set(new_spec.options)
    assert abs(sum(result.probabilities.values()) - 1.0) < 1e-6
    assert service.is_trained({"route": new_spec}) is True


def test_option_scoring_route_in_usage(tmp_path):
    service = DecisionService(
        dim=DIM,
        checkpoint_dir=_pack(tmp_path),
        choice_head="option_scoring",
        untrained_policy="allow",
    )
    spec = ChoiceSpec(
        instructions="Куда направить тикет?",
        options=("sales", "support", "billing"),
    )

    result = LocalHeadsBackend(service).decide("ticket", {"route": spec})

    assert result.usage["route"] == "option_scoring"
    assert result.usage["trained"] is True


def test_score_level_change_does_not_crash(tmp_path):
    scores = {
        "urgency": ScoreSpec(instructions="Насколько срочно?", levels=("low", "high"))
    }
    heads = DecisionHeads(
        DIM, scores, seed=3, choice_head="option_scoring", option_embeddings={}
    )
    pack = tmp_path / "packs" / "scores"
    heads.save_checkpoint(pack / "heads.pt")
    (pack / "metadata.json").write_text(
        json.dumps(
            {
                "feature_dim": DIM,
                "encoder": "hash",
                "questions_signature": questions_signature(scores),
                "questions": {name: spec_to_dict(spec) for name, spec in scores.items()},
                "metrics": {},
                "gate": {"accepted": True},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    service = DecisionService(
        dim=DIM,
        checkpoint_dir=tmp_path / "packs",
        choice_head="option_scoring",
        untrained_policy="allow",
    )
    spec = ScoreSpec(
        instructions="Насколько срочно?", levels=("low", "mid", "high")
    )

    result = service.decide("тикет", {"urgency": spec})["urgency"]

    assert result.legend == ("low", "mid", "high")
    assert service.is_trained({"urgency": spec}) is False


def test_batch_usage_route_is_option_scoring(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from api.server import main as server_main

    service = DecisionService(
        dim=DIM,
        checkpoint_dir=_pack(tmp_path),
        choice_head="option_scoring",
        untrained_policy="allow",
    )
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))
    spec = ChoiceSpec(
        instructions="Куда направить тикет?",
        options=("sales", "support", "billing"),
    )

    with TestClient(server_main.app) as client:
        response = client.post(
            "/decisions/batch",
            json={
                "states": ["ticket"],
                "questions": {
                    "route": {
                        "type": "choice",
                        "instructions": spec.instructions,
                        "options": list(spec.options),
                    }
                },
            },
        )

    assert response.status_code == 200
    assert response.json()["trained"] is True
    assert response.json()["usage"]["route"] == "option_scoring"


def test_truncated_metadata_does_not_crash(tmp_path):
    packs = _pack(tmp_path)
    metadata_path = packs / "dynamic" / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["questions"] = {
        "route": {"type": "choice", "instructions": "Куда направить тикет?"}
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )
    service = DecisionService(
        dim=DIM,
        checkpoint_dir=packs,
        choice_head="option_scoring",
        untrained_policy="allow",
    )
    spec = ChoiceSpec(
        instructions="Куда направить тикет?", options=("sales", "support")
    )

    result = service.decide("ticket", {"route": spec})["route"]

    assert result.choice in spec.options
    assert service.is_trained({"route": spec}) is False


def test_exact_signature_wins_over_template(tmp_path):
    instructions = "Куда направить тикет?"
    exact = {
        "route": ChoiceSpec(
            instructions=instructions, options=("c", "d", "e")
        )
    }
    dynamic = {
        "route": ChoiceSpec(instructions=instructions, options=("a", "b"))
    }
    _save_pack(tmp_path / "packs" / "a_dynamic", dynamic, seed=11)
    _save_pack(tmp_path / "packs" / "z_exact", exact, seed=7)
    service = DecisionService(
        dim=DIM,
        checkpoint_dir=tmp_path / "packs",
        choice_head="option_scoring",
        untrained_policy="allow",
    )

    chosen = service._find_checkpoint({"route": exact["route"]}, DIM)

    assert chosen is not None
    assert chosen.parent.name == "z_exact"


def test_incompatible_state_dict_falls_back_to_untrained(tmp_path):
    request = {
        "route": ChoiceSpec(instructions="Куда?", options=("sales", "support"))
    }
    trained = {
        "route": ChoiceSpec(instructions="Куда?", options=("sales", "support")),
        "other": ChoiceSpec(instructions="Другой?", options=("x", "y")),
    }
    pack = tmp_path / "packs" / "broken"
    _save_pack(pack, trained, seed=5)
    # metadata обещает ровно запрошенный набор, но веса обучены на двух головах.
    metadata = json.loads((pack / "metadata.json").read_text(encoding="utf-8"))
    metadata["questions_signature"] = questions_signature(request)
    metadata["questions"] = {
        name: spec_to_dict(spec) for name, spec in request.items()
    }
    (pack / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )
    service = DecisionService(
        dim=DIM,
        checkpoint_dir=tmp_path / "packs",
        choice_head="option_scoring",
        untrained_policy="allow",
    )

    result = service.decide("ticket", request)["route"]

    assert result.choice in request["route"].options
    assert service.is_trained(request) is False
