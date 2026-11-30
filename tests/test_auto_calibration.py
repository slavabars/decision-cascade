"""Автокалибровка: статус n/ECE/gate/retrained по вопросам в /v1/stats."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.server import main
from api.server.service import DecisionService
from src.backends.local import LocalHeadsBackend
from training.recipe.pack_init import build_pack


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


class _Counters:
    def __init__(self, service, counts, retrained=(), few_shot_n=2):
        self.engine = service
        self.example_counts = counts
        self.few_shot_questions = None if retrained is None else list(retrained)
        self.few_shot_n = few_shot_n


def test_stats_payload_contains_calibration(tmp_path, monkeypatch):
    service = DecisionService(dim=64, checkpoint_dir=_pack(tmp_path))
    service.warmup()
    monkeypatch.setattr(
        main, "backend", _Counters(service, {"refund": 4}, retrained=("refund",))
    )

    payload = main._stats_payload()

    item = payload["calibration"]["questions"]["refund"]
    assert item["examples"] == 4
    assert item["retrained"] is True
    assert isinstance(item["ece"], float)
    assert item["gate"] == "ok"
    assert payload["calibration"]["retraining_threshold"] == 2
    assert payload["calibration"]["unpacked"] == {
        "questions": 0,
        "examples": 0,
        "retrained": 0,
    }


def test_stats_endpoint_exposes_calibration_without_state(tmp_path, monkeypatch):
    service = DecisionService(dim=64, checkpoint_dir=_pack(tmp_path))
    service.warmup()
    monkeypatch.setattr(main, "backend", _Counters(service, {"refund": 1}))

    with TestClient(main.app) as client:
        response = client.get("/v1/stats")

    assert response.status_code == 200
    body = response.text
    assert "calibration" in body
    assert "refund" in body
    assert "state" not in body
    assert str(tmp_path) not in body


def test_empty_catalog_has_no_calibration(tmp_path, monkeypatch):
    service = DecisionService(dim=64, checkpoint_dir=tmp_path / "missing")
    service.warmup()
    monkeypatch.setattr(main, "backend", LocalHeadsBackend(service))
    assert main._stats_payload()["calibration"] is None


def test_pack_without_feedback_has_zero_examples(tmp_path, monkeypatch):
    service = DecisionService(dim=64, checkpoint_dir=_pack(tmp_path))
    service.warmup()
    monkeypatch.setattr(main, "backend", _Counters(service, {}, retrained=None, few_shot_n=None))

    item = main._stats_payload()["calibration"]["questions"]["refund"]
    assert item["examples"] == 0
    assert item["retrained"] is None
    assert main._stats_payload()["calibration"]["retraining_threshold"] is None


def test_unpacked_feedback_questions_are_counted_without_names(
    tmp_path, monkeypatch
):
    service = DecisionService(dim=64, checkpoint_dir=_pack(tmp_path))
    service.warmup()
    monkeypatch.setattr(
        main, "backend", _Counters(service, {"refund": 1, "secret-question": 2})
    )

    calibration = main._stats_payload()["calibration"]
    assert calibration["unpacked"] == {
        "questions": 1,
        "examples": 2,
        "retrained": 0,
    }
    assert "secret-question" not in json.dumps(calibration)
