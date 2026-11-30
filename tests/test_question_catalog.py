"""Каталог вопросов: имена, подписи, паки, ECE и гейт без state/путей."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.server.main import _question_catalog, app
from api.server.service import DecisionService
from src.backends.local import LocalHeadsBackend
from training.recipe.pack_init import build_pack


def _pack(tmp_path: Path) -> Path:
    source = tmp_path / "feedback.jsonl"
    rows = []
    for index in range(20):
        positive = index % 2 == 0
        rows.append(
            json.dumps(
                {
                    "state": (
                        f"please refund payment {index}"
                        if positive
                        else f"no refund, keep order {index}"
                    ),
                    "labels": {"refund": 1 if positive else 0},
                }
            )
        )
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")
    out = tmp_path / "packs" / "refund"
    build_pack(
        source,
        out,
        question="refund",
        steps=50,
        min_new_gain=-1.0,
    )
    return out


def _service(pack: Path) -> DecisionService:
    service = DecisionService(dim=64, checkpoint_dir=pack)
    service.warmup()
    return service


def test_catalog_contains_question_without_paths(tmp_path):
    pack = _pack(tmp_path)
    catalog = _service(pack).catalog()
    assert len(catalog) == 1
    item = catalog[0]
    assert item["name"] == "refund"
    assert item["type"] == "noul"
    assert len(item["signature"]) == 16
    assert item["packs"] == ["refund"]
    assert item["examples"] == 20
    assert isinstance(item["ece"], float)
    assert item["gate"] == "ok"
    assert "state" not in json.dumps(item)
    assert str(tmp_path) not in json.dumps(item)


def test_endpoint_returns_catalog(tmp_path, monkeypatch):
    from api.server import main

    pack = _pack(tmp_path)
    service = _service(pack)
    monkeypatch.setattr(main, "backend", LocalHeadsBackend(service))

    with TestClient(app) as client:
        response = client.get("/v1/questions")

    assert response.status_code == 200
    payload = response.json()
    assert payload["questions"][0]["name"] == "refund"
    assert payload["questions"][0]["packs"] == ["refund"]
    body = response.text
    assert str(tmp_path) not in body
    assert "checkpoint_dir" not in body


def test_remote_backend_returns_empty_catalog():
    class _Remote:
        name = "remote"

    assert _question_catalog(_Remote()) == []


def test_catalog_ignores_ad_hoc_questions(tmp_path):
    from src.sampler.questions import NoulSpec

    pack = _pack(tmp_path)
    service = _service(pack)
    before = service.catalog()

    service.decide("invented state", {"invented": NoulSpec(instructions="?")})

    after = service.catalog()
    assert after == before
    assert [item["name"] for item in after] == ["refund"]


def test_catalog_empty_without_packs(tmp_path):
    service = DecisionService(dim=64, checkpoint_dir=tmp_path / "missing")
    service.warmup()
    assert service.catalog() == []


def test_catalog_reports_gate_states(tmp_path):
    pack = _pack(tmp_path)
    metadata_path = pack / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    metadata["gate"] = {"accepted": False}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert _service(pack).catalog()[0]["gate"] == "rejected"

    metadata.pop("gate")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert _service(pack).catalog()[0]["gate"] == "unknown"


def test_flat_checkpoint_uses_signature_as_pack_name(tmp_path):
    pack = _pack(tmp_path)
    signature = json.loads((pack / "metadata.json").read_text())["questions_signature"]
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "metadata.json").write_text(
        (pack / "metadata.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (flat / f"{signature}.pt").write_bytes((pack / f"{signature}.pt").read_bytes())

    catalog = _service(flat).catalog()
    assert catalog[0]["packs"] == [signature]
    assert catalog[0]["examples"] == 20


def test_cascade_primary_catalog(tmp_path):
    pack = _pack(tmp_path)
    service = _service(pack)

    class _Cascade:
        primary = LocalHeadsBackend(service)
        fallback = object()

    catalog = _question_catalog(_Cascade())
    assert [item["name"] for item in catalog] == ["refund"]


def test_catalog_supports_pack_in_subdirectory(tmp_path):
    pack = _pack(tmp_path)
    service = DecisionService(dim=64, checkpoint_dir=pack.parent)
    service.warmup()
    catalog = service.catalog()
    assert [item["name"] for item in catalog] == ["refund"]
    assert catalog[0]["packs"] == ["refund"]


def test_mixed_flat_checkpoint_does_not_borrow_pack_metadata(tmp_path):
    from src.decision_head.heads import DecisionHeads
    from src.sampler.questions import NoulSpec, questions_signature

    pack = _pack(tmp_path)
    specs = {"escalate": NoulSpec(instructions="?")}
    signature = questions_signature(specs)
    DecisionHeads(64, specs, seed=0).save_checkpoint(pack / f"{signature}.pt")

    service = DecisionService(dim=64, checkpoint_dir=pack)
    service.warmup()
    catalog = {item["name"]: item for item in service.catalog()}

    assert catalog["refund"]["packs"] == ["refund"]
    assert catalog["escalate"]["packs"] == [signature]
    assert catalog["escalate"]["examples"] is None
    assert catalog["escalate"]["gate"] == "unknown"
