"""Верхние границы запроса: поля, число вопросов/медиа и тело."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.server import main as server_main
from api.server.limits import (
    MAX_BODY_BYTES,
    MAX_INSTRUCTIONS_CHARS,
    MAX_MEDIA_ITEMS,
    MAX_OPTION_CHARS,
    MAX_OPTIONS,
    MAX_QUESTIONS,
    MAX_STATE_CHARS,
)
from api.server.main import app
from api.server.systemone import MediaKwargs
from src.backends.base import Capabilities
from src.errors import MediaValidationError

client = TestClient(app)


def _noul(instructions: str = "?") -> dict[str, object]:
    return {"type": "noul", "instructions": instructions}


def test_state_over_limit_is_rejected():
    response = client.post(
        "/decisions",
        json={"state": "x" * (MAX_STATE_CHARS + 1), "questions": {"q": _noul()}},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "REQUEST_INVALID"
    assert isinstance(response.json()["detail"], list)


def test_instructions_over_limit_is_rejected():
    response = client.post(
        "/decisions",
        json={
            "state": "x",
            "questions": {"q": _noul("x" * (MAX_INSTRUCTIONS_CHARS + 1))},
        },
    )
    assert response.status_code == 422


def test_too_many_questions_is_rejected():
    questions = {f"q{index}": _noul() for index in range(MAX_QUESTIONS + 1)}
    response = client.post("/decisions", json={"state": "x", "questions": questions})
    assert response.status_code == 422


def test_too_many_options_is_rejected():
    response = client.post(
        "/decisions",
        json={
            "state": "x",
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "?",
                    "options": [f"o{index}" for index in range(MAX_OPTIONS + 1)],
                }
            },
        },
    )
    assert response.status_code == 422


def test_option_over_limit_is_rejected():
    response = client.post(
        "/decisions",
        json={
            "state": "x",
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "?",
                    "options": ["a" * (MAX_OPTION_CHARS + 1), "b"],
                }
            },
        },
    )
    assert response.status_code == 422


def test_too_many_media_items_is_rejected():
    response = client.post(
        "/v1/systemone",
        json={
            "state": "x",
            "questions": {"q": _noul()},
            "images": ["x"] * (MAX_MEDIA_ITEMS + 1),
        },
    )
    assert response.status_code == 422


def test_body_over_limit_is_rejected():
    response = client.post(
        "/decisions",
        json={
            "state": "x" * (MAX_BODY_BYTES + 1),
            "questions": {"q": _noul()},
        },
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "REQUEST_TOO_LARGE"


def test_media_kwargs_bounds():
    assert MediaKwargs().model_dump() == {"max_frames": 8, "media_weight": 0.5}
    for bad in (
        {"max_frames": 0},
        {"max_frames": 65},
        {"max_frames": "x"},
        {"max_frames": 8.0},
        {"media_weight": float("nan")},
        {"media_weight": 1.1},
        {"unknown": 1},
    ):
        with pytest.raises(ValidationError):
            MediaKwargs(**bad)


def test_media_kwargs_api_validation():
    response = client.post(
        "/v1/systemone",
        json={
            "state": "x",
            "questions": {"q": _noul()},
            "media_kwargs": {"max_frames": 0},
        },
    )
    assert response.status_code == 422


def test_media_validation_http_with_real_encoder(monkeypatch, tmp_path):
    from api.server.service import DecisionService
    from src.backends.local import LocalHeadsBackend
    from src.encoder.vision import HashVisionEncoder

    root = tmp_path / "media"
    root.mkdir()
    service = DecisionService(
        seed=0, vision_encoder=HashVisionEncoder(dim=8, media_root=root)
    )
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))
    response = client.post(
        "/v1/systemone",
        json={
            "state": "x",
            "questions": {"q": _noul()},
            "images": ["../secret.txt"],
        },
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "MEDIA_INVALID"


def test_media_validation_http_rejects_all_bad_refs(monkeypatch, tmp_path):
    from api.server.service import DecisionService
    from src.backends.local import LocalHeadsBackend
    from src.encoder.vision import HashVisionEncoder

    root = tmp_path / "media"
    root.mkdir()
    (root / "big.bin").write_bytes(b"x" * 1_000_001)
    (tmp_path / "secret.txt").write_bytes(b"secret")
    (root / "link.bin").symlink_to(tmp_path / "secret.txt")
    service = DecisionService(
        seed=0, vision_encoder=HashVisionEncoder(dim=8, media_root=root)
    )
    monkeypatch.setattr(server_main, "backend", LocalHeadsBackend(service))

    for ref in ("../secret.txt", "missing.bin", "link.bin", "big.bin", "data:image/png,xx"):
        response = client.post(
            "/v1/systemone",
            json={"state": "x", "questions": {"q": _noul()}, "images": [ref]},
        )
        assert response.status_code == 422, ref
        assert response.json()["error"]["code"] == "MEDIA_INVALID", ref


def test_media_validation_maps_to_422(monkeypatch):
    class _BadMediaBackend:
        name = "test"
        capabilities = Capabilities(modalities=frozenset({"text", "image"}))

        def decide(self, *_args, **_kwargs):
            raise MediaValidationError("bad media")

    monkeypatch.setattr(server_main, "backend", _BadMediaBackend())
    response = client.post(
        "/v1/systemone",
        json={
            "state": "x",
            "questions": {"q": _noul()},
            "images": ["x"],
        },
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "MEDIA_INVALID"


def test_normal_request_still_works():
    response = client.post(
        "/decisions",
        json={"state": "x", "questions": {"q": _noul()}},
    )
    assert response.status_code == 200
