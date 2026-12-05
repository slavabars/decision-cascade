"""Видео: декодирование через ffmpeg, сервис, API и SDK."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.encoder.vision import HashVisionEncoder
from src.media.video import (
    FfmpegFrameDecoder,
    FfmpegUnavailableError,
    ffmpeg_status,
    require_ffmpeg,
)


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    """Настоящий клип 1 с, 5 fps; без ffmpeg тесты видео не имеют смысла."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe are required for video tests")
    directory = tmp_path_factory.mktemp("video")
    path = directory / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=64x64:rate=5",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def test_ffmpeg_is_available():
    status = ffmpeg_status()
    assert status is None or status.startswith("ffmpeg version")
    if status is None:
        with pytest.raises(FfmpegUnavailableError):
            require_ffmpeg()


def test_decoder_probes_real_clip(clip: Path):
    info = FfmpegFrameDecoder().probe(clip.read_bytes())
    assert info.width == 64 and info.height == 64
    assert 0.5 <= info.duration <= 2.0
    assert info.codec


def test_decoder_returns_requested_frames(clip: Path):
    frames = FfmpegFrameDecoder().frames(clip.read_bytes(), max_frames=2)
    assert len(frames) == 2
    assert all(frame.startswith(b"\x89PNG") for frame in frames)


def test_decoder_rejects_corrupt_data():
    with pytest.raises(ValueError):
        FfmpegFrameDecoder().frames(b"definitely not a video", max_frames=2)


def test_decoder_rejects_too_long_clip(clip: Path):
    with pytest.raises(ValueError, match="too long"):
        FfmpegFrameDecoder(max_seconds=0.1).probe(clip.read_bytes())


def test_decoder_rejects_too_large_resolution(clip: Path):
    with pytest.raises(ValueError, match="resolution"):
        FfmpegFrameDecoder(max_pixels=100).probe(clip.read_bytes())


def test_decoder_validates_max_frames(clip: Path):
    decoder = FfmpegFrameDecoder()
    with pytest.raises(TypeError):
        decoder.frames(clip.read_bytes(), max_frames=True)
    with pytest.raises(ValueError):
        decoder.frames(clip.read_bytes(), max_frames=0)
    with pytest.raises(ValueError):
        decoder.frames(clip.read_bytes(), max_frames=65)


def test_service_decides_with_real_video(clip: Path):
    from api.server.service import DecisionService
    from src.sampler.questions import NoulSpec

    service = DecisionService(
        seed=0,
        vision_encoder=HashVisionEncoder(dim=32, media_root=clip.parent),
    )
    questions = {"u": NoulSpec("urgent?")}
    text_only = service.decide("state", questions)["u"].noul
    with_video = service.decide(
        "state", questions, videos=[clip.name], media_kwargs={"max_frames": 2}
    )["u"].noul
    assert with_video != pytest.approx(text_only)


def test_decisions_endpoint_rejects_video_without_vision():
    from api.server.main import app

    with TestClient(app) as client:
        resp = client.post(
            "/decisions",
            json={
                "state": "s",
                "questions": {"u": {"type": "noul", "instructions": "?"}},
                "videos": ["clip.mp4"],
            },
        )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "MODALITY_NOT_SUPPORTED"


def test_sdk_payload_includes_media():
    from api.sdk.client import decisions_payload

    payload = decisions_payload(
        "s",
        {"u": {"type": "noul", "instructions": "?"}},
        videos=["clip.mp4"],
        images=["shot.png"],
        media_kwargs={"max_frames": 3, "media_weight": 0.4},
    )
    assert payload["videos"] == ["clip.mp4"]
    assert payload["images"] == ["shot.png"]
    assert payload["media_kwargs"] == {"max_frames": 3, "media_weight": 0.4}


def test_mcp_decide_schema_accepts_video():
    from api.mcp_server import TOOL_SCHEMAS

    schema = next(item for item in TOOL_SCHEMAS if item["name"] == "decide")
    properties = schema["inputSchema"]["properties"]
    assert "videos" in properties and "images" in properties
    assert properties["media_kwargs"]["properties"]["max_frames"]["maximum"] == 64
