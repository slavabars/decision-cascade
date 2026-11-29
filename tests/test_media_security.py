"""Тесты ограничения доступа к медиафайлам — написаны до реализации (RED)."""
import pytest

from src.encoder.vision import (
    ClipVisionEncoder,
    HashVisionEncoder,
    _read_source,
    _resolve_media_path,
)


def test_read_source_within_root(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    (root / "a.png").write_bytes(b"hello")
    assert _read_source("a.png", media_root=root) == b"hello"


def test_read_source_rejects_escape(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    (tmp_path / "secret.txt").write_bytes(b"secret")
    with pytest.raises(ValueError):
        _read_source("../secret.txt", media_root=root)


def test_read_source_absolute_outside_root_rejected(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_bytes(b"secret")
    with pytest.raises(ValueError):
        _read_source(str(outside), media_root=root)


def test_read_source_bytes_always_allowed(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    assert _read_source(b"raw", media_root=root) == b"raw"


def test_read_source_without_root_does_not_read_filesystem(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"top-secret")
    assert _read_source(str(secret)) == str(secret).encode("utf-8")
    assert b"top-secret" not in _read_source(str(secret))


def test_read_source_rejects_non_regular_file(tmp_path):
    import os

    if not hasattr(os, "mkfifo"):
        pytest.skip("mkfifo is not available")
    root = tmp_path / "media"
    root.mkdir()
    os.mkfifo(root / "pipe")
    with pytest.raises(ValueError, match="regular file"):
        _read_source("pipe", media_root=root)


def test_read_source_rejects_oversized_file(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    (root / "big.bin").write_bytes(b"x" * 11)
    with pytest.raises(ValueError, match="too large"):
        _read_source("big.bin", media_root=root, max_bytes=10)


def test_read_source_decodes_base64_data_uri():
    import base64

    payload = base64.b64encode(b"hello").decode("ascii")
    assert _read_source(f"data:image/png;base64,{payload}") == b"hello"


def test_read_source_rejects_bad_data_uri():
    with pytest.raises(ValueError, match="base64"):
        _read_source("data:image/png,not-base64")


def test_clip_encoder_without_root_rejects_path(tmp_path):
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"x")
    enc = ClipVisionEncoder(dim=8)
    with pytest.raises(ValueError, match="DECISION_MEDIA_ROOT"):
        enc._resolve(str(secret))


def test_clip_checks_pixels_before_load(monkeypatch):
    from PIL import Image

    class _HugeImage:
        size = (100_000, 100_000)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def load(self):
            raise AssertionError("load must not run before the pixel limit")

    monkeypatch.setattr(Image, "open", lambda *_args, **_kwargs: _HugeImage())
    encoder = ClipVisionEncoder(dim=8, max_pixels=100)
    with pytest.raises(ValueError, match="too large"):
        encoder.encode_images([b"not-an-image"])


def test_clip_error_does_not_include_payload(monkeypatch):
    from PIL import Image

    def _raise(*_args, **_kwargs):
        raise OSError("boom")

    monkeypatch.setattr(Image, "open", _raise)
    encoder = ClipVisionEncoder(dim=8)
    payload = b"SECRET-PAYLOAD"
    with pytest.raises(ValueError) as exc:
        encoder.encode_images([payload])
    assert "SECRET-PAYLOAD" not in str(exc.value)


def test_service_wraps_media_errors(tmp_path):
    from api.server.service import DecisionService
    from src.errors import MediaValidationError
    from src.sampler.questions import NoulSpec

    root = tmp_path / "media"
    root.mkdir()
    service = DecisionService(
        seed=0, vision_encoder=HashVisionEncoder(dim=8, media_root=root)
    )
    with pytest.raises(MediaValidationError):
        service.decide("state", {"q": NoulSpec("?")}, images=["../secret.txt"])


def test_hash_vision_encoder_honors_media_root(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    (root / "a.png").write_bytes(b"abc")
    (tmp_path / "secret.txt").write_bytes(b"secret")
    enc = HashVisionEncoder(dim=8, media_root=root)
    enc.encode_images(["a.png"])
    with pytest.raises(ValueError):
        enc.encode_images(["../secret.txt"])


def test_clip_encoder_resolves_within_root(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    (root / "a.png").write_bytes(b"abc")
    enc = ClipVisionEncoder(dim=8, media_root=root)
    assert enc._resolve("a.png") == (root / "a.png").resolve()
    with pytest.raises(ValueError):
        enc._resolve("../secret.txt")


def test_resolve_media_path_returns_resolved(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    target = root / "sub" / "a.png"
    target.parent.mkdir()
    target.write_bytes(b"x")
    assert _resolve_media_path("sub/a.png", root) == target.resolve()


def test_parse_dim_bounds():
    import pytest as _pytest

    from api.server.main import parse_dim

    assert parse_dim("DECISION_FEATURE_DIM", "768", default=768, lo=1, hi=8192) == 768
    assert parse_dim("X", None, default=64, lo=1, hi=8192) == 64
    with _pytest.raises(RuntimeError):
        parse_dim("X", "0", default=64, lo=1, hi=8192)
    with _pytest.raises(RuntimeError):
        parse_dim("X", "100000", default=64, lo=1, hi=8192)
    with _pytest.raises(RuntimeError):
        parse_dim("X", "abc", default=64, lo=1, hi=8192)
