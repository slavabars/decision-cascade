"""Vision-энкодеры: изображения/видео -> батч признаков.

По аналогии с текстовым ``HashStateEncoder`` есть детерминированный offline
fallback ``HashVisionEncoder`` (без загрузки моделей) и реальный
``ClipVisionEncoder`` на transformers (загружается отдельно, ``load()``).
Любой объект, реализующий ``VisionEncoder``, можно передать в
``DecisionService(vision_encoder=...)`` — сервис сам объявит модальности.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import stat
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

from src.media.video import FfmpegFrameDecoder

VISION_FEATURE_DIM = 64
_MAX_BYTES = 1_000_000
_MAX_PIXELS = 40_000_000

MediaRef = str | bytes


@runtime_checkable
class VisionEncoder(Protocol):
    dim: int
    modalities: frozenset[str]

    def encode_images(self, images: list[MediaRef]) -> Tensor:
        ...

    def encode_videos(
        self, videos: list[MediaRef], *, max_frames: int = 8
    ) -> Tensor:
        ...


def _decode_data_uri(ref: str) -> bytes | None:
    """Декодирует ``data:...;base64,...``; обычную строку возвращает как ``None``."""
    if not ref.startswith("data:"):
        return None
    header, sep, payload = ref.partition(",")
    if not sep or ";base64" not in header:
        raise ValueError("media data URI must be base64-encoded")
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 media data URI") from exc


def _resolve_media_path(ref: MediaRef, media_root: Path) -> Path:
    """Разрешает путь к медиа внутри allow-listed корня и запрещает выход наружу."""
    if isinstance(ref, bytes):
        raise TypeError("media reference is bytes, not a path")
    root = Path(media_root).resolve()
    raw = Path(ref)
    source = raw if raw.is_absolute() else root / raw
    if source.is_symlink():
        raise ValueError("media path is a symlink")
    try:
        candidate = source.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError("media path cannot be resolved") from exc
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"media path escapes media root {root}")
    return candidate


def _read_source(
    ref: MediaRef,
    media_root: Path | None = None,
    *,
    max_bytes: int = _MAX_BYTES,
) -> bytes:
    """Читает байты медиа, не выходя за allow-listed корень.

    Без ``media_root`` файловая система не трогается: ``bytes`` и ``data:``-URI
    возвращаются как есть, обычная строка трактуется как inline-данные. Это
    сохраняет офлайн-примеры, но исключает чтение произвольных путей.
    """
    if isinstance(ref, bytes):
        if len(ref) > max_bytes:
            raise ValueError(f"media bytes are too large: {len(ref)} > {max_bytes}")
        return ref
    decoded = _decode_data_uri(ref)
    if decoded is not None:
        if len(decoded) > max_bytes:
            raise ValueError(f"media data URI is too large: {len(decoded)} > {max_bytes}")
        return decoded
    if media_root is None:
        encoded = ref.encode("utf-8")
        if len(encoded) > max_bytes:
            raise ValueError(f"inline media is too large: {len(encoded)} > {max_bytes}")
        return encoded
    path = _resolve_media_path(ref, media_root)
    try:
        info = path.stat()
    except OSError as exc:
        raise ValueError("media path cannot be read") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("media path is not a regular file")
    if info.st_size > max_bytes:
        raise ValueError(
            f"media file is too large: {info.st_size} > {max_bytes}"
        )
    try:
        with path.open("rb") as handle:
            data = handle.read(max_bytes + 1)
    except OSError as exc:
        raise ValueError("media path cannot be read") from exc
    if len(data) > max_bytes:
        raise ValueError(f"media file grew beyond {max_bytes} bytes")
    return data


def _extract_image_features(outputs: object) -> Tensor:
    """Достаёт тензор признаков изображения из результата ``get_image_features``.

    В transformers >=5 ``get_image_features`` (CLIP/SigLIP) возвращает
    ``BaseModelOutputWithPooling`` (уже спроецированный вектор лежит в
    ``pooler_output``), в старых версиях — сразу тензор. Поддерживаем оба, плюс
    ``image_embeds`` и усреднение ``last_hidden_state`` как запасной вариант.
    """
    if isinstance(outputs, Tensor):
        return outputs
    for attr in ("pooler_output", "image_embeds"):
        value = getattr(outputs, attr, None)
        if isinstance(value, Tensor):
            return value
    hidden = getattr(outputs, "last_hidden_state", None)
    if isinstance(hidden, Tensor):
        return hidden.mean(dim=1)
    raise RuntimeError(
        f"cannot extract image features from {type(outputs).__name__}"
    )


def _check_pixels(size: tuple[int, int], max_pixels: int) -> None:
    """Защита от decompression bomb: ограничивает число пикселей."""
    width, height = size
    if width * height > max_pixels:
        raise ValueError(
            f"image is too large: {width}x{height} > {max_pixels} pixels"
        )


class HashVisionEncoder(VisionEncoder):
    """Детерминированный fallback: хэш содержимого в вектор признаков.

    Не требует моделей и работает офлайн — годится для тестов и для сервисов,
    где достаточно «поймать» различие входов. Для реального качества
    подключайте ``ClipVisionEncoder``.
    """

    modalities = frozenset({"image", "video"})

    def __init__(
        self,
        dim: int = VISION_FEATURE_DIM,
        max_bytes: int = _MAX_BYTES,
        media_root: Path | None = None,
        video_decoder: FfmpegFrameDecoder | None = None,
    ):
        self.dim = dim
        self.max_bytes = max_bytes
        self.media_root = Path(media_root) if media_root is not None else None
        self.video_decoder = video_decoder or FfmpegFrameDecoder(
            max_bytes=max_bytes
        )

    def _vector(self, data: bytes) -> Tensor:
        vector = torch.zeros(self.dim)
        for start in range(0, len(data), 64):
            chunk = data[start : start + 64]
            digest = hashlib.blake2b(chunk, digest_size=8).digest()
            vector[int.from_bytes(digest, "big") % self.dim] += 1.0
        norm = vector.norm()
        return vector / norm if norm > 0 else vector

    def encode_images(self, images: list[MediaRef]) -> Tensor:
        rows = [
            self._vector(
                _read_source(image, self.media_root, max_bytes=self.max_bytes)[
                    : self.max_bytes
                ]
            )
            for image in images
        ]
        if not rows:
            return torch.zeros(0, self.dim)
        return torch.stack(rows)

    def encode_videos(
        self, videos: list[MediaRef], *, max_frames: int = 8
    ) -> Tensor:
        if max_frames < 1:
            raise ValueError("max_frames must be >= 1")
        rows = []
        for video in videos:
            data = _read_source(video, self.media_root, max_bytes=self.max_bytes)
            frames = self.video_decoder.frames(data, max_frames=max_frames)
            stacked = torch.stack([self._vector(frame) for frame in frames])
            rows.append(stacked.mean(dim=0))
        if not rows:
            return torch.zeros(0, self.dim)
        return torch.stack(rows)


def _load_vision_backbone(model_id: str) -> tuple[object, object]:
    """Загружает vision-бэкбон через ``AutoModel``/``AutoImageProcessor``.

    Для признаков изображений нужен только image-процессор, поэтому токенизатор
    не грузится (и его опциональные зависимости — например, ``sentencepiece``
    у SigLIP — не требуются). Подходят и CLIP (``openai/clip-vit-*``), и SigLIP
    (``google/siglip-*``): у обеих архитектур есть ``get_image_features``.
    Возвращает ``(processor, model)``.
    """
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    return processor, model


class ClipVisionEncoder(VisionEncoder):  # pragma: no cover - требует загрузки модели
    """Реальный vision-энкодер на CLIP/SigLIP (transformers, опционально).

    Загрузка идёт через ``AutoModel``/``AutoImageProcessor``, поэтому подходят и
    CLIP (``openai/clip-vit-*``), и SigLIP (``google/siglip-*``) — у обеих
    архитектур есть ``get_image_features``. Видео декодируется через ffmpeg:
    кадры кодируются тем же бэкбоном, что и изображения (``video=False``
    оставляет только изображения, если ffmpeg не нужен).
    """

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        dim: int = 512,
        device: str | None = None,
        media_root: Path | None = None,
        max_bytes: int = _MAX_BYTES,
        max_pixels: int = _MAX_PIXELS,
        video: bool = True,
        video_decoder: FfmpegFrameDecoder | None = None,
    ):
        self.model_id = model_id
        self.dim = dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.media_root = Path(media_root) if media_root is not None else None
        self.max_bytes = max_bytes
        self.max_pixels = max_pixels
        self.modalities = (
            frozenset({"image", "video"}) if video else frozenset({"image"})
        )
        self.video_decoder = video_decoder or FfmpegFrameDecoder(
            max_bytes=max_bytes,
            max_pixels=max_pixels,
        )
        self._model = None
        self._processor = None

    def _resolve(self, ref: MediaRef) -> MediaRef:
        """Разрешает путь внутри allow-listed корня; без корня — только bytes/data-URI."""
        if isinstance(ref, bytes):
            return ref
        decoded = _decode_data_uri(ref)
        if decoded is not None:
            return decoded
        if self.media_root is None:
            raise ValueError(
                "DECISION_MEDIA_ROOT is required to read images from paths"
            )
        return _resolve_media_path(ref, self.media_root)

    def load(self) -> ClipVisionEncoder:
        # Бэкбон грузится через Auto* (CLIP и SigLIP), затем переносится на
        # устройство и переводится в eval-режим.
        self._processor, self._model = _load_vision_backbone(self.model_id)
        self._model = self._model.to(self.device).eval()
        return self

    def _encode_pil(self, images: list[object]) -> Tensor:
        if self._model is None:
            raise RuntimeError("ClipVisionEncoder.load() must be called before encode")
        inputs = self._processor(images=images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model.get_image_features(**inputs)
        features = _extract_image_features(outputs)
        if features.shape[-1] != self.dim:
            # Устройство/тип берём у самих признаков, чтобы не ловить рассинхрон
            # с self.device (модель может отдать тензоры на другом устройстве).
            projection = torch.eye(
                self.dim, features.shape[-1], device=features.device, dtype=features.dtype
            )
            features = torch.nn.functional.linear(features, projection)
        return features.detach().float().cpu()

    def encode_images(self, images: list[MediaRef]) -> Tensor:
        from io import BytesIO

        from PIL import Image

        pil = []
        for image in images:
            source = self._resolve(image)
            if isinstance(source, bytes):
                if len(source) > self.max_bytes:
                    raise ValueError(
                        f"media image is too large: {len(source)} > {self.max_bytes}"
                    )
                try:
                    with Image.open(BytesIO(source)) as opened:
                        _check_pixels(opened.size, self.max_pixels)
                        opened.load()
                        pil.append(opened.convert("RGB"))
                except (OSError, Image.DecompressionBombError) as exc:
                    raise ValueError(
                        "media item is not a valid image"
                    ) from exc
                continue
            try:
                info = source.stat()
            except OSError as exc:
                raise ValueError("media path cannot be read") from exc
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("media path is not a regular file")
            if info.st_size > self.max_bytes:
                raise ValueError(
                    "media image is too large: "
                    f"{info.st_size} > {self.max_bytes}"
                )
            try:
                with source.open("rb") as handle:
                    data = handle.read(self.max_bytes + 1)
            except OSError as exc:
                raise ValueError("media path cannot be read") from exc
            if len(data) > self.max_bytes:
                raise ValueError("media image grew beyond limit")
            try:
                with Image.open(BytesIO(data)) as opened:
                    _check_pixels(opened.size, self.max_pixels)
                    opened.load()
                    pil.append(opened.convert("RGB"))
            except (OSError, Image.DecompressionBombError) as exc:
                raise ValueError("media item is not a valid image") from exc
        if not pil:
            return torch.zeros(0, self.dim)
        return self._encode_pil(pil)

    def encode_videos(self, videos: list[MediaRef], *, max_frames: int = 8) -> Tensor:
        """Кадры через ffmpeg -> CLIP -> среднее и максимум по кадрам."""
        rows: list[Tensor] = []
        for video in videos:
            data = _read_source(video, self.media_root, max_bytes=self.max_bytes)
            frames = self.video_decoder.frames(data, max_frames=max_frames)
            features = self.encode_images(frames)
            vector = 0.5 * (features.mean(dim=0) + features.max(dim=0).values)
            norm = vector.norm()
            rows.append(vector / norm if norm > 0 else vector)
        if not rows:
            return torch.zeros(0, self.dim)
        return torch.stack(rows)
