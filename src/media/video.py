"""Декодирование видео через ffmpeg: клип -> кадры PNG.

Видео не декодируется силами Python: `ffprobe` отдаёт длительность и размер
кадра, `ffmpeg` — ровно ``max_frames`` кадров в PNG через ``image2pipe``.
Дальше кадры идут в обычный vision-энкодер, как изображения.

Правило проекта: без `ffmpeg` видео не работает. ``require_ffmpeg()``
используется на старте и в ``decision doctor``; сообщения об ошибках не
содержат путей и stderr ffmpeg, чтобы не утекал `state` или путь к файлу.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image

#: Минимальная версия: нужны `-frames:v`, `image2pipe` и JSON у `ffprobe`.
FFMPEG_MIN_VERSION = (4, 4)
DEFAULT_MAX_FRAMES = 8
MAX_FRAMES = 64
DEFAULT_MAX_SECONDS = 120.0
DEFAULT_TIMEOUT = 10.0
DEFAULT_MAX_PIXELS = 40_000_000
MAX_SAMPLE_FPS = 30.0
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_VERSION_RE = re.compile(r"ffmpeg version (\d+)\.(\d+)")


class FfmpegUnavailableError(RuntimeError):
    """`ffmpeg`/`ffprobe` не найдены или старее ``FFMPEG_MIN_VERSION``."""


@dataclass(frozen=True)
class VideoInfo:
    """Метаданные видеопотока из `ffprobe`."""

    duration: float
    width: int
    height: int
    codec: str


def _version_tuple(value: str) -> tuple[int, ...]:
    match = _VERSION_RE.search(value)
    if not match:
        return ()
    return tuple(int(part) for part in match.groups())


@lru_cache(maxsize=8)
def _ffmpeg_version(ffmpeg: str) -> str:
    try:
        completed = subprocess.run(
            [ffmpeg, "-version"],
            capture_output=True,
            text=True,
            timeout=DEFAULT_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise FfmpegUnavailableError("ffmpeg is not available") from exc
    first = (completed.stdout or "").splitlines()[:1]
    if completed.returncode != 0 or not first:
        raise FfmpegUnavailableError("ffmpeg is not available")
    return first[0].strip()


def ffmpeg_status(ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe") -> str | None:
    """Версия ffmpeg, если оба бинарника есть и версия поддерживается."""
    if shutil.which(ffmpeg) is None or shutil.which(ffprobe) is None:
        return None
    try:
        version = _ffmpeg_version(ffmpeg)
    except FfmpegUnavailableError:
        return None
    parsed = _version_tuple(version)
    if not parsed or parsed < FFMPEG_MIN_VERSION:
        return None
    return version


def require_ffmpeg(ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe") -> str:
    """Версия ffmpeg или ``FfmpegUnavailableError`` с подсказкой установки."""
    if shutil.which(ffmpeg) is None or shutil.which(ffprobe) is None:
        raise FfmpegUnavailableError(
            "ffmpeg is required for video; install it: "
            "apt install ffmpeg / dnf install ffmpeg (RPM Fusion)"
        )
    version = _ffmpeg_version(ffmpeg)
    parsed = _version_tuple(version)
    if not parsed or parsed < FFMPEG_MIN_VERSION:
        raise FfmpegUnavailableError(
            f"ffmpeg {'.'.join(map(str, FFMPEG_MIN_VERSION))}+ is required for video"
        )
    return version


def _split_png(stream: bytes) -> list[bytes]:
    """Режет `image2pipe`-поток на отдельные PNG по сигнатуре."""
    starts = [match.start() for match in re.finditer(re.escape(_PNG_SIGNATURE), stream)]
    frames = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(stream)
        frames.append(stream[start:end])
    return frames


def _check_frame(frame: bytes, max_pixels: int) -> None:
    try:
        with Image.open(BytesIO(frame)) as opened:
            width, height = opened.size
            if width * height > max_pixels:
                raise ValueError("video frame is too large")
            opened.load()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("video frame cannot be decoded") from exc


class FfmpegFrameDecoder:
    """`ffprobe` + `ffmpeg` -> список PNG-кадров; без записи в общий каталог."""

    def __init__(
        self,
        *,
        max_seconds: float = DEFAULT_MAX_SECONDS,
        timeout: float = DEFAULT_TIMEOUT,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        max_bytes: int = 10_000_000,
        ffmpeg: str = "ffmpeg",
        ffprobe: str = "ffprobe",
    ):
        if max_seconds <= 0:
            raise ValueError("max_seconds must be > 0")
        if timeout <= 0:
            raise ValueError("timeout must be > 0")
        if max_pixels <= 0:
            raise ValueError("max_pixels must be > 0")
        self.max_seconds = float(max_seconds)
        self.timeout = float(timeout)
        self.max_pixels = int(max_pixels)
        self.max_bytes = int(max_bytes)
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe

    def probe(self, data: bytes) -> VideoInfo:
        """Длительность и размер кадра; битые данные — ``ValueError``."""
        if not data:
            raise ValueError("video is empty")
        if len(data) > self.max_bytes:
            raise ValueError("video is too large")
        require_ffmpeg(self.ffmpeg, self.ffprobe)
        with tempfile.TemporaryDirectory(prefix="dc-video-") as tmp:
            path = Path(tmp) / "input"
            self._write(path, data)
            return self._probe_path(path)

    def _write(self, path: Path, data: bytes) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        fd = os.open(path, flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
        except OSError as exc:
            raise ValueError("video cannot be stored") from exc

    def _probe_path(self, path: Path) -> VideoInfo:
        command = [
            self.ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name:format=duration",
            "-of",
            "json",
            str(path),
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("video cannot be probed") from exc
        if completed.returncode != 0:
            raise ValueError("video cannot be probed")
        try:
            payload = json.loads(completed.stdout or "{}")
            stream = (payload.get("streams") or [{}])[0]
            duration = float((payload.get("format") or {}).get("duration"))
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            codec = str(stream.get("codec_name") or "")
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError("video metadata is invalid") from exc
        if width <= 0 or height <= 0 or duration <= 0:
            raise ValueError("video has no readable video stream")
        if width * height > self.max_pixels:
            raise ValueError("video resolution is too large")
        if duration > self.max_seconds:
            raise ValueError("video is too long")
        return VideoInfo(duration=duration, width=width, height=height, codec=codec)

    def frames(self, data: bytes, *, max_frames: int = DEFAULT_MAX_FRAMES) -> list[bytes]:
        """Ровно ``max_frames`` (или меньше для очень короткого клипа) PNG-кадров."""
        if isinstance(max_frames, bool) or not isinstance(max_frames, int):
            raise TypeError("max_frames must be an int in [1, 64]")
        if not 1 <= max_frames <= MAX_FRAMES:
            raise ValueError("max_frames must be an int in [1, 64]")
        info = self.probe(data)
        rate = min(max_frames / info.duration, MAX_SAMPLE_FPS)
        with tempfile.TemporaryDirectory(prefix="dc-video-") as tmp:
            path = Path(tmp) / "input"
            self._write(path, data)
            command = [
                self.ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(path),
                "-vf",
                f"fps={rate:.6f}",
                "-frames:v",
                str(max_frames),
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "pipe:1",
            ]
            try:
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    timeout=self.timeout + info.duration,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise ValueError("video cannot be decoded") from exc
        if completed.returncode != 0:
            raise ValueError("video cannot be decoded")
        frames = _split_png(completed.stdout)[:max_frames]
        if not frames:
            raise ValueError("video has no frames")
        for frame in frames:
            if len(frame) > self.max_bytes:
                raise ValueError("video frame is too large")
            _check_frame(frame, self.max_pixels)
        return frames
