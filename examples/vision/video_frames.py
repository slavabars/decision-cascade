"""Видео -> решения: ffmpeg декодирует кадры, ``max_frames`` задаёт их число.

Реального клипа в репозитории нет, поэтому пример генерирует короткий ролик
через `ffmpeg` (`testsrc`) и отправляет его как ``videos=[...]``. Без ffmpeg
видео не работает — пример завершается с кодом 2 и подсказкой установки.

Запуск:

    .venv/bin/python examples/vision/video_frames.py
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples._common import build_service, print_decisions, specs_from_api

CLIP_PATH = Path("data/examples/vision/clip.mp4")

QUESTIONS = {
    "тип": {
        "type": "choice",
        "instructions": "Что происходит в видео",
        "options": ["демонстрация", "ошибка", "обучение", "пусто"],
    },
    "критично": {"type": "noul", "instructions": "Видео показывает проблему"},
}

STATE = "Пользователь приложил короткую запись экрана."


def build_clip(clip_path: Path, *, seconds: int = 2) -> Path:
    """Генерирует настоящий клип через ffmpeg; без него — понятная ошибка."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg не найден: видео требует ffmpeg "
            "(apt install ffmpeg / dnf install ffmpeg)"
        )
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={seconds}:size=128x96:rate=5",
            "-pix_fmt",
            "yuv420p",
            str(clip_path),
        ],
        check=True,
    )
    return clip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Video frames decisions")
    parser.add_argument(
        "--dir",
        default=None,
        help="не используется: кадры декодирует ffmpeg (оставлено для совместимости)",
    )
    parser.add_argument("--clip", default=str(CLIP_PATH))
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--weight", type=float, default=0.5)
    args = parser.parse_args()

    try:
        clip = build_clip(Path(args.clip))
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    try:
        service = build_service(vision=True, media_root=clip.resolve().parent)
        decisions = service.decide(
            STATE,
            specs_from_api(QUESTIONS),
            videos=[clip.name],
            media_kwargs={"max_frames": args.frames, "media_weight": args.weight},
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    print(f"Видео: {clip} (max_frames={args.frames})")
    print(f"Модальности сервиса: {sorted(service.modalities)}\n")
    print_decisions(decisions)


if __name__ == "__main__":
    main()
