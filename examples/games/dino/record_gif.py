"""Запись демо в настоящем браузере: Playwright video -> ffmpeg GIF."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from examples.games.dino.agent import DEFAULT_PACK
from examples.games.dino.play_browser import BrowserRunner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--out", type=Path, default=Path("examples/games/dino/demo.gif"))
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--start-speed", type=float, default=25.0)
    parser.add_argument("--threshold", type=float, default=0.999)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--trim-start", type=float, default=2.0)
    args = parser.parse_args(argv)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("нужен ffmpeg для сборки GIF")
    if not (args.pack / "metadata.json").is_file():
        raise SystemExit(
            f"нет пака {args.pack}: сначала examples/games/dino/train.py"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dino-gif-") as tmp:
        video_dir = Path(tmp)
        with BrowserRunner(
            pack=args.pack,
            threshold=args.threshold,
            video_dir=video_dir,
        ) as runner:
            stats = runner.run(duration=args.duration, start_speed=args.start_speed)
        videos = sorted(video_dir.glob("*.webm"))
        if not videos:
            raise SystemExit("Playwright не записал видео")
        command = [
            ffmpeg,
            "-y",
            "-ss",
            str(max(0.0, args.trim_start)),
            "-i",
            str(videos[0]),
            "-vf",
            (
                f"fps={args.fps},scale={args.width}:-1:flags=lanczos,"
                "split[s0][s1];"
                "[s0]palettegen=max_colors=64:stats_mode=diff[p];"
                "[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
            ),
            "-loop",
            "0",
            str(args.out),
        ]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(
        f"GIF  -> {args.out} ({args.out.stat().st_size / 1024:.0f} KB) · "
        f"счёт {stats['best_score']} · рестартов {stats['restarts']} · "
        f"эскалаций {stats['escalation_share']:.0%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
