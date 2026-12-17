"""Змейка: среда, политики, разметка и размер поля без обучения.

Тесты быстрые и детерминированные: ни сети, ни обученного пака они не требуют.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from examples.games.snake import dataset
from examples.games.snake.env import Snake, build_cycle, format_size, parse_size
from examples.games.snake.planner import cheap_move, need_safe, safe_move
from examples.games.snake.state import render, text_state


def _play(game: Snake, policy) -> None:
    while not game.done() and game.steps < 6000:
        game.step(policy(game))


def test_hamiltonian_cycle_covers_grid_and_closes():
    width, height = 8, 6
    cycle = build_cycle(width, height)
    assert len(cycle) == width * height
    assert len(set(cycle)) == width * height
    for a, b in zip(cycle, cycle[1:] + cycle[:1]):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def test_size_validation_and_parse():
    assert parse_size("8") == (8, 8)
    assert parse_size("12x8") == (12, 8)
    assert format_size(12, 8) == "12x8"
    with pytest.raises(ValueError):
        parse_size("7x7")
    with pytest.raises(ValueError):
        Snake(width=8, height=7)


def test_safe_policy_clears_10x10():
    game = Snake(seed=1005)
    _play(game, safe_move)
    assert game.won and not game.dead
    assert game.score == 97
    assert len(game.snake) == 100


def test_safe_policy_clears_other_size():
    game = Snake(width=6, height=6, seed=1005)
    _play(game, safe_move)
    assert game.won and not game.dead
    assert game.score == 6 * 6 - 3


def test_cheap_policy_gets_trapped():
    game = Snake(seed=1005)
    _play(game, cheap_move)
    assert game.dead and not game.won
    assert game.score < 97


def test_need_safe_matches_policy_divergence():
    game = Snake(seed=1005)
    seen = set()
    for _ in range(200):
        if game.done():
            break
        expected = int(cheap_move(game) != safe_move(game))
        assert need_safe(game) == expected
        seen.add(expected)
        game.step(safe_move(game))
    assert seen == {0, 1}


def test_render_and_state_shapes():
    game = Snake(seed=0)
    lines = render(game, color=False).splitlines()
    assert len(lines) == game.height
    assert all(len(line) == game.width * 2 for line in lines)
    state = text_state(game)
    assert "snake w0=" in state and "slack=" in state


def test_dataset_records_board():
    examples = dataset.generate(
        episodes=1,
        width=6,
        height=6,
        max_steps=40,
        stride=5,
        epsilon=0.0,
        progress=False,
    )
    assert examples
    assert all(example["board"] == "6x6" for example in examples)
    assert all(example["labels"]["need_safe"] in (0, 1) for example in examples)


SNAKE_DIR = Path(__file__).resolve().parents[1] / "examples" / "games" / "snake"
FETCH_SCRIPT = SNAKE_DIR / "fetch_heads.sh"
QUICKSTART_SCRIPT = SNAKE_DIR / "quickstart.sh"
SNAKE_RELEASE_URL = (
    "https://github.com/slavabars/decision-cascade/releases/download/snake-v1/"
    "snake-v1-weights.tar.gz"
)
SNAKE_RELEASE_TAG = "https://github.com/slavabars/decision-cascade/releases/tag/snake-v1"


def _run_snake_script(
    script: Path,
    args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
):
    import os
    import subprocess

    env = os.environ.copy()
    env.update(extra_env or {})
    return subprocess.run(
        ["bash", str(script), *(args or [])],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _make_release_archive(tmp_path: Path) -> tuple[Path, str]:
    import hashlib
    import tarfile

    pack = tmp_path / "src" / "snake-v1-weights" / "snake"
    pack.mkdir(parents=True)
    (pack / "metadata.json").write_text('{"dataset_name": "snake"}', encoding="utf-8")
    (pack / "heads.pt").write_bytes(b"heads")
    archive = tmp_path / "snake-v1-weights.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(pack.parents[1], arcname="snake-v1-weights")
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


def _require_curl_tools() -> None:
    import shutil

    for tool in ("bash", "curl", "tar", "sha256sum"):
        if shutil.which(tool) is None:
            pytest.skip(f"skip: {tool} is not installed")


def test_fetch_heads_downloads_and_verifies(tmp_path: Path) -> None:
    _require_curl_tools()
    archive, digest = _make_release_archive(tmp_path)
    pack = tmp_path / "pack"
    result = _run_snake_script(
        FETCH_SCRIPT,
        extra_env={
            "PACK": str(pack),
            "SNAKE_PACK_URL": archive.as_uri(),
            "SNAKE_PACK_SHA256": digest,
        },
    )
    assert result.returncode == 0, result.stderr
    assert "sha256 ок" in result.stdout
    assert (pack / "metadata.json").is_file()
    assert (pack / "heads.pt").read_bytes() == b"heads"


def test_fetch_heads_skips_existing_pack(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "metadata.json").write_text("keep", encoding="utf-8")
    (pack / "heads.pt").write_bytes(b"keep")
    result = _run_snake_script(
        FETCH_SCRIPT,
        extra_env={
            "PACK": str(pack),
            "SNAKE_PACK_URL": "file:///nonexistent/snake.tar.gz",
            "SNAKE_PACK_SHA256": "",
        },
    )
    assert result.returncode == 0, result.stderr
    assert "головы на месте" in result.stdout
    assert (pack / "metadata.json").read_text(encoding="utf-8") == "keep"


def test_fetch_heads_rejects_bad_checksum(tmp_path: Path) -> None:
    _require_curl_tools()
    archive, _digest = _make_release_archive(tmp_path)
    pack = tmp_path / "pack"
    result = _run_snake_script(
        FETCH_SCRIPT,
        extra_env={
            "PACK": str(pack),
            "SNAKE_PACK_URL": archive.as_uri(),
            "SNAKE_PACK_SHA256": "0" * 64,
        },
    )
    assert result.returncode != 0
    assert "контрольная сумма не совпала" in result.stderr
    assert not pack.exists()


def test_quickstart_defaults_and_passthrough(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "metadata.json").write_text("{}", encoding="utf-8")
    (pack / "heads.pt").write_bytes(b"x")
    fake_python = tmp_path / "python"
    fake_python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    fake_python.chmod(0o755)

    result = _run_snake_script(
        QUICKSTART_SCRIPT,
        ["--seed", "7"],
        {"PYTHON": str(fake_python), "PACK": str(pack)},
    )
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    assert "--demo" in args
    assert args[args.index("--pack") + 1] == str(pack)
    assert args[args.index("--seed") + 1] == "7"

    result = _run_snake_script(
        QUICKSTART_SCRIPT,
        ["--pack", str(pack), "--milestone", "300"],
        {"PYTHON": str(fake_python), "PACK": str(tmp_path / "missing")},
    )
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    assert "--demo" not in args
    assert args[args.index("--milestone") + 1] == "300"


def test_snake_release_links_are_documented() -> None:
    fetch = FETCH_SCRIPT.read_text(encoding="utf-8")
    assert SNAKE_RELEASE_URL in fetch
    for name in ("README.md", "README.en.md"):
        text = (SNAKE_DIR / name).read_text(encoding="utf-8")
        assert SNAKE_RELEASE_TAG in text, name
        assert SNAKE_RELEASE_URL in text, name
        assert "examples/games/snake/quickstart.sh" in text, name
        assert "examples/games/snake/fetch_heads.sh" in text, name
    quickstart = QUICKSTART_SCRIPT.read_text(encoding="utf-8")
    assert "examples/games/snake/fetch_heads.sh" in quickstart
