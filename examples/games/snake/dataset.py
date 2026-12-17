"""Разметка позиций змейки: расходится ли дешёвый ход с безопасным.

Метка не придумана человеком: в каждой позиции считаются обе политики, и
`need_safe = 1`, если дешёвый жадный срез ведёт не туда, куда безопасный срез по
циклу. Это ровно то событие, ради которого каскад платит за дорогой guard-поиск,
поэтому учить и измерять его можно на одном критерии.

Эпизоды играются безопасной политикой: именно по её траектории пойдёт каскад,
если голова эскалирует на всех опасных шагах. Немного шума добавляет позиции,
которых нет в одной «идеальной» партии.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from examples.games.snake.env import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    Snake,
    default_max_steps,
    format_size,
    size_arg,
)
from examples.games.snake.planner import need_safe, safe_move
from examples.games.snake.state import text_state


def generate(
    *,
    episodes: int = 24,
    max_steps: int | None = None,
    stride: int = 2,
    epsilon: float = 0.05,
    seed: int = 0,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    progress: bool = True,
) -> list[dict[str, Any]]:
    """Партии безопасной политикой (с шумом) -> размеченные позиции."""
    if max_steps is None:
        max_steps = default_max_steps(width, height)
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    board = format_size(width, height)
    for episode in range(episodes):
        game = Snake(width=width, height=height, seed=seed * 1000 + episode)
        step = 0
        while not game.done() and game.steps < max_steps:
            if step % stride == 0:
                examples.append(
                    {
                        "id": f"e{episode:03d}-s{step:04d}",
                        "state": text_state(game),
                        "labels": {"need_safe": need_safe(game)},
                        "score": game.score,
                        "board": board,
                    }
                )
            if rng.random() < epsilon:
                moves = game.legal_moves()
                move = rng.choice(moves) if moves else "R"
            else:
                move = safe_move(game)
            game.step(move)
            step += 1
        if progress:
            positives = sum(ex["labels"]["need_safe"] for ex in examples)
            share = positives / len(examples) if examples else 0.0
            print(
                f"эпизод {episode + 1}/{episodes}: {len(examples)} примеров, "
                f"need_safe={share:.2f}, очки {game.score}",
                flush=True,
            )
    return examples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/snake/snake.jsonl"))
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--size",
        type=size_arg,
        default=(DEFAULT_WIDTH, DEFAULT_HEIGHT),
        metavar="WxH",
        help="размер поля, например 10x10 или 12x8 (высота чётная)",
    )
    args = parser.parse_args(argv)
    width, height = args.size

    examples = generate(
        episodes=args.episodes,
        max_steps=args.max_steps,
        stride=args.stride,
        epsilon=args.epsilon,
        seed=args.seed,
        width=width,
        height=height,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
    positives = sum(ex["labels"]["need_safe"] for ex in examples)
    print(
        f"-> {args.out}: {len(examples)} примеров, need_safe={positives}, "
        f"поле {format_size(width, height)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
