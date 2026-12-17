"""Оценка каскада в змейке: очки, смерти и цена на серии эпизодов.

Сравниваются три политики: всегда дешёвая, всегда безопасная и каскад по
обученной голове. Метрики — сколько полей доедено, сколько смертей и какая доля
шагов заплатила за безопасный срез.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from api.server.service import DecisionService, HashStateEncoder
from examples.games.snake.env import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    Snake,
    default_max_steps,
    format_size,
    parse_size,
    size_arg,
)
from examples.games.snake.planner import cheap_move, safe_move
from examples.games.snake.specs import SNAKE_SPECS
from examples.games.snake.state import text_state


def load_service(pack: Path) -> DecisionService:
    metadata = pack / "metadata.json"
    if not metadata.is_file():
        raise SystemExit(
            f"нет пака голов в {pack}: сначала обучите его\n"
            "  python -m examples.games.snake.dataset\n"
            "  python -m examples.games.snake.train --data data/snake/snake.jsonl "
            f"--out {pack}"
        )
    dim = json.loads(metadata.read_text(encoding="utf-8"))["feature_dim"]
    return DecisionService(
        encoder=HashStateEncoder(dim),
        dim=dim,
        checkpoint_dir=pack,
        untrained_policy="refuse",
    )


def pack_board(pack: Path) -> tuple[int, int] | None:
    """Размер поля, на котором обучалась голова (если записан в метаданных)."""
    metadata = pack / "metadata.json"
    if not metadata.is_file():
        return None
    board = json.loads(metadata.read_text(encoding="utf-8")).get("board")
    return parse_size(board) if board else None


def _run(policy, *, seed: int, max_steps: int, width: int, height: int) -> dict:
    game = Snake(width=width, height=height, seed=seed)
    escalations = moves = 0
    while not game.done() and game.steps < max_steps:
        name, escalated = policy(game)
        escalations += int(escalated)
        moves += 1
        game.step(name)
    return {
        "score": game.score,
        "won": game.won,
        "dead": game.dead,
        "steps": game.steps,
        "escalation": escalations / max(1, moves),
    }


def _cascade(service, threshold: float):
    def policy(game: Snake) -> tuple[str, bool]:
        probability = float(service.decide(text_state(game), SNAKE_SPECS)["need_safe"].noul)
        if probability >= threshold:
            return safe_move(game), True
        return cheap_move(game), False

    return policy


def evaluate(
    *,
    pack: Path,
    episodes: int = 30,
    max_steps: int | None = None,
    threshold: float = 0.1,
    size: tuple[int, int] | None = None,
    seed_base: int = 1000,
) -> dict:
    service = load_service(pack)
    trained = pack_board(pack)
    if size is None:
        size = trained or (DEFAULT_WIDTH, DEFAULT_HEIGHT)
    elif trained and size != trained:
        print(
            f"warning: пак обучен на {format_size(*trained)}, "
            f"а запуск на {format_size(*size)} — голова может ошибаться",
            file=sys.stderr,
        )
    width, height = size
    if max_steps is None:
        max_steps = default_max_steps(width, height)
    policies = {
        "cheap": lambda game: (cheap_move(game), False),
        "safe": lambda game: (safe_move(game), True),
        "cascade": _cascade(service, threshold),
    }
    summary: dict[str, dict] = {}
    for name, policy in policies.items():
        rows = [
            _run(
                policy,
                seed=seed_base + seed,
                max_steps=max_steps,
                width=width,
                height=height,
            )
            for seed in range(episodes)
        ]
        wins = sum(row["won"] for row in rows)
        deaths = sum(row["dead"] for row in rows)
        summary[name] = {
            "wins": wins,
            "deaths": deaths,
            "timeouts": episodes - wins - deaths,
            "avg_score": sum(row["score"] for row in rows) / episodes,
            "escalation": sum(row["escalation"] for row in rows) / episodes,
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=Path("checkpoints/packs/snake"))
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument(
        "--size",
        type=size_arg,
        default=None,
        metavar="WxH",
        help="размер поля (по умолчанию — из метаданных пака, иначе 10x10)",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=1000,
        help="первый seed серии; не пересекается с seed'ами датасета (0..)",
    )
    args = parser.parse_args(argv)

    summary = evaluate(
        pack=args.pack,
        episodes=args.episodes,
        max_steps=args.max_steps,
        threshold=args.threshold,
        size=args.size,
        seed_base=args.seed_base,
    )
    print(f"{'политика':<9} {'побед':>6} {'смертей':>8} {'то':>4} {'очки':>7} {'эскал':>7}")
    for name, row in summary.items():
        print(
            f"{name:<9} {row['wins']:>6} {row['deaths']:>8} {row['timeouts']:>4} "
            f"{row['avg_score']:>7.1f} {row['escalation']:>6.0%}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
