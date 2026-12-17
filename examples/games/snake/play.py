"""Партия в змейку: голова решает, когда включить безопасный срез по циклу.

Голова `need_safe` отвечает на вопрос «разойдётся ли дешёвый жадный срез с
безопасным?». Пока вероятность ниже порога — идём дешёвым срезом и не платим за
guard-поиск. Выше — считаем безопасный срез по гамильтонову циклу, который
держит тело непрерывной дугой и доедает поле до конца.

    python -m examples.games.snake.play --pack checkpoints/packs/snake --seed 3
    python -m examples.games.snake.play --pack checkpoints/packs/snake --seed 3 --milestone 300
    python -m examples.games.snake.play --pack checkpoints/packs/snake --size 12x8

Демо-режим (`--demo`) очищает экран и печатает каждый кадр с паузой — для записи.
Размер поля задаётся `--size WxH` (высота чётная); по умолчанию берётся из
метаданных пака, иначе 10x10.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from examples.games.snake.env import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    Snake,
    default_max_steps,
    format_size,
    size_arg,
)
from examples.games.snake.evaluate import load_service, pack_board
from examples.games.snake.planner import cheap_move, safe_move
from examples.games.snake.specs import SNAKE_SPECS
from examples.games.snake.state import render, text_state

CLEAR = "\x1b[2J\x1b[H"
DIM = "\x1b[90m"
BOLD = "\x1b[1m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
RESET = "\x1b[0m"


def _verdict(probability: float, escalated: bool) -> str:
    if escalated:
        return f"{YELLOW}need_safe={probability:.2f} → безопасный срез по циклу{RESET}"
    return f"{GREEN}need_safe={probability:.2f} → дешёвый жадный срез{RESET}"


def _frame(game: Snake, probability: float | None, escalated: bool, label: str) -> str:
    size = format_size(game.width, game.height)
    lines = [
        f"{BOLD}decision-cascade · змейка {size}{RESET}",
        render(game),
    ]
    if probability is not None:
        lines.append(_verdict(probability, escalated))
    lines.append(
        f"{DIM}очки {game.score} · длина {len(game.snake)} · "
        f"шаг {game.steps} · {label}{RESET}"
    )
    return "\n".join(lines)


def play(
    *,
    pack: Path,
    seed: int = 0,
    threshold: float = 0.1,
    max_steps: int | None = None,
    demo: bool = False,
    delay: float = 0.04,
    milestone: int = 0,
    size: tuple[int, int] | None = None,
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
    game = Snake(width=width, height=height, seed=seed)
    escalations = moves = 0
    started = time.perf_counter()
    next_milestone = milestone or None
    while not game.done() and game.steps < max_steps:
        probability = float(service.decide(text_state(game), SNAKE_SPECS)["need_safe"].noul)
        escalated = probability >= threshold
        name = safe_move(game) if escalated else cheap_move(game)
        escalations += int(escalated)
        game.step(name)
        moves += 1

        if demo:
            print(CLEAR, end="")
            print(_frame(game, probability, escalated, f"эскалаций {escalations}/{moves}"))
            time.sleep(delay)
        elif next_milestone is not None and game.steps >= next_milestone:
            print(CLEAR, end="")
            print(_frame(game, probability, escalated, f"эскалаций {escalations}/{moves}"))
            print()
            next_milestone += milestone

    elapsed = time.perf_counter() - started
    if not demo:
        print(_frame(game, None, False, "финиш"))
    return {
        "score": game.score,
        "won": game.won,
        "dead": game.dead,
        "steps": game.steps,
        "length": len(game.snake),
        "escalation": escalations / max(1, moves),
        "seconds": elapsed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=Path("checkpoints/packs/snake"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--demo", action="store_true", help="очистка экрана, паузы, каждый кадр")
    parser.add_argument("--delay", type=float, default=0.04)
    parser.add_argument("--milestone", type=int, default=0, help="кадр каждые N шагов")
    parser.add_argument(
        "--size",
        type=size_arg,
        default=None,
        metavar="WxH",
        help="размер поля (по умолчанию — из метаданных пака, иначе 10x10)",
    )
    args = parser.parse_args(argv)

    stats = play(
        pack=args.pack,
        seed=args.seed,
        threshold=args.threshold,
        max_steps=args.max_steps,
        demo=args.demo,
        delay=args.delay,
        milestone=args.milestone,
        size=args.size,
    )
    if stats["won"]:
        outcome = f"{GREEN}победа: поле доедено{RESET}"
    elif stats["dead"]:
        outcome = f"{YELLOW}смерть на {stats['score']} очках{RESET}"
    else:
        outcome = f"{YELLOW}лимит шагов на {stats['score']} очках{RESET}"
    print(
        f"\n{BOLD}Итог: {outcome} · очки {stats['score']} · длина {stats['length']} · "
        f"эскалаций {stats['escalation']:.0%} · шагов {stats['steps']} · "
        f"{stats['seconds']:.1f} c{RESET}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
