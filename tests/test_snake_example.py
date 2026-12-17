"""Змейка: среда, политики, разметка и размер поля без обучения.

Тесты быстрые и детерминированные: ни сети, ни обученного пака они не требуют.
"""
from __future__ import annotations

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
