"""Признаки для головы и рендер змейки.

Состояние — только то, что известно до хода: окно вокруг головы, где еда и хвост,
сколько свободного места, и геометрия **дешёвого** хода вдоль гамильтонова цикла.
Дорогой guard-поиск (проверка безопасного среза) сюда не входит — именно его
голова и учится предсказывать, чтобы не платить за него на каждом шаге.
"""
from __future__ import annotations

from collections import deque

from examples.games.snake.env import (
    BODY,
    DIRS,
    EMPTY,
    FOOD,
    HEAD,
    WALL,
    Snake,
)
from examples.games.snake.planner import cheap_move, manhattan

WINDOW = 5
Pos = tuple[int, int]


def _bucket(value: int, edges: tuple[int, ...], labels: tuple[str, ...]) -> str:
    for edge, label in zip(edges, labels):
        if value <= edge:
            return label
    return labels[-1]


def _signed(value: int) -> str:
    if value < 0:
        return "neg"
    if value == 0:
        return "zero"
    if value <= 3:
        return "pos_small"
    if value <= 9:
        return "pos_mid"
    return "pos_big"


def _window(game: Snake) -> list[str]:
    half = WINDOW // 2
    body = set(game.snake) - {game.head}
    rows: list[str] = []
    for dy in range(-half, half + 1):
        cells: list[str] = []
        for dx in range(-half, half + 1):
            pos = (game.head[0] + dx, game.head[1] + dy)
            if dx == 0 and dy == 0:
                cells.append(HEAD)
            elif game.food is not None and pos == game.food:
                cells.append(FOOD)
            elif pos in body:
                cells.append(BODY)
            elif not game.in_bounds(pos):
                cells.append(WALL)
            else:
                cells.append(EMPTY)
        rows.append("".join(cells).replace(" ", "_"))
    return rows


def _reachable_area(game: Snake) -> int:
    """Сколько свободных клеток достижимо из головы (тело статично)."""
    blocked = set(game.snake) - {game.head}
    seen = {game.head}
    queue = deque([game.head])
    while queue:
        pos = queue.popleft()
        for name in DIRS:
            dx, dy = DIRS[name]
            nxt = (pos[0] + dx, pos[1] + dy)
            if nxt in seen or not game.in_bounds(nxt) or nxt in blocked:
                continue
            seen.add(nxt)
            queue.append(nxt)
    return len(seen)


def _cheap_geometry(game: Snake) -> dict[str, str]:
    """Геометрия дешёвого хода по циклу — дёшево известна до решения."""
    ham = game.ham
    head = game.head
    if game.food is None:
        return {
            "slack": "none",
            "dist_food": "none",
            "cheap_fwd": "none",
            "cheap_back": "no",
            "cheap_beyond": "no",
            "cheap_cycle": "no",
            "cheap_in_window": "no",
            "fwd_candidates": "0",
            "cheap_gate": "none_none",
        }
    dist_food = ham.forward(head, game.food)
    dist_tail = ham.forward(head, game.tail)
    slack = dist_tail - dist_food
    slack_label = _signed(slack)
    legal = game.legal_moves()
    in_window = 0
    if slack > 0:
        for name in legal:
            dx, dy = DIRS[name]
            pos = (head[0] + dx, head[1] + dy)
            fwd = ham.forward(head, pos)
            if 0 < fwd <= dist_food:
                in_window += 1
    name = cheap_move(game)
    nxt = (head[0] + DIRS[name][0], head[1] + DIRS[name][1])
    if nxt not in ham.index:
        # вне поля/цикла — дешёвой геометрии нет
        return {
            "slack": slack_label,
            "dist_food": _bucket(dist_food, (1, 2, 4, 8, 16), ("1", "2", "3-4", "5-8", "9-16", "17+")),
            "cheap_fwd": "none",
            "cheap_back": "no",
            "cheap_beyond": "no",
            "cheap_cycle": "no",
            "cheap_in_window": "no",
            "fwd_candidates": _bucket(in_window, (0, 1, 2), ("0", "1", "2", "3+")),
            "cheap_gate": f"{slack_label}_none",
        }
    fwd = ham.forward(head, nxt)
    fwd_label = _bucket(fwd, (1, 3, 6, 12), ("1", "2-3", "4-6", "7-12", "13+"))
    backward = fwd > ham.n // 2
    beyond = slack > 0 and fwd > dist_food
    return {
        "slack": slack_label,
        "dist_food": _bucket(dist_food, (1, 2, 4, 8, 16), ("1", "2", "3-4", "5-8", "9-16", "17+")),
        "cheap_fwd": fwd_label,
        "cheap_back": "yes" if backward else "no",
        "cheap_beyond": "yes" if beyond else "no",
        "cheap_cycle": "yes" if fwd == 1 else "no",
        "cheap_in_window": "yes" if slack > 0 and 0 < fwd <= dist_food else "no",
        "fwd_candidates": _bucket(in_window, (0, 1, 2), ("0", "1", "2", "3+")),
        "cheap_gate": f"{slack_label}_{fwd_label}",
    }


def text_state(game: Snake) -> str:
    """Компактное состояние: окно, еда/хвост, место, геометрия дешёвого хода."""
    head = game.head
    tokens = [f"snake w{i}={row}" for i, row in enumerate(_window(game))]
    if game.food is not None:
        dx = game.food[0] - head[0]
        dy = game.food[1] - head[1]
        tokens += [
            f"food_dx={_signed(dx)}",
            f"food_dy={_signed(dy)}",
            f"food_manh={_bucket(manhattan(head, game.food), (1, 2, 4, 7, 10), ('1', '2', '3-4', '5-7', '8-10', '11+'))}",
        ]
    else:
        tokens += ["food_dx=none", "food_dy=none", "food_manh=touch"]
    tokens += [
        f"tail_manh={_bucket(manhattan(head, game.tail), (1, 2, 4, 7, 10), ('1', '2', '3-4', '5-7', '8-10', '11+'))}",
        f"area={_bucket(_reachable_area(game), (5, 10, 20, 40, 70), ('5', '10', '20', '40', '70', '70+'))}",
        f"exits={_bucket(len(game.legal_moves()), (1, 2, 3), ('1', '2', '3', '4'))}",
        f"length={_bucket(len(game.snake), (3, 10, 25, 50, 80), ('3', '10', '25', '50', '80', '80+'))}",
    ]
    geom = _cheap_geometry(game)
    tokens += [f"{key}={value}" for key, value in geom.items()]
    return " ".join(tokens)


_RESET = "\x1b[0m"
_GREEN = "\x1b[92m"
_DIM = "\x1b[90m"
_YELLOW = "\x1b[93m"
_RED = "\x1b[91m"
_BLUE = "\x1b[94m"


def render(game: Snake, *, color: bool = True) -> str:
    """Поле двумя символами на клетку: читаемо и одинаково во всех шрифтах."""
    grid = game.board()
    lines: list[str] = []
    for y in range(game.height):
        cells: list[str] = []
        for x in range(game.width):
            char = grid[y][x]
            if char == HEAD:
                cell, tint = "██", _YELLOW
            elif char == BODY:
                cell, tint = "██", _GREEN
            elif char == FOOD:
                cell, tint = "● ", _RED
            elif char == WALL:
                cell, tint = "██", _BLUE
            else:
                cell, tint = "· ", _DIM
            cells.append(f"{tint}{cell}{_RESET}" if color and tint else cell)
        lines.append("".join(cells))
    return "\n".join(lines)
