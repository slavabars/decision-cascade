"""Детерминированная змейка на сетке: поле, тело, еда, гамильтонов цикл.

Среда сделана так, чтобы эпизод воспроизводился по seed, а решение проверялось
очками (длина змейки), а не разметкой. Размер поля задаётся `width`/`height`;
при чётной высоте на нём строится гамильтонов цикл — он и есть «дорогой, но
надёжный» путь, которым змейка гарантированно доедает поле до конца.
"""
from __future__ import annotations

import argparse
import random
from collections import deque

DIRS = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
OPPOSITE = {"U": "D", "D": "U", "L": "R", "R": "L"}

WALL = "#"
BODY = "o"
HEAD = "H"
FOOD = "*"
EMPTY = " "

DEFAULT_WIDTH = 10
DEFAULT_HEIGHT = 10  # чётная высота нужна для гамильтонова цикла
START_LENGTH = 3

Pos = tuple[int, int]


def validate_size(width: int, height: int, length: int = START_LENGTH) -> None:
    """Проверить размеры поля и стартовую длину под требования цикла."""
    if width < 2 or height < 2:
        raise ValueError("поле должно быть минимум 2x2")
    if height % 2 != 0:
        raise ValueError("для гамильтонова цикла нужна чётная высота сетки")
    if length < 1 or length >= width * height:
        raise ValueError(
            f"стартовая длина {length} должна быть в [1, {width * height})"
        )


def parse_size(text: str, *, length: int = START_LENGTH) -> tuple[int, int]:
    """Размер поля из строки: `10`, `10x10`, `12x8`, `12,8` (высота чётная)."""
    raw = text.strip().lower().replace("*", "x").replace(",", "x")
    if "x" in raw:
        w_str, h_str = raw.split("x", 1)
    else:
        w_str = h_str = raw
    try:
        width, height = int(w_str), int(h_str)
    except ValueError as exc:
        raise ValueError(
            f"не разобрал размер поля {text!r}; ожидаю WxH, например 10x10"
        ) from exc
    validate_size(width, height, length)
    return width, height


def format_size(width: int, height: int) -> str:
    return f"{width}x{height}"


def size_arg(text: str) -> tuple[int, int]:
    """Тип для argparse: разобрать `--size` и показать понятную ошибку."""
    try:
        return parse_size(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def default_max_steps(width: int, height: int) -> int:
    """Щедрый лимит шагов на партию: растёт вместе с площадью поля."""
    return max(6000, 50 * width * height)


def dir_to(head: Pos, nxt: Pos) -> str | None:
    """Имя направления, ведущего из `head` в соседнюю `nxt`."""
    for name, (dx, dy) in DIRS.items():
        if (head[0] + dx, head[1] + dy) == nxt:
            return name
    return None


def build_cycle(w: int, h: int) -> list[Pos]:
    """Гамильтонов цикл обхода сетки (нужна чётная высота).

    Схема: левый столбец — «коридор возврата», остальные столбцы обходятся
    змейкой по строкам, после чего коридор замыкает цикл в стартовую клетку.
    """
    if h % 2 != 0:
        raise ValueError("для гамильтонова цикла нужна чётная высота сетки")
    order: list[Pos] = [(0, 0)]
    for y in range(h):
        xs = range(1, w) if y % 2 == 0 else range(w - 1, 0, -1)
        order.extend((x, y) for x in xs)
    order.extend((0, y) for y in range(h - 1, 0, -1))
    if len(order) != w * h:
        raise AssertionError(f"цикл не покрыл сетку: {len(order)} != {w * h}")
    return order


class Hamiltonian:
    """Порядок клеток вдоль цикла и быстрый доступ «индекс -> клетка»."""

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.cycle = build_cycle(w, h)
        self.n = len(self.cycle)
        self.index = {cell: i for i, cell in enumerate(self.cycle)}

    def forward(self, a: Pos, b: Pos) -> int:
        """Сколько шагов вперёд по циклу от `a` до `b` (по модулю)."""
        return (self.index[b] - self.index[a]) % self.n

    def next_cell(self, pos: Pos) -> Pos:
        return self.cycle[(self.index[pos] + 1) % self.n]


class Snake:
    """Состояние партии: тело (голова первая), еда, счёт и статус."""

    def __init__(
        self,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        seed: int = 0,
        length: int = START_LENGTH,
        *,
        ham_start: bool = True,
    ):
        validate_size(width, height, length)
        self.width, self.height = width, height
        self.ham = Hamiltonian(width, height)
        self.rng = random.Random(seed)
        self.seed = seed
        if ham_start:
            # непрерывная дуга вдоль цикла: голова — дальше всех по циклу
            body = [self.ham.cycle[length - 1 - i] for i in range(length)]
            self.snake: deque[Pos] = deque(body)
        else:
            cy = height // 2
            cx = width // 2
            self.snake = deque((cx - i, cy) for i in range(length))
        self.score = 0
        self.steps = 0
        self.dead = False
        self.won = False
        self.food: Pos | None = None
        self._spawn()

    # ----- геометрия -----------------------------------------------------
    @property
    def head(self) -> Pos:
        return self.snake[0]

    @property
    def tail(self) -> Pos:
        return self.snake[-1]

    def in_bounds(self, pos: Pos) -> bool:
        return 0 <= pos[0] < self.width and 0 <= pos[1] < self.height

    def occupied(self, *, eating: bool) -> set[Pos]:
        """Клетки тела, которые мешают шагу (хвост уедет, если не едим)."""
        body = set(self.snake)
        if not eating:
            body.discard(self.tail)
        return body

    def free_cells(self) -> list[Pos]:
        taken = set(self.snake)
        return [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in taken
        ]

    def legal_moves(self) -> list[str]:
        out: list[str] = []
        for name, (dx, dy) in DIRS.items():
            nxt = (self.head[0] + dx, self.head[1] + dy)
            if not self.in_bounds(nxt):
                continue
            if nxt in self.occupied(eating=nxt == self.food):
                continue
            out.append(name)
        return out

    # ----- динамика ------------------------------------------------------
    def _spawn(self) -> None:
        free = self.free_cells()
        self.food = self.rng.choice(free) if free else None

    def step(self, name: str) -> None:
        if self.done():
            return
        if name not in DIRS:
            raise ValueError(f"неизвестное направление: {name!r}")
        self.steps += 1
        dx, dy = DIRS[name]
        nxt = (self.head[0] + dx, self.head[1] + dy)
        eating = nxt == self.food
        if not self.in_bounds(nxt) or nxt in self.occupied(eating=eating):
            self.dead = True
            return
        self.snake.appendleft(nxt)
        if eating:
            self.score += 1
            if not self.free_cells():
                self.won = True
                self.food = None
                return
            self._spawn()
        else:
            self.snake.pop()

    def copy(self) -> Snake:
        clone = Snake.__new__(Snake)
        clone.width, clone.height = self.width, self.height
        clone.ham = self.ham
        clone.rng = random.Random()
        clone.rng.setstate(self.rng.getstate())
        clone.seed = self.seed
        clone.snake = deque(self.snake)
        clone.score = self.score
        clone.steps = self.steps
        clone.dead = self.dead
        clone.won = self.won
        clone.food = self.food
        return clone

    def done(self) -> bool:
        return self.dead or self.won

    def board(self) -> list[list[str]]:
        grid = [[EMPTY for _ in range(self.width)] for _ in range(self.height)]
        if self.food is not None:
            grid[self.food[1]][self.food[0]] = FOOD
        for x, y in list(self.snake)[::-1]:
            grid[y][x] = BODY
        grid[self.head[1]][self.head[0]] = HEAD
        return grid
