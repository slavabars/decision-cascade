"""Две политики змейки: дешёвый срез и безопасный срез по гамильтонову циклу.

* `cheap_move` — жадный манхэттенский срез к еде без проверки цикла: дёшево, но
  регулярно режет назад и загоняет змейку в тупик (в прототипе гибнет всегда).
* `safe_move` — тот же срез, но разрешён только внутри участка цикла до еды и до
  собственного хвоста; иначе змейка идёт по циклу. Это «дорогой просчёт»: он
  держит тело непрерывной дугой и гарантированно доедает поле.

Голова `need_safe` предсказывает, разойдётся ли дешёвый ход с безопасным. Если
да — каскад платит за безопасный маршрут, иначе берёт дешёвый (они совпадают).
"""
from __future__ import annotations

from collections import deque

from examples.games.snake.env import DIRS, Snake, dir_to

Pos = tuple[int, int]


def manhattan(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _step(pos: Pos, name: str) -> Pos:
    dx, dy = DIRS[name]
    return (pos[0] + dx, pos[1] + dy)


def reachable(game: Snake, start: Pos, blocked: set[Pos]) -> set[Pos]:
    """Свободные клетки, достижимые из `start` в обход `blocked`."""
    seen = {start}
    queue = deque([start])
    while queue:
        pos = queue.popleft()
        for name in DIRS:
            nxt = _step(pos, name)
            if nxt in seen or not game.in_bounds(nxt) or nxt in blocked:
                continue
            seen.add(nxt)
            queue.append(nxt)
    return seen


def _shortcut(game: Snake, *, guarded: bool) -> str | None:
    """Срез к еде. `guarded=True` — только вперёд по циклу, не пересекая хвост."""
    if game.food is None or game.food == game.head:
        return None
    ham = game.ham
    head = game.head
    dist_food = ham.forward(head, game.food)
    dist_tail = ham.forward(head, game.tail)
    if guarded and dist_food >= dist_tail:
        return None
    best: tuple[tuple[int, int], str] | None = None
    for name in game.legal_moves():
        nxt = _step(head, name)
        fwd = ham.forward(head, nxt)
        if guarded and not (0 < fwd <= dist_food):
            continue
        key = (manhattan(nxt, game.food), -fwd)
        if best is None or key < best[0]:
            best = (key, name)
    return best[1] if best is not None else None


def _follow_cycle(game: Snake) -> str | None:
    nxt = game.ham.next_cell(game.head)
    name = dir_to(game.head, nxt)
    if name is not None and name in game.legal_moves():
        return name
    return None


def _survive(game: Snake) -> str | None:
    """Запасной ход: держать хвост достижимым и максимизировать место."""
    moves = game.legal_moves()
    if not moves:
        return None
    best: tuple[tuple[bool, int, int], str] | None = None
    for name in moves:
        nxt = _step(game.head, name)
        eating = nxt == game.food
        body = deque(game.snake)
        body.appendleft(nxt)
        if not eating:
            body.pop()
        tail = body[-1]
        blocked = set(body) - {nxt, tail}
        area = reachable(game, nxt, blocked)
        tail_ok = tail == nxt or tail in area
        food_gap = manhattan(nxt, game.food) if game.food is not None else 0
        key = (tail_ok, len(area), -food_gap)
        if best is None or key > best[0]:
            best = (key, name)
    return best[1] if best is not None else None


def cheap_move(game: Snake) -> str:
    """Дешёвый жадный срез; цикл не проверяется — ход может быть самоубийственным."""
    return (
        _shortcut(game, guarded=False)
        or _follow_cycle(game)
        or _survive(game)
        or (game.legal_moves() or ["R"])[0]
    )


def safe_move(game: Snake) -> str:
    """Безопасный срез по циклу с откатом на обход цикла и выживание."""
    return (
        _shortcut(game, guarded=True)
        or _follow_cycle(game)
        or _survive(game)
        or (game.legal_moves() or ["R"])[0]
    )


def need_safe(game: Snake) -> int:
    """Метка: расходятся ли дешёвый и безопасный ходы в этой позиции."""
    return int(cheap_move(game) != safe_move(game))
