"""Физика Chrome Dinosaur Game: координаты, прыжок и столкновения.

Константы и формулы взяты из Chromium `offline.js` / извлечённой игры
(wayou/t-rex-runner): гравитация 0.6, начальная скорость прыжка
``-10 - speed/10``, экранные координаты, коллизионные боксы кактусов и
птеродактилей. Симулятор нужен, чтобы размечать решения без самой игры:
метка «прыгнуть/пригнуться/бежать» считается прогоном мира вперёд.
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass

VIEW_W = 600
GROUND_Y = 93
DINO_X = 24
DINO_W = 44
DINO_H = 47
DUCK_W = 59
DUCK_H = 25

GRAVITY = 0.6
DROP_VELOCITY = -5.0
INITIAL_JUMP_VELOCITY = -10.0
MAX_JUMP_HEIGHT = 30
MIN_JUMP_HEIGHT = 30
SPEED_DROP_COEFFICIENT = 3

BASE_SPEED = 6.0
MAX_SPEED = 25.0
ACCELERATION = 0.001
GAP_COEFFICIENT = 0.6
MAX_OBSTACLE_LENGTH = 3
SPAWN_LEAD_FRAMES = 48

RUN_BOXES = (
    (22, 0, 17, 16),
    (1, 18, 30, 9),
    (10, 35, 14, 8),
    (1, 24, 29, 5),
    (5, 30, 21, 4),
    (9, 34, 15, 4),
)
DUCK_BOXES = ((1, 18, 55, 25),)

TYPES = {
    "CACTUS_SMALL": {
        "width": 17,
        "height": 35,
        "yPos": 105,
        "multiple_speed": 4,
        "min_gap": 120,
        "min_speed": 0,
        "boxes": ((0, 7, 5, 27), (4, 0, 6, 34), (10, 4, 7, 14)),
    },
    "CACTUS_LARGE": {
        "width": 25,
        "height": 50,
        "yPos": 90,
        "multiple_speed": 7,
        "min_gap": 120,
        "min_speed": 0,
        "boxes": ((0, 12, 7, 38), (8, 0, 7, 49), (13, 10, 10, 38)),
    },
    "PTERODACTYL": {
        "width": 46,
        "height": 40,
        "yPos": (100, 75, 50),
        "multiple_speed": 999,
        "min_gap": 150,
        "min_speed": 8.5,
        "speed_offset": 0.8,
        "boxes": (
            (15, 15, 16, 5),
            (18, 21, 24, 6),
            (2, 14, 4, 3),
            (6, 10, 4, 7),
            (10, 8, 6, 9),
        ),
    },
}


def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


@dataclass
class Obstacle:
    type: str
    x: float
    y: float
    w: float
    h: float
    boxes: tuple[tuple[float, float, float, float], ...]
    gap: int = 0
    speed_offset: float = 0.0

    def collides(self, dino_boxes) -> bool:
        for bx, by, bw, bh in self.boxes:
            box = (self.x + bx, self.y + by, bw, bh)
            if any(_overlap(box, dino) for dino in dino_boxes):
                return True
        return False


def make_obstacle(
    type_name: str,
    *,
    x: float,
    y: float,
    size: int = 1,
    gap: int = 0,
    speed_offset: float = 0.0,
) -> Obstacle:
    cfg = TYPES[type_name]
    base_w = cfg["width"]
    size = max(1, size)
    width = base_w * size
    boxes = [list(box) for box in cfg["boxes"]]
    if size > 1 and len(boxes) >= 3:
        boxes[1][2] = width - boxes[0][2] - boxes[2][2]
        boxes[2][0] = width - boxes[2][2]
    return Obstacle(
        type=type_name,
        x=x,
        y=y,
        w=width,
        h=cfg["height"],
        boxes=tuple(tuple(box) for box in boxes),
        gap=gap,
        speed_offset=speed_offset,
    )


class Sim:
    """Один прогон игры. ``action`` — ``run``, ``jump`` или ``duck``."""

    def __init__(
        self,
        *,
        seed: int = 0,
        spawn: bool = True,
        start_x: float = VIEW_W,
        start_speed: float = BASE_SPEED,
    ) -> None:
        self.rng = random.Random(seed)
        self.spawn_enabled = spawn
        self.start_x = start_x
        self.speed = max(BASE_SPEED, min(MAX_SPEED, start_speed))
        self.distance = 0.0
        self.frames = 0
        self.crashed = False
        self.ground_y = GROUND_Y
        self.y = GROUND_Y
        self.vy = 0.0
        self.jumping = False
        self.ducking = False
        self.reached_min = False
        self.speed_drop = False
        self.jump_count = 0
        self.obstacles: list[Obstacle] = []
        if spawn:
            self._maybe_spawn()

    # -- состояние ---------------------------------------------------------
    @property
    def score(self) -> int:
        return round(self.distance * 0.025)

    @property
    def altitude(self) -> float:
        return max(0.0, self.ground_y - self.y)

    @property
    def min_jump_height(self) -> float:
        return self.ground_y - MIN_JUMP_HEIGHT

    def dino_boxes(self) -> tuple[tuple[float, float, float, float], ...]:
        boxes = DUCK_BOXES if self.ducking else RUN_BOXES
        return tuple(
            (DINO_X + bx, self.y + by, bw, bh) for bx, by, bw, bh in boxes
        )

    def copy(self) -> Sim:
        other = Sim.__new__(Sim)
        other.__dict__ = self.__dict__.copy()
        other.obstacles = [copy.copy(obstacle) for obstacle in self.obstacles]
        return other

    # -- управление --------------------------------------------------------
    def jump(self) -> None:
        if self.crashed or self.jumping:
            return
        self.ducking = False
        self.jumping = True
        self.vy = INITIAL_JUMP_VELOCITY - self.speed / 10.0
        self.reached_min = False
        self.speed_drop = False

    def _update_jump(self) -> None:
        multiplier = SPEED_DROP_COEFFICIENT if self.speed_drop else 1
        self.y += round(self.vy * multiplier)
        self.vy += GRAVITY
        if self.y < self.min_jump_height or self.speed_drop:
            self.reached_min = True
        if (
            (self.y < MAX_JUMP_HEIGHT or self.speed_drop)
            and self.reached_min
            and self.vy < DROP_VELOCITY
        ):
            self.vy = DROP_VELOCITY
        if self.y > self.ground_y:
            self.y = self.ground_y
            self.vy = 0.0
            self.jumping = False
            self.reached_min = False
            self.speed_drop = False
            self.jump_count += 1

    def step(self, action: str = "run") -> None:
        if self.crashed:
            return
        self.frames += 1

        if action == "jump":
            self.jump()
            self.speed_drop = False
        elif action == "duck":
            if self.jumping:
                self.speed_drop = True
            else:
                self.ducking = True
        else:
            self.ducking = False
            self.speed_drop = False

        if self.jumping:
            self._update_jump()
        else:
            self.y = self.ground_y

        self.speed = min(MAX_SPEED, self.speed + ACCELERATION)
        self.distance += self.speed

        for obstacle in self.obstacles:
            obstacle.x -= math.floor(self.speed + obstacle.speed_offset)
        self.obstacles = [o for o in self.obstacles if o.x + o.w > 0]

        if self.spawn_enabled:
            self._maybe_spawn()

        if any(o.collides(self.dino_boxes()) for o in self.obstacles):
            self.crashed = True

    # -- генерация мира ----------------------------------------------------
    def _maybe_spawn(self) -> None:
        if not self.obstacles:
            self._add_obstacle()
            return
        last = self.obstacles[-1]
        if last.x + last.w + last.gap < VIEW_W:
            self._add_obstacle()

    def _add_obstacle(self) -> None:
        available = [
            name
            for name, cfg in TYPES.items()
            if self.speed >= cfg["min_speed"]
        ]
        weights = []
        for name in available:
            cfg = TYPES[name]
            if name == "PTERODACTYL":
                weights.append(1.0)
            elif name == "CACTUS_LARGE":
                weights.append(2.0)
            else:
                weights.append(3.0)
        type_name = self.rng.choices(available, weights=weights, k=1)[0]
        cfg = TYPES[type_name]
        size = 1
        if type_name.startswith("CACTUS") and self.speed >= cfg["multiple_speed"]:
            size = self.rng.randint(1, MAX_OBSTACLE_LENGTH)
        if type_name == "PTERODACTYL":
            y = self.rng.choice(cfg["yPos"])
            speed_offset = cfg["speed_offset"] * (1 if self.rng.random() > 0.5 else -1)
        else:
            y = cfg["yPos"]
            speed_offset = 0.0
        width = cfg["width"] * size
        min_gap = round(width * self.speed + cfg["min_gap"] * GAP_COEFFICIENT)
        max_gap = round(min_gap * 1.5)
        gap = self.rng.randint(min_gap, max_gap)
        spawn_x = max(self.start_x, round(self.speed * SPAWN_LEAD_FRAMES))
        self.obstacles.append(
            make_obstacle(
                type_name,
                x=spawn_x,
                y=y,
                size=size,
                gap=gap,
                speed_offset=speed_offset,
            )
        )

    # -- перенос состояния из браузера ------------------------------------
    @classmethod
    def from_payload(cls, payload: dict) -> Sim:
        """Собрать мир из состояния настоящей игры (для fallback-просчёта)."""
        trex = payload.get("trex", {})
        sim = cls(seed=0, spawn=False)
        sim.speed = float(payload.get("speed", BASE_SPEED))
        sim.ground_y = float(trex.get("ground", GROUND_Y))
        sim.y = float(trex.get("y", sim.ground_y))
        sim.vy = float(trex.get("vy", 0.0))
        sim.jumping = bool(trex.get("jumping", False))
        sim.ducking = bool(trex.get("ducking", False))
        sim.reached_min = sim.y < sim.ground_y
        sim.obstacles = []
        for item in payload.get("obstacles", []):
            type_name = str(item.get("type", "CACTUS_SMALL"))
            if type_name not in TYPES:
                continue
            width = float(item.get("w", TYPES[type_name]["width"]))
            size = max(1, round(width / TYPES[type_name]["width"]))
            sim.obstacles.append(
                make_obstacle(
                    type_name,
                    x=float(item.get("x", VIEW_W)),
                    y=float(item.get("y", TYPES[type_name]["yPos"])),
                    size=size,
                    speed_offset=float(item.get("speed_offset", 0.0)),
                )
            )
        sim.obstacles.sort(key=lambda o: o.x)
        return sim
