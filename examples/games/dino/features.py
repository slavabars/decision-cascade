"""Признаки состояния для головы decision-cascade и перенос из браузера."""
from __future__ import annotations

import math
from dataclasses import dataclass

from examples.games.dino.sim import DINO_W, DINO_X, DUCK_W, GROUND_Y, Sim

ACTIONS = ("run", "jump", "duck")


@dataclass
class Observation:
    speed: float
    gap: float | None
    ttc: float | None
    obstacle_type: str
    obstacle_alt: str
    obstacle_width: float
    airborne: bool
    ducking: bool
    altitude: float
    vy: float
    second_gap: float | None = None

    @property
    def dino_state(self) -> str:
        if self.ducking and not self.airborne:
            return "duck"
        if not self.airborne:
            return "ground"
        if self.altitude < 12:
            return "air_low"
        if self.altitude < 30:
            return "air_mid"
        return "air_high"

    @property
    def vy_state(self) -> str:
        if not self.airborne:
            return "none"
        if self.vy < -1:
            return "rising"
        if self.vy > 1:
            return "falling"
        return "apex"


def _bucket(value: float, edges: tuple[float, ...], labels: tuple[str, ...]) -> str:
    for edge, label in zip(edges, labels):
        if value <= edge:
            return label
    return labels[-1]


SPEED_EDGES = tuple(range(7, 25))
SPEED_LABELS = ("6-7",) + tuple(f"{i}-{i + 1}" for i in range(7, 24)) + ("24-25",)
GAP_EDGES = (0, 20, 40, 60, 80, 100, 130, 160, 200, 250, 320, 400)
GAP_LABELS = (
    "<=0",
    "1-20",
    "21-40",
    "41-60",
    "61-80",
    "81-100",
    "101-130",
    "131-160",
    "161-200",
    "201-250",
    "251-320",
    "321-400",
    "400+",
)
TTC_EDGES = (0,) + tuple(range(1, 21)) + (22, 24, 26, 28, 30, 33, 36, 40)
TTC_LABELS = (
    ("<=0",)
    + tuple(f"{i}-{i + 1}" for i in range(20))
    + ("20-22", "22-24", "24-26", "26-28", "28-30", "30-33", "33-36", "36-40")
    + ("40+",)
)
WIDTH_EDGES = (20, 30, 50, 80)
WIDTH_LABELS = ("1", "2", "3", "4", "5")

GAP_LT = tuple(range(10, 201, 10)) + (250, 300, 350, 400, 500, 600)
TTC_LT = tuple(range(1, 21)) + (22, 24, 26, 28, 30, 33, 36, 40)
ALT_LT = tuple(range(5, 31, 5)) + (40, 50, 60, 70, 80, 90)
VY_LT = tuple(range(-10, 11, 2))


def _fine_gap(value: float) -> str:
    if value <= 0:
        return "<=0"
    if value <= 200:
        return str(int(math.ceil(value / 5.0) * 5))
    if value <= 400:
        return str(int(math.ceil(value / 10.0) * 10))
    return str(int(math.ceil(value / 50.0) * 50))


def _fine_ttc(value: float) -> str:
    if value <= 0:
        return "<=0"
    if value <= 20:
        return str(int(math.ceil(value)))
    if value <= 40:
        return str(int(math.ceil(value / 2.0) * 2))
    return "40+"


def _fine_alt(value: float) -> str:
    if value <= 30:
        return str(int(math.ceil(value / 2.0) * 2))
    if value <= 60:
        return str(int(math.ceil(value / 5.0) * 5))
    return str(int(math.ceil(value / 10.0) * 10))


def _fine_vy(value: float) -> str:
    return str(int(round(value)))


def _fine_width(value: float) -> str:
    if value <= 100:
        return str(int(math.ceil(value / 5.0) * 5))
    return str(int(math.ceil(value / 25.0) * 25))


def _lt_tokens(name: str, value: float, thresholds: tuple[int, ...]) -> list[str]:
    return [f"{name}<{threshold}" for threshold in thresholds if value < threshold]


def _gap_to(obstacle, dino_x: float, dino_w: float) -> float:
    return obstacle.x - (dino_x + dino_w)


def observation_from_sim(sim: Sim) -> Observation:
    forward = [o for o in sim.obstacles if o.x + o.w > 0]
    forward.sort(key=lambda o: o.x)
    dino_w = DUCK_W if sim.ducking else DINO_W
    nearest = forward[0] if forward else None
    second = forward[1] if len(forward) > 1 else None
    gap = _gap_to(nearest, DINO_X, dino_w) if nearest else None
    second_gap = _gap_to(second, DINO_X, dino_w) if second else None
    if nearest is None:
        otype = "none"
        oalt = "none"
        ow = 0.0
    else:
        otype = nearest.type.lower()
        ow = nearest.w
        if nearest.type == "PTERODACTYL":
            if nearest.y >= 95:
                oalt = "low"
            elif nearest.y >= 65:
                oalt = "mid"
            else:
                oalt = "high"
        else:
            oalt = "ground"
    ttc = None if gap is None else gap / max(sim.speed, 0.1)
    return Observation(
        speed=sim.speed,
        gap=gap,
        ttc=ttc,
        obstacle_type=otype,
        obstacle_alt=oalt,
        obstacle_width=ow,
        airborne=sim.jumping or sim.altitude > 0.5,
        ducking=sim.ducking,
        altitude=sim.altitude,
        vy=sim.vy,
        second_gap=second_gap,
    )


def observation_from_payload(payload: dict) -> Observation:
    trex = payload.get("trex", {})
    speed = float(payload.get("speed", 6.0))
    ground = float(trex.get("ground", GROUND_Y))
    y = float(trex.get("y", ground))
    jumping = bool(trex.get("jumping", False))
    ducking = bool(trex.get("ducking", False))
    altitude = max(0.0, ground - y)
    dino_x = float(trex.get("x", 24.0))
    dino_w = DUCK_W if ducking else DINO_W

    obstacles = sorted(
        payload.get("obstacles", []),
        key=lambda item: float(item.get("x", 10**9)),
    )
    forward = [
        item
        for item in obstacles
        if float(item.get("x", 0)) + float(item.get("w", 0)) > dino_x
    ]
    nearest = forward[0] if forward else None
    second = forward[1] if len(forward) > 1 else None
    gap = float(nearest["x"]) - (dino_x + dino_w) if nearest else None
    second_gap = float(second["x"]) - (dino_x + dino_w) if second else None

    if nearest is None:
        otype = "none"
        oalt = "none"
        ow = 0.0
    else:
        otype = str(nearest.get("type", "CACTUS_SMALL")).lower()
        ow = float(nearest.get("w", 0))
        if "ptero" in otype:
            oy = float(nearest.get("y", 75))
            if oy >= 95:
                oalt = "low"
            elif oy >= 65:
                oalt = "mid"
            else:
                oalt = "high"
        else:
            oalt = "ground"

    ttc = None if gap is None else gap / max(speed, 0.1)
    return Observation(
        speed=speed,
        gap=gap,
        ttc=ttc,
        obstacle_type=otype,
        obstacle_alt=oalt,
        obstacle_width=ow,
        airborne=jumping or altitude > 0.5,
        ducking=ducking,
        altitude=altitude,
        vy=float(trex.get("vy", 0.0)),
        second_gap=second_gap,
    )


def text_state(obs: Observation) -> str:
    """Текст состояния: только токены ``ключ=значение``, без дробей.

    Hash-энкодер считает bag-of-words, поэтому признаки дискретизированы.
    Составные токены (``type_ttc=...``) дают линейной голове взаимодействия,
    которые иначе ей пришлось бы ловить по отдельности.
    """
    speed = _bucket(obs.speed, SPEED_EDGES, SPEED_LABELS)
    tokens = [f"speed={speed}", f"otype={obs.obstacle_type}", f"oalt={obs.obstacle_alt}"]
    if obs.gap is None or obs.ttc is None:
        tokens += ["gap=none", "ttc=none"]
    else:
        gap = _bucket(obs.gap, GAP_EDGES, GAP_LABELS)
        ttc = _bucket(obs.ttc, TTC_EDGES, TTC_LABELS)
        tokens += [
            f"gap={gap}",
            f"gapf={_fine_gap(obs.gap)}",
            f"ttc={ttc}",
            f"ttcf={_fine_ttc(obs.ttc)}",
            f"gap_speed={gap}_{speed}",
            f"type_ttc={obs.obstacle_type}_{ttc}",
            f"alt_ttc={obs.obstacle_alt}_{ttc}",
        ]
        tokens += _lt_tokens("gap", obs.gap, GAP_LT)
        tokens += _lt_tokens("ttc", obs.ttc, TTC_LT)
    if obs.gap is not None:
        width = _bucket(obs.obstacle_width, WIDTH_EDGES, WIDTH_LABELS)
        tokens += [
            f"owidth={width}",
            f"owf={_fine_width(obs.obstacle_width)}",
        ]
    if obs.second_gap is not None:
        second = _bucket(obs.second_gap, GAP_EDGES, GAP_LABELS)
        second_ttc = obs.second_gap / max(obs.speed, 0.1)
        tokens += [
            f"gap2={second}",
            f"gap2f={_fine_gap(obs.second_gap)}",
            f"ttc2f={_fine_ttc(second_ttc)}",
        ]
    tokens += [
        f"dino={obs.dino_state}",
        f"vy={obs.vy_state}",
        f"duck={'yes' if obs.ducking else 'no'}",
        f"altf={_fine_alt(obs.altitude)}",
        f"vyf={_fine_vy(obs.vy)}",
    ]
    tokens += _lt_tokens("alt", obs.altitude, ALT_LT)
    tokens += _lt_tokens("vy", obs.vy, VY_LT)
    return " ".join(tokens)
