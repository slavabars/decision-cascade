"""Разметка и дешёвый просчёт: какое действие выживает в ближайшие кадры.

Метка не придумана человеком: копия мира прокручивается вперёд с выбранным
действием (прыжок — импульс, присед — удержание, бег — ничего), и действие
помечается безопасным, если динозавр не сталкивается за горизонт. Среди
безопасных предпочитается «ничего не делать»: лишние прыжки сами по себе
опасны, если приземлиться перед кактусом.
"""
from __future__ import annotations

from examples.games.dino.features import ACTIONS
from examples.games.dino.sim import Sim

DEFAULT_HORIZON = 40


def survives(sim: Sim, action: str, horizon: int = DEFAULT_HORIZON) -> bool:
    trial = sim.copy()
    trial.spawn_enabled = False
    for step in range(horizon):
        if action == "duck":
            current = "duck"
        elif action == "jump":
            current = "jump" if step == 0 else "run"
        else:
            current = "run"
        trial.step(current)
        if trial.crashed:
            return False
    return True


def action_scores(sim: Sim, horizon: int = DEFAULT_HORIZON) -> dict[str, bool]:
    return {action: survives(sim, action, horizon) for action in ACTIONS}


def oracle_action(sim: Sim, horizon: int = DEFAULT_HORIZON) -> str:
    safe = action_scores(sim, horizon)
    if safe["run"]:
        return "run"
    nearest = next((o for o in sim.obstacles if o.x + o.w > 0), None)
    if nearest is not None and nearest.type == "PTERODACTYL" and safe["duck"]:
        return "duck"
    if safe["jump"]:
        return "jump"
    if safe["duck"]:
        return "duck"
    return "run"


def heuristic_action(
    gap: float | None,
    speed: float,
    obstacle_type: str = "none",
    obstacle_alt: str = "none",
    airborne: bool = False,
    horizon: int = DEFAULT_HORIZON,
) -> str:
    """Геометрический запасной ход, когда обученного пака нет."""
    if gap is None:
        return "run"
    ttc = gap / max(speed, 0.1)
    if airborne:
        return "run"
    if "ptero" in obstacle_type or obstacle_alt in {"low", "mid", "high"}:
        if obstacle_alt == "high":
            return "run"
        if 4 <= ttc <= 20:
            return "jump"
        return "run"
    if -2 <= ttc <= 22:
        return "jump"
    return "run"
