"""Каскад: локальная голова решает, дорогой просчёт — только когда неуверенна."""
from __future__ import annotations

import json
from pathlib import Path

from api.server.service import DecisionService, HashStateEncoder

from examples.games.dino.features import Observation, text_state
from examples.games.dino.oracle import DEFAULT_HORIZON, heuristic_action, oracle_action
from examples.games.dino.sim import Sim
from examples.games.dino.specs import DINO_SPECS

DEFAULT_PACK = Path("checkpoints/packs/dino")


def load_service(pack: Path | None = None) -> DecisionService | None:
    pack = Path(pack) if pack else DEFAULT_PACK
    metadata = pack / "metadata.json"
    if not metadata.is_file():
        return None
    data = json.loads(metadata.read_text(encoding="utf-8"))
    dim = int(data["feature_dim"])
    return DecisionService(
        encoder=HashStateEncoder(dim),
        dim=dim,
        checkpoint_dir=pack,
        untrained_policy="refuse",
    )


class CascadeAgent:
    """Голова отвечает; если уверенность ниже порога — включается просчёт.

    ``mode``:
      * ``cascade`` — голова при ``confidence >= threshold``, иначе просчёт;
      * ``head``    — всегда голова (для честного замера);
      * ``oracle``  — всегда просчёт (верхняя граница качества);
      * ``heuristic`` — геометрический запасной ход без головы.
    """

    def __init__(
        self,
        pack: Path | None = None,
        *,
        threshold: float = 0.999,
        horizon: int = DEFAULT_HORIZON,
        mode: str = "cascade",
    ) -> None:
        self.service = load_service(pack)
        self.threshold = threshold
        self.horizon = horizon
        self.mode = mode if self.service is not None or mode in {"oracle", "heuristic"} else "heuristic"
        self.decisions = 0
        self.escalations = 0

    @property
    def has_head(self) -> bool:
        return self.service is not None

    def decide(self, obs: Observation, sim: Sim | None) -> tuple[str, dict]:
        self.decisions += 1
        fallback = self._fallback(obs, sim)

        if self.mode in {"oracle", "heuristic"} or self.service is None:
            return fallback, {"source": "fallback", "confidence": None, "probs": None}

        result = self.service.decide(text_state(obs), DINO_SPECS)["action"]
        confidence = float(result.confidence)
        if self.mode == "head" or confidence >= self.threshold:
            return result.choice, {
                "source": "head",
                "confidence": confidence,
                "probs": dict(result.probabilities),
            }

        self.escalations += 1
        return fallback, {
            "source": "escalated",
            "confidence": confidence,
            "probs": dict(result.probabilities),
        }

    def _fallback(self, obs: Observation, sim: Sim | None) -> str:
        if sim is not None and self.mode in {"oracle", "cascade", "head"}:
            return oracle_action(sim, self.horizon)
        return heuristic_action(
            obs.gap,
            obs.speed,
            obs.obstacle_type,
            obs.obstacle_alt,
            obs.airborne,
        )

    def stats(self) -> dict:
        share = self.escalations / self.decisions if self.decisions else 0.0
        return {
            "decisions": self.decisions,
            "escalations": self.escalations,
            "escalation_share": share,
        }
