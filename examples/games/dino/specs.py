"""Контракт вопроса для головы динозавра."""
from __future__ import annotations

from typing import Any

from eval.datasets.text_dataset import spec_from_api

DINO_QUESTIONS: dict[str, dict[str, Any]] = {
    "action": {
        "type": "choice",
        "instructions": (
            "Choose the dinosaur's next action to survive the obstacles ahead. "
            "Run means keep the current ground state, jump means jump over the "
            "obstacle, duck means duck under it or drop faster while airborne."
        ),
        "options": ["run", "jump", "duck"],
        "criteria": {
            "run": "no action is needed or the dinosaur is already in the air",
            "jump": "a jump now clears the upcoming cactus or bird",
            "duck": "ducking avoids a high obstacle or shortens a jump",
        },
    },
}

DINO_SPECS = {name: spec_from_api(data) for name, data in DINO_QUESTIONS.items()}
