"""Контракт вопроса для головы змейки."""
from __future__ import annotations

from typing import Any

from eval.datasets.text_dataset import spec_from_api

SNAKE_QUESTIONS: dict[str, dict[str, Any]] = {
    "need_safe": {
        "type": "noul",
        "instructions": (
            "Разойдётся ли дешёвый жадный срез к еде с безопасным срезом по "
            "гамильтонову циклу в этой позиции?"
        ),
    },
}

SNAKE_SPECS = {name: spec_from_api(data) for name, data in SNAKE_QUESTIONS.items()}
