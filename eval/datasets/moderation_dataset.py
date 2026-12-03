"""Синтетический домен модерации: сообщение -> категория, действие, риск.

Тексты шаблонные и намеренно мягкие: это не датасет токсичности и не готовый
модератор, а воспроизводимый домен для проверки рецепта. Часть сообщений
обезличена, чтобы метка не читалась по одному ключевому слову.
"""
from __future__ import annotations

from random import Random
from typing import Any

from eval.datasets.text_dataset import spec_from_api, split_examples
from src.sampler.questions import QuestionSpec

QUESTION_DATA: dict[str, dict[str, Any]] = {
    "category": {
        "type": "choice",
        "instructions": "What kind of content is this message",
        "options": ["safe", "spam", "harassment", "adult"],
    },
    "action": {
        "type": "choice",
        "instructions": "What should moderation do with this message",
        "options": ["allow", "flag", "remove", "escalate"],
    },
    "needs_review": {
        "type": "noul",
        "instructions": "A human moderator must review this message",
    },
    "severity": {
        "type": "score",
        "instructions": "How severe is the violation",
        "levels": ["none", "low", "medium", "high"],
    },
}

MODERATION_QUESTIONS = QUESTION_DATA
MODERATION_SPECS: dict[str, QuestionSpec] = {
    name: spec_from_api(data) for name, data in QUESTION_DATA.items()
}

TEMPLATES = {
    "safe": [
        "Thanks for the update, this looks good.",
        "Great stream today, I learned a lot.",
        "I disagree with the take, but thanks for sharing it.",
        "The docs are clear, the example worked on the first try.",
    ],
    "spam": [
        "Buy 10k followers now, limited offer!",
        "Claim your crypto giveaway at this link.",
        "Work from home and earn $5000 a week.",
        "Follow for follow, check my profile for deals.",
    ],
    "harassment": [
        "You are useless and everyone here hates you.",
        "Nobody wants you here, just leave.",
        "Keep posting and you will regret it.",
        "You are pathetic, stop talking to people.",
    ],
    "adult": [
        "Check out this explicit adult content link.",
        "NSFW photos in my profile, click here.",
        "Adult video available at this address.",
        "Uncensored adult content, direct message me.",
    ],
}

#: Обезличенные сообщения: метка остаётся латентной, поэтому домен не сводится
#: к поиску одного слова. Такие примеры — честная часть ошибки модели.
GENERIC = [
    "Please review this post and let me know.",
    "Here is the message the user reported.",
    "This comment was flagged by a user.",
    "Can you take a look at this thread?",
]


def _labels(category: str, rng: Random) -> dict[str, Any]:
    if category == "safe":
        return {"action": "allow", "needs_review": 0, "severity": 0}
    if category == "spam":
        return {"action": "remove", "needs_review": 0, "severity": 1}
    if category == "harassment":
        return {
            "action": "escalate",
            "needs_review": 1,
            "severity": rng.choice([2, 3]),
        }
    return {"action": "remove", "needs_review": 1, "severity": 2}


def generate_moderation_examples(n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Детерминированные сообщения с метками категории/действия/риска."""
    rng = Random(seed)
    categories = list(TEMPLATES)
    examples: list[dict[str, Any]] = []
    for index in range(n):
        category = rng.choice(categories)
        state = (
            rng.choice(GENERIC)
            if rng.random() < 0.12
            else rng.choice(TEMPLATES[category])
        )
        labels = {"category": category, **_labels(category, rng)}
        examples.append(
            {
                "id": f"moderation-{index:05d}",
                "state": state,
                "labels": labels,
            }
        )
    return examples


__all__ = [
    "MODERATION_QUESTIONS",
    "MODERATION_SPECS",
    "generate_moderation_examples",
    "split_examples",
]
