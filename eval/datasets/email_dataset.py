"""Синтетический домен email-триажа: письмо -> приоритет, категория, ответ, тон.

Генератор строит письмо из латентных переменных (категория, приоритет, тон,
нужен ли ответ) и кладёт в текст ключевые слова, коррелирующие с метками. Это
не «настоящий» датасет, а воспроизводимый домен для проверки рецепта: обученные
головы должны выучить соответствие, а сервис — отвечать по паку без подгонки.
"""
from __future__ import annotations

from random import Random
from typing import Any

from eval.datasets.text_dataset import spec_from_api, split_examples
from src.sampler.questions import QuestionSpec

QUESTION_DATA: dict[str, dict[str, Any]] = {
    "priority": {
        "type": "choice",
        "instructions": "How urgent is this email for the support team",
        "options": ["low", "normal", "high", "urgent"],
    },
    "category": {
        "type": "choice",
        "instructions": "Which queue should handle this email",
        "options": ["billing", "technical", "account", "spam"],
    },
    "needs_reply": {
        "type": "noul",
        "instructions": "The sender expects a human reply",
    },
    "sentiment": {
        "type": "score",
        "instructions": "How negative is the sender's tone",
        "levels": ["positive", "neutral", "negative", "angry"],
    },
}

EMAIL_QUESTIONS = QUESTION_DATA
EMAIL_SPECS: dict[str, QuestionSpec] = {
    name: spec_from_api(data) for name, data in QUESTION_DATA.items()
}

CATEGORY_PHRASES = {
    "billing": [
        "I was charged twice for the same invoice and need a refund.",
        "The payment failed, but the subscription renewed anyway.",
        "Please send a corrected receipt for last month's invoice.",
    ],
    "technical": [
        "The app crashes with error 500 when I open the dashboard.",
        "Our API requests time out after the last release.",
        "The login page does not load and the console shows a frontend bug.",
    ],
    "account": [
        "I cannot reset my password and the two-factor code never arrives.",
        "Please change the email address on my account.",
        "I want to delete my account and all stored data.",
    ],
    "spam": [
        "You won a crypto giveaway, claim your prize now!",
        "Buy followers and grow your audience with this limited offer.",
        "Unsubscribe from this newsletter about amazing investment returns.",
    ],
}

PRIORITY_PHRASES = {
    "urgent": [
        "Production is down and we are losing customers every minute. ASAP!",
        "This is a critical outage; our whole team is blocked right now.",
    ],
    "high": [
        "This is blocking our team and we need it today.",
        "The deadline is tomorrow, please treat it as high priority.",
    ],
    "normal": [
        "Could you look at this during the week?",
        "No emergency, but a reply this week would help.",
    ],
    "low": [
        "No rush at all, just curious when you have time.",
        "Whenever you get to it, this can wait.",
    ],
}

SENTIMENT_PHRASES = {
    0: [
        "Thanks a lot, your support has been great so far.",
        "I really appreciate the quick help.",
    ],
    1: [
        "Hello, I have a question about the service.",
        "Thanks, just checking the usual details.",
    ],
    2: [
        "I am disappointed that this is still broken.",
        "It is frustrating to wait so long for an answer.",
    ],
    3: [
        "This is unacceptable and I am furious.",
        "I am angry; if this is not fixed I will consider legal action.",
    ],
}

NEEDS_REPLY_PHRASES = {
    1: [
        "Please reply with the next steps.",
        "Could a human follow up on this?",
    ],
    0: [
        "No reply needed, this is an automated notification.",
        "Do not reply to this message.",
    ],
}

SUBJECTS = {
    "billing": ["Invoice question", "Refund request", "Payment issue"],
    "technical": ["Dashboard error", "API timeout", "Login problem"],
    "account": ["Password reset", "Account details", "Delete account"],
    "spam": ["You won!", "Special offer", "Newsletter"],
}

#: Часть писем намеренно без явного сигнала: метка остаётся латентной, и домен
#: перестаёт быть тривиальным «keyword matching». Это ближе к реальной почте,
#: где категория и срочность не всегда проговорены.
GENERIC_CATEGORY = [
    "I have a question about my account and the service.",
    "Could you help me with something that is not working as expected?",
    "Please take a look at this request.",
]
GENERIC_PRIORITY = [
    "Please take a look when you can.",
    "Let me know what you need from me to move this forward.",
]
GENERIC_SUBJECT = "Question about the service"


def generate_email_examples(n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Детерминированные письма с метками; ``spam`` никогда не ждёт ответа."""
    rng = Random(seed)
    categories = list(CATEGORY_PHRASES)
    examples: list[dict[str, Any]] = []
    for index in range(n):
        category = rng.choice(categories)
        if category == "spam":
            priority = rng.choice(["low", "normal"])
            sentiment = rng.choice([1, 2])
            needs_reply = 0
        else:
            priority = rng.choices(
                ["low", "normal", "high", "urgent"],
                weights=[2, 5, 4, 2],
                k=1,
            )[0]
            sentiment = rng.choices([0, 1, 2, 3], weights=[1, 4, 4, 2], k=1)[0]
            needs_reply = 1 if rng.random() < 0.85 else 0
        category_phrase = (
            rng.choice(GENERIC_CATEGORY)
            if rng.random() < 0.2
            else rng.choice(CATEGORY_PHRASES[category])
        )
        priority_phrase = (
            rng.choice(GENERIC_PRIORITY)
            if rng.random() < 0.2
            else rng.choice(PRIORITY_PHRASES[priority])
        )
        sentiment_phrase = (
            rng.choice(SENTIMENT_PHRASES[1])
            if rng.random() < 0.1
            else rng.choice(SENTIMENT_PHRASES[sentiment])
        )
        subject = (
            GENERIC_SUBJECT
            if rng.random() < 0.1
            else rng.choice(SUBJECTS[category])
        )
        state = "\n\n".join(
            [
                f"Subject: {subject}",
                category_phrase,
                priority_phrase,
                sentiment_phrase,
                rng.choice(NEEDS_REPLY_PHRASES[needs_reply]),
            ]
        )
        examples.append(
            {
                "id": f"email-{index:05d}",
                "state": state,
                "labels": {
                    "priority": priority,
                    "category": category,
                    "needs_reply": needs_reply,
                    "sentiment": sentiment,
                },
            }
        )
    return examples


__all__ = [
    "EMAIL_QUESTIONS",
    "EMAIL_SPECS",
    "generate_email_examples",
    "split_examples",
]
