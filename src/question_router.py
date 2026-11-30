"""Роутер вопросов: парафраз имени -> известный вопрос из пака.

Режимы:

* ``off`` — ничего не менять;
* ``exact`` — совпадение нормализованного текста инструкции;
* ``embedding`` — косинус эмбеддингов инструкций не ниже порога.

Роутер только переименовывает вопрос на известный; ответы возвращаются под
исходными именами, чтобы клиент не зависел от каталога.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable

from src.sampler.questions import QuestionSpec, spec_to_dict

ROUTER_MODES = ("off", "exact", "embedding")
DEFAULT_THRESHOLD = 0.9
_NORMALIZE = re.compile(r"[^0-9a-zа-яё]+")


def normalize_instructions(text: str) -> str:
    """Нижний регистр, без пунктуации и лишних пробелов."""
    return " ".join(_NORMALIZE.sub(" ", text.lower()).split())


def _spec_key(spec: QuestionSpec) -> tuple:
    payload = spec_to_dict(spec)
    criteria = payload.get("criteria")
    if isinstance(criteria, dict):
        criteria = tuple(sorted(criteria.items()))
    return (
        payload.get("type"),
        tuple(payload.get("options") or ()),
        tuple(payload.get("levels") or ()),
        tuple(criteria or ()),
    )


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(
        sum(b * b for b in right)
    )
    return dot / norm if norm else 0.0


def route_questions(
    questions: dict[str, QuestionSpec],
    catalog: dict[str, QuestionSpec],
    *,
    mode: str = "off",
    threshold: float = DEFAULT_THRESHOLD,
    encode: Callable[[list[str]], list[list[float]]] | None = None,
) -> tuple[dict[str, QuestionSpec], dict[str, str]]:
    """Вернуть (вопросы для голов, {исходное имя: известное имя})."""
    if mode not in ROUTER_MODES:
        raise ValueError(f"unknown question router mode: {mode!r}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"router threshold must be in [0, 1], got {threshold}")
    if mode == "off" or not catalog:
        return dict(questions), {}

    normalized = {
        name: text
        for name, spec in catalog.items()
        if (text := normalize_instructions(spec.instructions))
    }
    routed: dict[str, QuestionSpec] = {}
    transfers: dict[str, str] = {}
    incoming = list(questions.items())
    vectors: list[list[float]] | None = None
    catalog_vectors: list[list[float]] | None = None
    if mode == "embedding" and encode is not None:
        texts = [spec.instructions for _, spec in incoming]
        catalog_texts = [catalog[name].instructions for name in normalized]
        vectors = encode(texts)
        catalog_vectors = encode(catalog_texts)

    for index, (name, spec) in enumerate(incoming):
        if name in catalog:
            routed[name] = spec
            continue
        target: str | None = None
        if mode == "exact":
            key = normalize_instructions(spec.instructions)
            for candidate, text in normalized.items():
                if text == key and _spec_key(catalog[candidate]) == _spec_key(spec):
                    target = candidate
                    break
        elif mode == "embedding" and vectors and catalog_vectors:
            best_score = -1.0
            for catalog_index, candidate in enumerate(normalized):
                if _spec_key(catalog[candidate]) != _spec_key(spec):
                    continue
                score = _cosine(vectors[index], catalog_vectors[catalog_index])
                if score > best_score:
                    best_score = score
                    target = candidate
            if best_score < threshold:
                target = None
        if target is None or target in questions:
            # Имя-цель клиент запросил явно: перенос затёр бы его ответ.
            routed[name] = spec
            continue
        transfers[name] = target
        routed[target] = catalog[target]
    return routed, transfers
