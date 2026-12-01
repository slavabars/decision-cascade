"""Объяснения решений: варианты, ближайшие примеры и калибровка.

Модуль намеренно не возвращает ``state`` и тексты примеров: наружу уходят
только метки вариантов, расстояния и агрегаты. Это позволяет объяснить решение,
не раскрывая пользовательские строки. Используется ``DecisionService.explain``.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from src.schemas import DecisionResult


def option_scores(result: DecisionResult) -> list[dict[str, Any]]:
    """Вероятности вариантов решения; для ``noul`` — ``yes``/``no``."""
    if result.type == "noul":
        probability = float(result.noul)
        return [
            {"label": "yes", "score": probability},
            {"label": "no", "score": 1.0 - probability},
        ]
    probabilities = getattr(result, "probabilities", None) or {}
    return [
        {"label": str(label), "score": float(score)}
        for label, score in probabilities.items()
    ]


def neighbor_matches(result: DecisionResult, label: Any) -> bool:
    """Совпадает ли метка соседа с текущим решением (подтверждающий пример)."""
    if result.type == "noul":
        predicted = 1 if float(result.noul) >= 0.5 else 0
        return int(bool(label)) == predicted
    if result.type == "choice":
        return str(label) == str(result.choice)
    probabilities = getattr(result, "probabilities", None) or {}
    if not probabilities:
        return False
    values = list(probabilities.values())
    best = max(range(len(values)), key=values.__getitem__)
    try:
        return int(label) == best
    except (TypeError, ValueError):
        return False


def cosine_distances(query: Tensor, examples: Tensor) -> list[float]:
    """Косинусное расстояние от запроса до каждого примера (``0`` — совпадение)."""
    if examples.numel() == 0:
        return []
    rows = examples.reshape(examples.shape[0], -1).to(torch.float32)
    vector = query.reshape(-1).to(torch.float32)
    query_norm = torch.linalg.vector_norm(vector)
    row_norms = torch.linalg.vector_norm(rows, dim=1)
    if float(query_norm) == 0.0:
        return [1.0] * rows.shape[0]
    similarity = (rows @ vector) / (row_norms.clamp_min(1e-12) * query_norm)
    return (1.0 - similarity).clamp(0.0, 2.0).tolist()


def rank_neighbors(
    query: Tensor,
    examples: Tensor,
    labels: list[Any],
    result: DecisionResult,
    *,
    name: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Ближайшие примеры без ``state``: вопрос, совпадение с решением, расстояние."""
    if limit <= 0 or not labels:
        return []
    distances = cosine_distances(query, examples)
    order = sorted(range(len(labels)), key=lambda index: distances[index])[:limit]
    return [
        {
            "question": name,
            "correct": neighbor_matches(result, labels[index]),
            "distance": round(float(distances[index]), 6),
        }
        for index in order
    ]
