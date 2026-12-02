"""Очистка ``usage`` от полей, которые считает сервер, а не бэкенд.

Внешний SystemOne — недоверенный источник: его ``usage`` копируется в ответ
как есть, поэтому чужой ``cost_usd``/``route`` не должен выглядеть как
серверный расчёт. Поля вырезаются и на верхнем уровне, и в ``fallback``,
куда ``CascadeBackend`` кладёт ответ внешнего бэкенда.
"""
from __future__ import annotations

from typing import Any

#: Поля синхронного слоя: маршрут, цена, задержка и пометки отказа.
SERVER_USAGE_FIELDS = frozenset(
    {"abstained", "abstentions", "cost_usd", "latency_ms", "route"}
)


def strip_server_usage(usage: dict[str, Any] | None) -> dict[str, Any] | None:
    """Убирает серверные поля на верхнем уровне и рекурсивно в ``fallback``."""
    if usage is None:
        return None
    result = {
        key: value for key, value in usage.items() if key not in SERVER_USAGE_FIELDS
    }
    fallback = result.get("fallback")
    if isinstance(fallback, dict):
        result["fallback"] = strip_server_usage(fallback)
    return result


__all__ = ["SERVER_USAGE_FIELDS", "strip_server_usage"]
