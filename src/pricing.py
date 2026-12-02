"""Таблица цен внешних моделей: абстрактные единицы -> доллары за вызов.

Протокол Jev/SystemOne не возвращает число токенов, поэтому цену приходится
задавать за **вызов**, а не за миллион токенов. Таблица — обычный JSON::

    {
      "models": {
        "clef-flash": 0.00015,
        "laya": {"per_call_usd": 0.0005}
      },
      "default_per_call_usd": null
    }

Допустим и плоский вид без обёртки ``models`` — ``{"clef-flash": 0.00015}``.
Неизвестная модель без ``default_per_call_usd`` остаётся без цены: сервис
честно не показывает ``cost_usd``, а не выдаёт её за ноль.

Файл читается из ``DECISION_PRICE_TABLE`` (путь или inline JSON). Ошибка
разбора — ошибка старта: молча занулить стоимость хуже, чем не подняться.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

DEFAULT_ENV = "DECISION_PRICE_TABLE"


def _parse_price(raw: Any, where: str) -> float:
    """Цена за вызов: конечное неотрицательное число; bool — не число."""
    if isinstance(raw, Mapping):
        unknown = set(raw) - {"per_call_usd"}
        if unknown:
            raise ValueError(
                f"{where} has unknown keys: {sorted(unknown)}"
            )
        if "per_call_usd" not in raw:
            raise ValueError(f"{where} requires 'per_call_usd'")
        raw = raw["per_call_usd"]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"{where} must be a number or an object with per_call_usd")
    price = float(raw)
    if not math.isfinite(price) or price < 0.0:
        raise ValueError(f"{where} must be a finite number >= 0")
    return price


@dataclass(frozen=True)
class PriceTable:
    """Цены внешних моделей за один вызов в долларах США."""

    models: Mapping[str, float]
    default_per_call_usd: float | None = None

    def __post_init__(self) -> None:
        prices: dict[str, float] = {}
        for model, price in self.models.items():
            if not isinstance(model, str) or not model.strip():
                raise ValueError("model names in a price table must be non-empty strings")
            prices[model] = _parse_price(price, f"price for {model!r}")
        default = self.default_per_call_usd
        if default is not None:
            default = _parse_price(default, "default_per_call_usd")
        if not prices and default is None:
            raise ValueError("price table is empty: add a model or default_per_call_usd")
        object.__setattr__(self, "models", MappingProxyType(prices))
        object.__setattr__(self, "default_per_call_usd", default)

    @classmethod
    def from_value(cls, value: str | Path | Mapping[str, Any]) -> PriceTable:
        """Разбирает путь к JSON, inline JSON или уже разобранный словарь."""
        if isinstance(value, Mapping):
            data: Any = dict(value)
        else:
            text = str(value).strip()
            if not text:
                raise ValueError("price table is empty")
            path = Path(text).expanduser()
            raw = path.read_text(encoding="utf-8") if path.is_file() else text
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "price table must be a JSON file or inline JSON object"
                ) from exc
        if not isinstance(data, dict):
            raise TypeError("price table must be a JSON object")
        default = data.pop("default_per_call_usd", None)
        if "models" in data:
            extra = set(data) - {"models"}
            if extra:
                raise ValueError(
                    f"price table has unknown top-level keys: {sorted(extra)}"
                )
            models = data["models"]
        else:
            models = data
        if not isinstance(models, Mapping):
            raise TypeError("price table 'models' must be an object")
        return cls(models=models, default_per_call_usd=default)

    def price(self, model: str) -> float | None:
        """Цена модели за вызов; ``None`` — модель не покрыта таблицей."""
        return self.models.get(model, self.default_per_call_usd)

    def as_dict(self) -> dict[str, Any]:
        return {
            "models": dict(self.models),
            "default_per_call_usd": self.default_per_call_usd,
        }


def load_price_table(value: str | Path | Mapping[str, Any] | None) -> PriceTable | None:
    """Таблица из значения ``DECISION_PRICE_TABLE``; пустое — выключено."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return PriceTable.from_value(value)


__all__ = ["DEFAULT_ENV", "PriceTable", "load_price_table"]
