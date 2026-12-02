"""Политика запроса: режим отказа и серверные пределы."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from api.server.limits import (
    MAX_COST_UNITS,
    MAX_COST_USD,
    MAX_LATENCY_MS,
    MAX_RISK_BUDGET,
)

PolicyMode = Literal["off", "abstain", "risk", "conformal"]


class PolicyError(ValueError):
    """Политика не поддерживается или превышает серверный предел."""

    def __init__(self, code: str, message: str, *, status_code: int = 422):
        self.code = code
        self.status_code = status_code
        super().__init__(message)


class Policy(BaseModel):
    """Необязательная политика на запрос; env остаётся дефолтом."""

    model_config = ConfigDict(extra="forbid")

    mode: PolicyMode = "off"
    risk_budget: float | None = Field(None, ge=0.0, allow_inf_nan=False)
    max_cost_units: float | None = Field(None, ge=0.0, allow_inf_nan=False)
    max_cost_usd: float | None = Field(None, ge=0.0, allow_inf_nan=False)
    latency_ms: float | None = Field(None, ge=0.0, allow_inf_nan=False)


def validate_policy(policy: Policy | None) -> None:
    """Серверные clamps: клиент не может обойти бюджет/цену/задержку."""
    if policy is None:
        return
    checks = (
        ("risk_budget", policy.risk_budget, MAX_RISK_BUDGET),
        ("max_cost_units", policy.max_cost_units, MAX_COST_UNITS),
        ("max_cost_usd", policy.max_cost_usd, MAX_COST_USD),
        ("latency_ms", policy.latency_ms, MAX_LATENCY_MS),
    )
    for name, value, limit in checks:
        if value is not None and value > limit:
            raise PolicyError(
                "POLICY_LIMIT_EXCEEDED",
                f"{name} exceeds server limit {limit:g}",
            )


__all__ = ["Policy", "PolicyError", "PolicyMode", "validate_policy"]
