"""Заглушки не возвращаются: в рантайме нет NotImplementedError и кодов «скоро»."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _runtime_sources() -> list[Path]:
    return sorted(
        path
        for folder in ("src", "api")
        for path in (ROOT / folder).rglob("*.py")
    )


def test_runtime_has_no_not_implemented_error():
    offenders = [
        str(path.relative_to(ROOT))
        for path in _runtime_sources()
        if "NotImplementedError" in path.read_text(encoding="utf-8")
    ]
    assert not offenders, f"заглушки в рантайме: {offenders}"


def test_runtime_has_no_exit_not_implemented():
    offenders = [
        str(path.relative_to(ROOT))
        for path in _runtime_sources()
        if "EXIT_NOT_IMPLEMENTED" in path.read_text(encoding="utf-8")
        or "_not_implemented(" in path.read_text(encoding="utf-8")
    ]
    assert not offenders, f"механизм заглушек вернулся: {offenders}"
