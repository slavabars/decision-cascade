"""Упаковка: wheel не должен тянуть обучение и dev-инструменты."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _names(text: str) -> set[str]:
    names: set[str] = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = re.split(r"[\[<>=!~; ]", line, maxsplit=1)[0].lower()
        if name:
            names.add(name)
    return names


def test_pyproject_uses_runtime_requirements():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dynamic = config["tool"]["setuptools"]["dynamic"]
    assert dynamic["dependencies"]["file"] == ["requirements-runtime.txt"]


def test_wheel_dependencies_exclude_training_and_dev_tools():
    runtime = _names((ROOT / "requirements-runtime.txt").read_text(encoding="utf-8"))
    forbidden = {
        "trl",
        "accelerate",
        "datasets",
        "pandas",
        "peft",
        "scikit-learn",
        "matplotlib",
        "pytest",
        "pytest-cov",
        "pre-commit",
        "ruff",
    }
    assert not runtime & forbidden, sorted(runtime & forbidden)


def test_runtime_requirements_are_a_subset_of_the_full_environment():
    runtime = _names((ROOT / "requirements-runtime.txt").read_text(encoding="utf-8"))
    full = _names((ROOT / "requirements.txt").read_text(encoding="utf-8"))
    assert runtime <= full, sorted(runtime - full)


def test_training_and_dev_extras_exist():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = config["project"]["optional-dependencies"]
    assert "trl>=0.9" in extras["train"]
    assert "peft>=0.10" in extras["train"]
    assert "pytest>=8.0" in extras["dev"]
    assert "ruff>=0.3" in extras["dev"]


def test_manifest_ships_requirements_for_sdist_builds():
    text = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "requirements*.txt" in text
    assert "README.ru.md" in text
