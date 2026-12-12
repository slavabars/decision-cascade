"""Согласованность релиза: версия, README, CHANGELOG и классификатор пакета.

Тест держит статус «stable» честным: если версия поднята, а README или CHANGELOG
забыли, релиз не пройдёт CI. Это дешевле, чем ловить расхождение в описании
пакета после публикации.
"""
from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import src

ROOT = Path(__file__).resolve().parents[1]
VERSION = src.__version__


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", VERSION), VERSION


def test_readme_status_matches_version():
    readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    major = int(VERSION.split(".")[0])
    expected = "stable" if major >= 1 else "beta"
    assert f"**Статус: {expected} ({VERSION}).**" in readme


def test_english_readme_status_matches_version():
    """Английская версия не должна отставать от версии — иначе она врёт."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    major = int(VERSION.split(".")[0])
    expected = "stable" if major >= 1 else "beta"
    assert f"**Status: {expected} ({VERSION}).**" in readme


def test_typescript_sdk_matches_release():
    """Версия npm-пакета SDK не должна расходиться с версией библиотеки."""
    package = json.loads(
        (ROOT / "sdk" / "typescript" / "package.json").read_text(encoding="utf-8")
    )
    assert package["name"] == "decision-cascade-sdk"
    assert package["version"] == VERSION
    assert package["publishConfig"] == {"access": "public"}


def test_changelog_has_release_section_and_link():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{VERSION}]" in changelog
    assert f"[{VERSION}]: https://github.com/slavabars/decision-cascade/" in changelog
    # Unreleased сравнивается с текущим релизом, а не с прошлым
    assert f"compare/v{VERSION}...HEAD" in changelog


def test_pyproject_classifier_matches_status():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    classifiers = config["project"]["classifiers"]
    major = int(VERSION.split(".")[0])
    expected = (
        "Development Status :: 5 - Production/Stable"
        if major >= 1
        else "Development Status :: 4 - Beta"
    )
    assert expected in classifiers
    assert not any(
        item.startswith("Development Status") and item != expected
        for item in classifiers
    )


def test_mcp_server_json_matches_release():
    """server.json для official MCP Registry должен совпадать с версией пакета."""
    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    assert server["version"] == VERSION
    package = server["packages"][0]
    assert package["registryType"] == "pypi"
    assert package["identifier"] == "decision-cascade"
    assert package["version"] == VERSION
    assert package["transport"]["type"] == "stdio"
    assert package["packageArguments"] == [
        {"type": "positional", "value": "mcp"},
        {"type": "positional", "value": "--stdio"},
    ]


def test_stability_doc_covers_guarantees():
    text = (ROOT / "docs" / "stability.md").read_text(encoding="utf-8")
    assert "Политика депрекации" in text
    assert "schema_version" in text
    assert "Критерии выхода" in text


def test_pypi_workflow_publishes_on_tags():
    workflow = (ROOT / ".github" / "workflows" / "pypi.yml").read_text(
        encoding="utf-8"
    )
    assert 'tags: ["v*"]' in workflow
    assert "uv publish" in workflow
    assert "PYPI_API_TOKEN" in workflow
    # uv берёт учётные данные только из UV_PUBLISH_TOKEN
    assert "UV_PUBLISH_TOKEN" in workflow
    # повторный запуск не должен перезаписывать опубликованную версию
    assert "pypi.org/pypi/decision-cascade/" in workflow
    assert "exists == 'false'" in workflow
    # проверяется артефакт из индекса, а не локальная сборка
    assert "Verify install from PyPI" in workflow


def test_release_instructions_are_not_public():
    """Процесс релиза — внутренняя инструкция, в публичном git её нет."""
    assert not (ROOT / "docs" / "release.md").exists()
    assert not (ROOT / "docs" / "en" / "release.md").exists()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "pip install decision-cascade" in readme
    assert "docs/release.md" not in readme
