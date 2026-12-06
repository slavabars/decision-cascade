"""Docker-образ: контракт сборки и публикации.

Тест держит то, что легко сломать незаметно: не-root пользователь, healthcheck,
CPU-сборка torch, runtime-зависимости не шире requirements.txt и workflow,
который публикует образ только по тегу с проверкой версии.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _dockerfile() -> str:
    return (ROOT / "Dockerfile").read_text(encoding="utf-8")


def _requirement_names(text: str) -> set[str]:
    names = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = re.split(r"[\[<>=!~; ]", line, maxsplit=1)[0].lower()
        if name:
            names.add(name)
    return names


def test_dockerfile_runs_unprivileged_with_healthcheck():
    text = _dockerfile()
    assert "USER decision" in text
    assert "HEALTHCHECK" in text
    assert "/health" in text
    assert "EXPOSE 8000" in text


def test_dockerfile_uses_cpu_torch():
    text = _dockerfile()
    assert "download.pytorch.org/whl/cpu" in text
    assert "FROM nvidia" not in text
    assert "--index-url https://download.pytorch.org/whl/cpu" in text


def test_dockerfile_runtime_dependencies_are_declared():
    """В образе нет пакетов, которых нет в requirements.txt."""
    dockerfile = _dockerfile()
    block = dockerfile.split('"transformers>=4.40"', 1)[1].split("COPY pyproject.toml", 1)[0]
    declared = _requirement_names(
        (ROOT / "requirements.txt").read_text(encoding="utf-8")
    )
    used = set(re.findall(r'"([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?[<>=!~]', block))
    used.add("transformers")
    missing = sorted(name.lower() for name in used if name.lower() not in declared)
    assert not missing, f"Dockerfile ставит пакеты вне requirements.txt: {missing}"


def test_dockerignore_excludes_state_and_secrets():
    text = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    lines = {line.strip() for line in text.splitlines()}
    for needle in (".git", "data", "checkpoints", "dist", "internal", "tests"):
        assert needle in lines, f".dockerignore не исключает {needle}"


def test_docker_workflow_publishes_on_tag_with_version_check():
    text = (ROOT / ".github/workflows/docker.yml").read_text(encoding="utf-8")
    assert 'tags: ["v*"]' in text
    assert "DOCKERHUB_USERNAME" in text
    assert "DOCKERHUB_TOKEN" in text
    assert "Check tag matches package version" in text
    assert "build-args: VERSION=" in text
    assert "/decisions" in text
    # Действия закреплены по SHA, как в остальных workflow.
    uses = re.findall(r"uses:\s+(\S+)", text)
    assert uses
    for action in uses:
        assert re.search(r"@[0-9a-f]{40}$", action), f"действие без SHA: {action}"
