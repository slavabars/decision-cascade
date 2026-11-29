"""Гигиена публичного репозитория: локальные документы не должны попадать в git."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


def _forbidden(path: str) -> bool:
    """Локальные документы в любом каталоге, не только в корне."""
    return (
        path in {"ROADMAP.md", "AGENTS.md", "internal", ".opencode"}
        or path.endswith(("/ROADMAP.md", "/AGENTS.md"))
        or path.startswith(("internal/", ".opencode/"))
    )


def test_local_documents_are_not_tracked():
    """ROADMAP.md и internal/ — локальные документы, не для публичного git."""
    if not (ROOT / ".git").exists() or shutil.which("git") is None:
        pytest.skip("git metadata is not available")
    tracked = _git("ls-files", "-z").stdout.split("\0")
    bad = [path for path in tracked if path and _forbidden(path)]
    assert not bad, f"локальные файлы попали в git: {bad}"


def test_local_documents_are_ignored():
    """Правила .gitignore не должны потеряться при чистке."""
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("ROADMAP.md", "internal/", ".opencode/", "AGENTS.md"):
        assert pattern in text, f"в .gitignore нет {pattern}"
