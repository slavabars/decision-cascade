"""Поверхности для ИИ-агентов: машинный контекст и его актуальность.

Агент находит проект по ``llms.txt`` и читает ``llms-full.txt``; тест держит
ссылки рабочими, а собранный контекст — синхронным с английскими доками.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_llms_txt_links_point_to_existing_files():
    text = (ROOT / "llms.txt").read_text(encoding="utf-8")
    assert text.startswith("# decision-cascade")
    links = re.findall(
        r"\]\(https://github\.com/slavabars/decision-cascade/blob/main/([^)#]+)",
        text,
    )
    assert links, "в llms.txt нет ссылок на документы"
    missing = [path for path in links if not (ROOT / path).is_file()]
    assert not missing, f"llms.txt ссылается на отсутствующие файлы: {missing}"


def test_llms_txt_covers_agent_entry_points():
    text = (ROOT / "llms.txt").read_text(encoding="utf-8")
    for needle in ("pip install decision-cascade", "decision mcp --stdio", "noul"):
        assert needle in text, f"llms.txt не упоминает {needle!r}"


def test_llms_full_is_up_to_date():
    """Собранный контекст не должен расходиться с английскими доками."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_llms.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_agent_guide_exists_in_both_languages():
    ru = (ROOT / "docs" / "agent-integration.md").read_text(encoding="utf-8")
    en = (ROOT / "docs" / "en" / "agent-integration.md").read_text(encoding="utf-8")
    assert "decision mcp --stdio" in ru
    assert "decision mcp --stdio" in en
    assert "docs/mcp.md" in ru
    assert "docs/en/mcp.md" in en


def test_docs_site_exposes_machine_context():
    docs = ROOT / "docs"
    assert (docs / "llms.txt").is_file()
    assert (docs / "robots.txt").is_file()
    robots = (docs / "robots.txt").read_text(encoding="utf-8")
    for bot in ("GPTBot", "ClaudeBot", "PerplexityBot", "CCBot"):
        assert bot in robots
    config = (docs / "_config.yml").read_text(encoding="utf-8")
    assert "jekyll-sitemap" in config


def test_readmes_point_agents_to_machine_context():
    for name, guide in (
        ("README.ru.md", "docs/agent-integration.md"),
        ("README.md", "docs/en/agent-integration.md"),
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "llms.txt" in text, f"{name} не ссылается на llms.txt"
        assert guide in text, f"{name} не ссылается на {guide}"
