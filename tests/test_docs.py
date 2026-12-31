"""Документация не отстаёт от кода: коды ошибок API описаны в troubleshooting."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "api"
DOC = ROOT / "docs" / "troubleshooting.md"


def _api_error_codes() -> set[str]:
    codes: set[str] = set()
    for path in API.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        codes.update(re.findall(r'"code": "([A-Z][A-Z_]+)"', path.read_text()))
    return codes


def test_every_api_error_code_is_documented():
    codes = _api_error_codes()
    assert codes, "в api/ не найдено ни одного кода ошибки — сломался поиск"
    text = DOC.read_text(encoding="utf-8")
    missing = sorted(code for code in codes if f"`{code}`" not in text)
    assert not missing, f"коды ошибок не описаны в docs/troubleshooting.md: {missing}"


def test_troubleshooting_covers_known_failure_modes():
    text = DOC.read_text(encoding="utf-8")
    for needle in (
        "UNTRAINED_HEADS",
        "MODALITY_NOT_SUPPORTED",
        "BACKEND_UNAVAILABLE",
        "DECISION_CASCADE_REMOTE_ACCURACY",
        "choice_head",
        "DECISION_FEATURE_DIM",
        "/ready",
    ):
        assert needle in text, f"нет раздела про {needle}"


def test_deploy_doc_links_back():
    deploy = (ROOT / "docs" / "deploy.md").read_text(encoding="utf-8")
    troubleshooting = DOC.read_text(encoding="utf-8")
    assert "troubleshooting.md" in deploy
    assert "deploy.md" in troubleshooting


def test_observability_doc_covers_every_metric():
    from api.server import metrics

    text = (ROOT / "docs" / "observability.md").read_text(encoding="utf-8")
    for metric in (
        metrics.REQUESTS,
        metrics.LATENCY,
        metrics.DECISIONS,
        metrics.UNTRAINED_REFUSALS,
        metrics.READY,
        metrics.HEADS_LOADED,
    ):
        assert metric._name in text, f"метрика {metric._name} не описана"


def test_observability_alert_metrics_exist_in_registry():
    """Метрики из примеров алертов должны реально существовать в реестре."""
    import re

    from prometheus_client import REGISTRY

    text = (ROOT / "docs" / "observability.md").read_text(encoding="utf-8")
    known: set[str] = set()
    for family in REGISTRY.collect():
        known.add(family.name)
        for suffix in ("_total", "_bucket", "_count", "_sum"):
            known.add(family.name + suffix)
    referenced = set(re.findall(r"\bdecision_[a-z0-9_]+\b", text))
    missing = sorted(name for name in referenced if name not in known)
    assert not missing, f"в алертах упомянуты неизвестные метрики: {missing}"


def test_weak_labeling_doc_and_module_exist():
    doc = (ROOT / "docs" / "weak-labeling.md").read_text(encoding="utf-8")
    module = (ROOT / "training" / "labeling" / "run.py").read_text(encoding="utf-8")
    assert "training.labeling.run" in doc
    assert "train_heads" in doc
    assert "def label_examples" in module


def test_readmes_have_equal_section_coverage():
    """README.md и README.ru.md — полные версии, а не краткий и полный.

    Языки разные, но набор смысловых разделов должен совпадать: иначе одна из
    страниц снова станет «урезанной» и разойдётся с другой.
    """
    en = (ROOT / "README.md").read_text(encoding="utf-8")
    ru = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    english_sections = (
        "For AI agents",
        "Demo: four games",
        "Quick start (2 minutes)",
        "Benchmarks on public datasets",
        "How it works",
        "Positioning",
        "Installation",
        "Environment setup",
        "Running the server",
        "Configuration",
        "Use it from Python",
        "API reference",
        "Evaluation",
        "Train your own heads",
        "Deploy",
        "Observability",
        "Repository structure",
        "Limitations and plans",
        "Documentation",
        "Tests, lint, coverage",
        "Contributing",
        "License",
        "Security",
    )
    russian_sections = (
        "Для ИИ-агентов",
        "Демо: четыре игры",
        "Быстрый старт (2 минуты)",
        "Бенчмарки: публичные наборы",
        "Что это за подход",
        "Позиционирование",
        "Установка",
        "Установка окружения",
        "Запуск сервера",
        "Как менять модель",
        "Остановка сервера",
        "Использование: справочник API",
        "Оценка качества",
        "Обучение голов",
        "Тесты, линт, покрытие",
        "Deploy",
        "Наблюдаемость",
        "Структура репозитория",
        "Ограничения и планы",
        "Участие",
        "Лицензия",
        "Безопасность",
    )
    for heading in english_sections:
        assert f"## {heading}" in en, f"в README.md нет раздела {heading}"
    for heading in russian_sections:
        assert f"## {heading}" in ru, f"в README.ru.md нет раздела {heading}"


def test_english_readme_toc_anchors_exist():
    import re

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    toc = readme.split("<summary><b>Contents</b></summary>", 1)[1].split("</details>", 1)[0]
    anchors = set(re.findall(r"\]\(#([^)]+)\)", toc))
    assert anchors, "оглавление README.md не содержит ссылок"

    def slug(heading: str) -> str:
        value = heading.strip().lower()
        value = re.sub(r"[^\w\s-]", "", value, flags=re.UNICODE)
        return value.replace(" ", "-")

    known = {
        slug(line[3:]) for line in readme.splitlines() if line.startswith("## ")
    }
    missing = sorted(anchor for anchor in anchors if anchor not in known)
    assert not missing, f"битые якоря в README.md: {missing}"


def test_readme_links_new_docs():
    readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    assert "docs/observability.md" in readme
    assert "docs/weak-labeling.md" in readme
    assert "/metrics" in readme


def test_drift_doc_describes_tools_and_gate():
    text = (ROOT / "docs" / "drift.md").read_text(encoding="utf-8")
    assert "training.feedback.run" in text
    assert "eval.drift.run" in text
    assert "--control" in text
    assert "--replay" in text
    readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    assert "docs/drift.md" in readme
    assert "training.feedback.run" in readme


def test_latency_and_russian_docs_linked():
    readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    assert "docs/latency.md" in readme
    assert "docs/ru-benchmark.md" in readme
    assert "eval.latency.sweep" in readme
    assert "ru_sentiment" in readme
    latency = (ROOT / "docs" / "latency.md").read_text(encoding="utf-8")
    assert "eval.latency.sweep" in latency
    russian = (ROOT / "docs" / "ru-benchmark.md").read_text(encoding="utf-8")
    assert "ru_sentiment" in russian
    assert "cointegrated/rubert-tiny2" in russian


def test_exploration_doc_describes_measurement_and_switch():
    text = (ROOT / "docs" / "exploration.md").read_text(encoding="utf-8")
    assert "eval.feedback.run" in text
    assert "DECISION_CASCADE_EXPLORE" in text
    assert "IPS" in text
    assert "stratified" in text
    readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    assert "docs/exploration.md" in readme
    stability = (ROOT / "docs" / "stability.md").read_text(encoding="utf-8")
    assert "DECISION_CASCADE_EXPLORE" in stability


def test_exploration_docs_describe_weight_cap_honestly():
    ru = (ROOT / "docs" / "exploration.md").read_text(encoding="utf-8")
    en = (ROOT / "docs" / "en" / "exploration.md").read_text(encoding="utf-8")

    assert "только в хвосте" not in ru
    assert "only in the tail" not in en
    assert "0.05" in ru and "0.05" in en
    assert "предупреждение" in ru or "предупреждает" in ru
    assert "warn" in en


def test_state_contract_and_canonical_helper_are_documented():
    """`state` — непрозрачная строка, а не JSON: контракт должен быть явным."""
    readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    assert "canonical_state" in readme
    en_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "canonical_state" in en_readme
    stability = (ROOT / "docs" / "stability.md").read_text(encoding="utf-8")
    assert "непрозрачная строка" in stability
    assert "canonical_state" in stability
    en_stability = (ROOT / "docs" / "en" / "stability.md").read_text(encoding="utf-8")
    assert "opaque string" in en_stability
    assert "canonical_state" in en_stability
    option_scoring = (ROOT / "docs" / "option-scoring.md").read_text(encoding="utf-8")
    assert "Порядок `options`" in option_scoring


def test_huggingface_doc_is_for_users_not_maintainers():
    text = (ROOT / "docs" / "huggingface.md").read_text(encoding="utf-8")
    assert "snapshot_download" in text
    assert "DECISION_PACK_REPO" in text
    assert "DECISION_FEATURE_DIM" in text
    assert "`transformers`-модель" in text or "not a `transformers` model" in text
    # публикация и токены — забота мейнтейнера, не пользователя
    assert "publish_hf" not in text
    assert "HF_TOKEN" not in text
    assert "huggingface-publishing" not in text
    readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    assert "docs/huggingface.md" in readme
    assert "decision-cascade-packs" in readme


def test_maintainer_docs_are_not_public():
    """Инструкции по публикации и релизу — вне публичного git (internal/)."""
    for name in ("release", "huggingface-publishing"):
        assert not (ROOT / "docs" / f"{name}.md").exists(), name
        assert not (ROOT / "docs" / "en" / f"{name}.md").exists(), name
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/release.md" not in readme
    assert "huggingface-publishing" not in readme


BADGES = (
    "actions/workflows/ci.yml/badge.svg",
    "img.shields.io/pypi/v/decision-cascade?logo=pypi",
    "img.shields.io/pypi/dm/decision-cascade",
    "actions/workflows/nightly.yml/badge.svg",
    "img.shields.io/pypi/pyversions/decision-cascade",
    "img.shields.io/pypi/l/decision-cascade",
    "img.shields.io/badge/Hugging%20Face-decision--cascade--packs-yellow",
    "coverage_gate",
)


def test_readme_has_badges_and_language_switch():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for badge in BADGES:
        assert badge in readme, f"нет бейджа {badge}"
    assert "README.ru.md" in readme


def test_readme_embeds_logo_with_absolute_url():
    """Логотип должен грузиться на GitHub и на PyPI, а файл — лежать в репозитории."""
    url = (
        "https://raw.githubusercontent.com/slavabars/decision-cascade/"
        "main/docs/assets/logo-animated.gif"
    )
    for name in ("README.md", "README.ru.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert url in text, f"в {name} нет абсолютной ссылки на логотип"
    assert (ROOT / "docs" / "assets" / "logo-animated.gif").is_file()


def test_russian_readme_is_parity():
    ru = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    assert "README.md" in ru, "русский README должен ссылаться на английский"
    assert "pip install decision-cascade" in ru
    assert "uvicorn api.server.main:app" in ru
    for badge in BADGES:
        assert badge in ru
    # те же числа, что и в английской таблице: расхождение — это ложь в одном из файлов
    for number in ("0.873", "0.855", "0.662", "0.542", "0.442", "0.312"):
        assert number in ru


def test_default_english_readme_is_complete():
    import src

    en = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"**Status: stable ({src.__version__}).**" in en
    assert "pip install decision-cascade" in en
    assert "uvicorn api.server.main:app" in en
    for badge in BADGES:
        assert badge in en
    for number in ("0.873", "0.855", "0.662", "0.542", "0.442", "0.312"):
        assert number in en


def test_quickstart_stays_near_the_top():
    """Установка не должна снова уехать за сотню строк позиционирования."""
    lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    head = "\n".join(lines[:150])
    assert "## Quick start (2 minutes)" in head
    assert "pip install decision-cascade" in head
    assert "curl -sS -X POST http://127.0.0.1:8000/decisions" in head
    # пример ответа в README — реальный вывод сервиса, а не выдумка
    assert '"schema_version": "1"' in head
    assert '"trained": false' in head


def test_readme_benchmark_table_matches_benchmarks_doc():
    readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    benchmarks = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    for number in ("0.873", "0.855", "0.662", "0.542", "0.442", "0.312"):
        assert number in readme
        assert number in benchmarks, f"{number} нет в docs/benchmarks.md"
    # синтетический домен не должен попадать в таблицу публичных наборов
    top = readme.split("## Бенчмарки: публичные наборы", 1)[1].split("## Что это", 1)[0]
    table = [line for line in top.splitlines() if line.startswith("|")]
    assert table, "верхняя таблица бенчмарков не найдена"
    assert not any("0.915" in line for line in table)
    assert any("AG News" in line for line in table)
    assert any("RouterBench" in line for line in table)


def test_readme_toc_anchors_exist():
    import re

    readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    toc = readme.split("<summary><b>Оглавление</b></summary>", 1)[1].split("</details>", 1)[0]
    anchors = set(re.findall(r"\]\(#([^)]+)\)", toc))
    assert anchors, "оглавление не содержит ссылок"

    def slug(heading: str) -> str:
        value = heading.strip().lower()
        value = re.sub(r"[^\w\s-]", "", value, flags=re.UNICODE)
        return value.replace(" ", "-")

    known = {
        slug(line[3:]) for line in readme.splitlines() if line.startswith("## ")
    }
    missing = sorted(anchor for anchor in anchors if anchor not in known)
    assert not missing, f"битые якоря в оглавлении: {missing}"


def test_env_example_documents_core_vars_and_has_no_secrets():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in (
        "DECISION_MODEL_ID",
        "DECISION_DEVICE",
        "DECISION_DTYPE",
        "DECISION_MAX_LENGTH",
        "DECISION_CHECKPOINT_DIR",
    ):
        assert f"{name}=" in text, f"нет {name} в .env.example"
    for secret in ("TOKEN", "PASSWORD", "SECRET", "API_KEY"):
        assert secret not in text.upper(), f"в .env.example похоже на секрет: {secret}"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert ".env.example" in readme


def test_info_config_is_documented():
    readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    assert "GET /info" in readme
    assert "блок `config`" in readme


def test_readme_embeds_game_demo_with_absolute_url():
    """GIF в README должен грузиться и на GitHub, и на PyPI.

    Относительный путь работает только на GitHub: страница PyPI рендерит README
    из индекса, и `demo.gif` там превращается в битую картинку.
    """
    readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    assert "## Демо: четыре игры" in readme
    english = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Demo: four games" in english
    for name in ("chess", "maze", "snake", "dino"):
        url = (
            "https://raw.githubusercontent.com/slavabars/decision-cascade/main/"
            f"examples/games/{name}/demo.gif"
        )
        assert url in readme
        assert url in english
    assert "examples/games/chess/README.md" in readme
    assert "examples/games/maze/README.md" in readme
    assert "examples/games/snake/README.md" in readme
    assert "examples/games/dino/README.md" in readme
    assert "examples/games/snake/README.en.md" in english
    assert "examples/games/dino/README.en.md" in english
    assert (ROOT / "examples" / "games" / "chess" / "demo.gif").is_file()
    assert (ROOT / "examples" / "games" / "maze" / "demo.gif").is_file()
    assert (ROOT / "examples" / "games" / "snake" / "demo.gif").is_file()
    assert (ROOT / "examples" / "games" / "dino" / "demo.gif").is_file()


def test_readme_links_are_absolute_for_pypi():
    """PyPI рендерит README из индекса: относительные ссылки там ведут в никуда.

    Проверяем и ссылки, и картинки: на странице PyPI `docs/x.md` превращается в
    404, а `demo.gif` — в битую картинку.
    """
    import re

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    relative_links = sorted(
        {
            target
            for target in re.findall(r"\]\(([^)]+)\)", stripped)
            if not target.startswith(("http://", "https://", "#", "mailto:"))
        }
    )
    assert not relative_links, f"на PyPI будут битыми: {relative_links}"
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", stripped)
    assert images, "в README не осталось картинок"
    for src in images:
        assert src.startswith("https://"), f"картинка с относительным путём: {src}"


ENGLISH_DOCS = (
    "stability",
    "deploy",
    "troubleshooting",
    "risk-aware-cascade",
    "conformal",
    "benchmarks",
    "comparison",
    "latency",
    "observability",
    "exploration",
    "huggingface",
    "tool-routing",
    "leaderboard",
    "email-triage",
    "sql-routing",
    "moderation",
)


def test_english_docs_exist_and_switch_language():
    """Английские версии ключевых доков не должны отставать от русских.

    Переключатель в обе стороны — часть контракта: читатель не должен искать
    английскую страницу по угадыванию пути.
    """
    for name in ENGLISH_DOCS:
        ru = ROOT / "docs" / f"{name}.md"
        en = ROOT / "docs" / "en" / f"{name}.md"
        assert ru.is_file(), f"нет русского оригинала {ru}"
        assert en.is_file(), f"нет английской версии {en}"
        assert f"[English](en/{name}.md)" in ru.read_text(encoding="utf-8")
        assert f"[Русский](../{name}.md)" in en.read_text(encoding="utf-8")


def test_english_docs_relative_links_resolve():
    """Ссылки внутри docs/en ведут на существующие файлы, а не в пустоту."""
    import re

    for path in (ROOT / "docs" / "en").glob("*.md"):
        text = path.read_text(encoding="utf-8")
        stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", stripped):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (path.parent / target).resolve()
            assert resolved.is_file(), f"{path.name}: битая ссылка {target}"


def test_english_readme_links_english_docs():
    en = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ENGLISH_DOCS:
        assert f"docs/en/{name}.md" in en, f"README.md не ссылается на docs/en/{name}.md"


GAMES = ("chess", "maze", "snake")


def test_games_readmes_have_english_parity():
    """У игр английская версия README с переключателем в обе стороны."""
    for name in GAMES:
        base = ROOT / "examples" / "games" / name
        ru = base / "README.md"
        en = base / "README.en.md"
        assert ru.is_file(), f"нет {ru}"
        assert en.is_file(), f"нет {en}"
        assert "[English](README.en.md)" in ru.read_text(encoding="utf-8")
        assert "[Русский](README.md)" in en.read_text(encoding="utf-8")
        # демо в обеих версиях — одна и та же запись
        assert "demo.gif" in ru.read_text(encoding="utf-8")
        assert "demo.gif" in en.read_text(encoding="utf-8")
        assert (base / "demo.gif").is_file()

    # главный README каждой локали ведёт на свою версию страниц игр
    ru_readme = (ROOT / "README.ru.md").read_text(encoding="utf-8")
    en_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in GAMES:
        assert f"examples/games/{name}/README.md" in ru_readme
        assert f"examples/games/{name}/README.en.md" in en_readme


def test_games_english_readme_relative_links_resolve():
    """Относительные ссылки в английских README игр ведут на существующие файлы."""
    for name in GAMES:
        path = ROOT / "examples" / "games" / name / "README.en.md"
        text = path.read_text(encoding="utf-8")
        stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", stripped):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (path.parent / target).resolve()
            assert resolved.is_file(), f"{path.name}: битая ссылка {target}"


def test_markdown_reference_definitions_stay_on_their_own_lines():
    """Склейка абзацев не должна склеивать ссылочные определения.

    Две ссылки вида `[1.2.0]: https://...` в одной строке — это одна рабочая
    ссылка и одна битая: markdown читает только первое определение.
    """
    for name in ("CHANGELOG.md", "README.md", "README.ru.md"):
        for number, line in enumerate((ROOT / name).read_text(encoding="utf-8").splitlines(), 1):
            definitions = re.findall(r"^\[[^\]]+\]:\s", line)
            assert len(definitions) <= 1, f"{name}:{number}: склеены ссылочные определения"
