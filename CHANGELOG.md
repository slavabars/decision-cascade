# Changelog

Все заметные изменения этого проекта. Формат основан на [Keep a Changelog](https://keepachangelog.com/ru/1.1.0/), версии — [Semantic Versioning](https://semver.org/lang/ru/).

## [Unreleased]

### Changed

- **Benefit/exploration: честный потолок IPS-веса и предупреждение при `0 < explore < 0.05`.** `docs/exploration.md` и `docs/en/exploration.md` объясняют, что ниже `0.05` потолок веса `20` срабатывает на всех исследовательских наблюдениях и систематически смещает `q`, поэтому рекомендуемый старт — `epsilon = 0.05`. `serve --dry-run`, `decision doctor` и лог старта предупреждают о таком режиме, не блокируя запуск; `explore_weight` отвергает `propensity > 1`, а `explore_calls` считает исследовательские вызовы и при `explore = 1.0`. `docs/stability.md` и `docs/en/stability.md` дополнены, `llms-full.txt` и `docs/llms.txt` пересобраны.

### Added

- **Игра «Динозавр».** `examples/games/dino/`: Chrome Dinosaur Game в браузере, голова `action` (`run` / `jump` / `duck`) и каскад с 40-кадровым симулятором. Максимальная скорость поднята до 25, восстановлена ночная тема. Датасет, обучение, `play_sim`, `play_browser`, `quickstart.sh`, `fetch_heads.sh` (проверка и скачивание обученных голов из релиза `dino-v1` с проверкой SHA-256) и запись `demo.gif` (`record.sh`, extra `dino` с Playwright); README на русском и английском, запись в галерее корневых README. Runtime-код сервиса и основные зависимости не меняются.
- **Игра «Змейка».** `examples/games/snake/`: классическая змейка на поле 10×10, голова `need_safe` и каскад с безопасным срезом по гамильтонову циклу; `quickstart.sh`, `fetch_heads.sh` (проверка и скачивание обученных голов из релиза `snake-v1` с проверкой SHA-256), настройка поля `--size WxH`, запись `demo.gif`; README на русском и английском, запись в галерее корневых README. Runtime-код сервиса и основные зависимости не меняются.

## [1.16.4] — 2026-12-12

### Added

- **Hugging Face Space.** Статичный лендинг `https://huggingface.co/spaces/slavabars/decision-cascade` с quick start, сравнением и ссылками; ссылки добавлены в оба README, `llms.txt`, `docs/index.md` и `pyproject.toml`.
- **Сравнение с Jev и открытыми движками.** `docs/comparison.md` и `docs/en/comparison.md`: хостед Jev против локального runtime, ближайшие открытые соседи (Laya, jevos, Kev, Nimble, OpenDecision), честные ограничения и ссылки на бенчмарки. Ссылки добавлены в оба README, `llms.txt`, `llms-full.txt` и `docs/index.md`.
- **Trust-файлы и участие.** `CONTRIBUTING.md` с локальным гейтом, стилем и приватным каналом для уязвимостей; `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1); ссылки в обоих README.
- **`tests/test_packaging.py`** фиксирует, что wheel не тянет training/dev-зависимости, а extras `[train]`/`[dev]` и `MANIFEST.in` не расходятся с `requirements.txt`.

### Changed

- **Упаковка: runtime отдельно от обучения и dev.** `requirements-runtime.txt` — единственный источник зависимостей wheel/sdist; `trl`, `accelerate`, `datasets`, `pandas`, `peft`, `scikit-learn`, `matplotlib`, `pytest`, `pytest-cov`, `pre-commit` и `ruff` вынесены в extras `[train]`/`[dev]`. `requirements.txt` остаётся полным окружением для bootstrap/deploy/CI. `pip install decision-cascade` больше не ставит обучающий стек.
- **Английский README по умолчанию и полный паритет.** `README.md` — полная английская версия (все разделы: architecture, positioning, configuration, API, evaluation, training, deploy, observability, security), `README.ru.md` — полная русская; переключатель языка в обе стороны. `test_readmes_have_equal_section_coverage` и `test_english_readme_toc_anchors_exist` не дают одной странице снова стать «урезанной».

## [1.16.3] — 2026-12-06

### Added

- **Docker-образ.** `Dockerfile` собирает сервис из git-тега на CPU: hash-энкодер по умолчанию, непривилегированный пользователь, healthcheck, без весов и тренировочных зависимостей. Workflow `docker.yml` публикует `slavabars/decision-cascade` по тегу (версия, `major.minor`, `latest`) и проверяет `/decisions` в запущенном контейнере. Документация — `docs/docker.md` и `docs/en/docker.md`.
- **Kaggle-датасет.** `scripts/build_kaggle_dataset.py` собирает агрегированные метрики (accuracy, Brier, ECE до и после обучения, reliability-диаграммы, латентность CPU) без исходных текстов; датасет `slavabars/decision-cascade-benchmarks` опубликован. Runtime-код и зависимости не меняются.

## [1.16.2] — 2026-12-06

### Fixed

- **Ownership-маркер для MCP Registry.** В README добавлен `mcp-name: io.github.slavabars/decision-cascade`: официальный реестр требует его в описании PyPI-пакета, иначе публикация `server.json` отклоняется. Поведение и зависимости не меняются.

## [1.16.1] — 2026-12-06

### Added

- **MCP-реестр и сайт.** `server.json` для official MCP Registry и workflow `publish-mcp.yml` (GitHub OIDC, без токенов и секретов); console script `decision-cascade`, чтобы `uvx decision-cascade mcp --stdio` работал из реестра. One-page сайт `https://dc.dcns.ru/` с GitHub-ссылками, `llms.txt`, `robots.txt` и sitemap; GitHub Pages с `llms.txt`/`llms-full.txt`; `CITATION.cff` и `codemeta.json` для научных индексов. Зависимости и runtime-код не меняются.

## [1.16.0] — 2026-12-05

### Added

- **Видео через ffmpeg (W5).** `src/media/video.py`: `ffprobe` читает длительность и размер кадра, `ffmpeg` отдаёт ровно `max_frames` PNG-кадров; вход — только через `DECISION_MEDIA_ROOT`, `bytes` или data-URI, временный файл `0600`, timeout и kill, stderr не уходит клиенту. `ClipVisionEncoder.encode_videos` кодирует кадры тем же бэкбоном (mean + max), `HashVisionEncoder` больше не хэширует сырые байты. Медиа добавлены в `POST /decisions`, Python/TS SDK и MCP `decide`. `DECISION_VIDEO=auto|on|off`, `DECISION_VIDEO_MAX_SECONDS`, `DECISION_VIDEO_TIMEOUT`; без ffmpeg сервис объявляет только изображения, `on` — ошибка старта, `doctor` показывает версию и статус. Ubuntu-установщик ставит ffmpeg, CentOS печатает инструкцию RPM Fusion, CI проверяет бинарник. Тесты — `tests/test_video.py`, `tests/test_video_model.py` (`-m model`).
- **Заглушки заменены реальным CLI (W6).** `decision eval report|calibration|latency|competitors` и `decision train heads|calibrate` запускают существующие `main(argv)` из `eval.*` и `training.recipe.*`, не дублируя парсеры; коды выхода и `--help` пробрасываются. `EXIT_NOT_IMPLEMENTED`, `_not_implemented` и подсказки «появится в W2» удалены; `tests/test_no_stubs.py` не даёт вернуть `NotImplementedError` в `src`/`api`. ONNX option-scoring явно вне scope 1.x: `ValueError` с объяснением и тест. Тесты — `tests/test_cli.py`, `tests/test_no_stubs.py`, `tests/test_onnx_export.py`.
- **Домен email-триаж.** `--specs email` в `train_heads`/`calibrate_temperature`/`eval.report`/`eval.competitors`: синтетический генератор писем с четырьмя вопросами (`priority`, `category`, `needs_reply`, `sentiment`) и обезличенными примерами, чтобы домен не был тривиальным keyword matching. На gpt2 n=800 test accuracy 0.925 (`priority` 0.794, `category` 0.976, `needs_reply` 1.000, `sentiment` 0.931); температура снижает ECE `priority` 0.185 → 0.085. Числа, команды и ограничения — `docs/email-triage.md`, тесты — `tests/test_email_domain.py`.
- **Домен SQL-маршрутизация.** `--specs sql` с вопросами `operation`/`complexity`/`needs_review`/`risk`; генератор SQL-шаблонов с `WHERE`/`LIMIT`, записями и `DELETE`. На gpt2 n=800 test accuracy 1.000 — ожидаемо, потому что операция и форма запроса есть в самом SQL; это проверка рецепта, а не обобщение на реальные логи. Числа и оговорки — `docs/sql-routing.md`, тесты — `tests/test_sql_domain.py`.
- **Домен модерация.** `--specs moderation` с вопросами `category`/`action`/`needs_review`/`severity`; генератор мягких шаблонных сообщений, 12% обезличенных. На gpt2 n=800 test accuracy 0.894 (`category` 0.916, `action` 0.940, `needs_review` 0.934, `severity` 0.785); температура снижает ECE `severity` 0.215 → 0.112. Это сигнал для маршрутизации, не замена правилам безопасности. Числа и ограничения — `docs/moderation.md`, тесты — `tests/test_moderation_domain.py`.

## [1.15.1] — 2026-12-04

### Added

- **Машинный контекст для ИИ-агентов.** `llms.txt` и собранный из английских доков `llms-full.txt` (что это, когда звать, MCP, SDK, ограничения), `docs/agent-integration.md` с англоязычным зеркалом и ссылки на них в обоих README; генератор `scripts/build_llms.py` и тест, который ломает CI на устаревшем файле. Зависимости, lock и код не меняются.

## [1.15.0] — 2026-12-03

### Added

- **Шифрование `state` в аудите at rest.** При `DECISION_DECISION_LOG_STATE=1` и `DECISION_DECISION_LOG_KEY_FILE` поле `state` пишется только как `state_enc` (AES-256-GCM, случайный nonce, AAD по `decision_id`), остальные поля журнала остаются читаемыми. `get`/`get_many` и фидбэк по `decision_id` расшифровывают прозрачно; неверный ключ или повреждённый шифротекст не ломают журнал. Ключевой файл — 32 байта в hex/base64 на строку, права без group/other; первая строка — текущий ключ, следующие — прежние для ротации. Без ключа `state` по-прежнему пишется открытым текстом с предупреждением при старте. Контракт — `docs/stability.md` §11. Тесты — `tests/test_audit_encryption.py`.
- **Публичный leaderboard бенчмарка.** `eval.competitors.leaderboard` собирает таблицу из реальных артефактов `eval.competitors.run` по манифесту `docs/leaderboard.json`: проверяет участника, набор, `n`, имя отчёта и sha256 файла, затем генерирует `docs/leaderboard.md` и `docs/en/leaderboard.md`. `--check` ломает CI на устаревшей таблице. В манифесте есть реальные `remote` (Clef-Flash, Laya) и self-hosted `baseline` (SmolLM2-135M, Qwen2.5-0.5B), которых нельзя выдавать за вендоров. Тесты — `tests/test_competitors_leaderboard.py`.
- **Подписанные паки.** `training.recipe.publish_hf` умеет подписывать `manifest.json` Ed25519 (`--sign-key`, `--generate-key`), а `src.packs_hub` проверяет подпись вместе с sha256 при загрузке, `install` и `verify`. Встроенный ключ проекта работает без настройки, дополнительные — через `DECISION_PACK_PUBKEY`/`DECISION_PACK_PUBKEY_FILE`; `DECISION_PACK_REQUIRE_SIGNATURE=1` запрещает неподписанные манифесты. Старые паки без подписи по-прежнему читаются. `decision pack verify` показывает `подпись ok (<key_id>)` или `без подписи`. Тесты — `tests/test_pack_signing.py`, `tests/test_packs_hub.py`, `tests/test_publish_hf.py`.
- **OpenTelemetry-трейсы.** `DECISION_OTEL=1` включает спаны HTTP-запроса, энкодера, голов, сэмплинга и внешнего вызова; экспорт — `console` или OTLP HTTP (`DECISION_OTEL_ENDPOINT`, extra `decision-cascade[otel]`), доля — `DECISION_OTEL_SAMPLE_RATIO`. В атрибутах только счётчики, типы, бэкенд, коды и `X-Request-ID`; `state`, изображения и тексты вопросов не пишутся. Без `DECISION_OTEL` всё остаётся no-op. Тесты — `tests/test_tracing.py`.
- **Async Python SDK и TypeScript SDK.** `AsyncDecisionClient` повторяет контракт `DecisionClient` на `httpx.AsyncClient` (те же `decisions`/`feedback`, `async with`, проверка схемы и распределений). `sdk/typescript/` — ESM-клиент с `index.d.ts`, `canonicalState`, `decisions`/`feedback` и `DecisionClientError`; без сборки и зависимостей, Node 18+. Тесты — `tests/test_sdk_async.py`, `tests/test_typescript_sdk.py` и `node --test`.

## [1.14.0] — 2026-12-03

### Added

- **SDK: каноническое состояние.** `api.sdk.client.canonical_state` сериализует `state`-словарь с `sort_keys` и компактными разделителями, `DecisionClient.decisions` принимает `str | Mapping`; строка по-прежнему уходит без изменений. Контракт «`state` — непрозрачная строка» и порядок `options`/`criteria` описаны в README и `docs/stability.md` §18. Тесты — `tests/test_service_sdk.py`, `tests/test_docs.py`.
- **Замер стратификации исследовательских эскалаций.** `eval.feedback.run --estimators stratified` считает пост-стратифицированную оценку `q` (эскалация/локально, доли страт из популяции). При рекомендованных 5% она не отличается от IPS, при `epsilon < 0.05` снимает смещение потолка веса ценой дисперсии; в сервис не включена, production-путь остаётся равномерным IPS. Числа и команда — `docs/exploration.md`. Тесты — `tests/test_feedback_sim.py`.

### Fixed

- **`decision feedback stats` не читает журнал целиком.** JSONL считается построчно, SQLite — потоковым чтением записей; оба учитывают ретенцию и пропускают битые записи, не поднимая весь журнал в память. Тесты — `tests/test_feedback_store.py`, `tests/test_feedback_sqlite.py`.
- **Архивы паков проверяются до распаковки.** `scripts/verify_archive.py` отклоняет абсолютные пути, `..`, symlink/hardlink/FIFO/device и превышение лимитов; nightly, nightly-gpu и publish-hf вызывают проверку перед `tar -xzf`. Тесты — `tests/test_archive_safety.py`, `tests/test_ci.py`.
- **Restore не принимает hardlinks и закрывает `.env`.** `restore_state` отклоняет архивы с hardlink-записями и ставит `600` на восстановленный `.env`; `backup_state` также кладёт `.env` в staging с `600`. Тесты — `tests/test_backup_safety.py`.
- **CLI не пропускает ANSI в имена паков и отчёты.** `decision pack list/verify/update/rollback/init`, `serve`, `doctor`, `batch` и `feedback` заменяют C0/C1/ESC на `?` в человекочитаемом выводе; JSON-вывод экранирует C1/DEL в `\uXXXX`, сохраняя кириллицу и значения после `json.loads`. Тесты — `tests/test_cli_security.py`.

## [1.13.0] — 2026-12-03

### Added

- **Таблица цен провайдеров.** `DECISION_PRICE_TABLE` (JSON-файл или inline JSON) задаёт цену внешней модели за вызов; `usage.cost_usd` показывает фактическую стоимость вызовов fallback в долларах, `policy.max_cost_usd` помечает превышение бюджета, `DECISION_MAX_COST_USD` ограничивает клиентский бюджет сверху. Локальный путь остаётся `cost_units=0`/`cost_usd=0`; benefit-каскад берёт цену из таблицы как `escalation_cost`, если `DECISION_CASCADE_ESCALATION_COST` не задан явно. Контракт — `docs/stability.md` §12–§13, тесты — `tests/test_pricing.py`.

- **Общий индекс голов для multi-worker.** `DECISION_HEADS_INDEX_DIR` разделяет между worker-процессами выбор чекпоинта: первый worker обходит паки, остальные читают атомарно записанный индекс с проверкой `mtime_ns`/`size` и `sha256` (опциональная сверка хэша на попадании). Запись идёт под `flock` с таймаутом, пути валидируются внутри `DECISION_CHECKPOINT_DIR`, каталог `0700`, файл `0600`; счётчики в `/info → heads_index`. Тесты — `tests/test_heads_index.py`.

- **ONNX-экспорт и замер int8.** `training.recipe.export_onnx` экспортирует linear-головы пака в ONNX (optional `onnx`); `eval.quantization` сравнивает float и dynamic-int8. На текущих головах int8 медленнее (p50 0.041 против 0.019 мс), поэтому в сервис не включён; методика — `docs/onnx.md`.

- **Асинхронные batch-задания.** `POST /decisions/batch/jobs` принимает до `DECISION_ASYNC_MAX_STATES` состояний и сразу отдаёт `job_id`; `GET /decisions/batch/jobs/{id}` показывает `queued`/`running`/`done`/`failed`, прогресс и результаты. Очередь в памяти, TTL, лимит заданий и пар `states × questions`; переполнение активной очереди — `429 JOB_QUEUE_FULL`; `state` в статус не попадает. Тесты — `tests/test_async_jobs.py`.

- **Локальная консоль `GET /console`.** HTML-форма с `state` и одним вопросом отправляет запрос в `/decisions` и показывает JSON; без CDN и внешних ресурсов, работает офлайн. Тесты — `tests/test_console.py`.

### Fixed

- **`/v1/feedback` больше не раздувается.** Риск-каскад держит не более 256 уникальных вопросов (`422 FEEDBACK_LIMIT_EXCEEDED`), а few-shot модель переобучается не на каждом запросе, а после `DECISION_RISK_FEW_SHOT_N` новых примеров. Тесты — `tests/test_risk_cascade.py`.
- **Async-задания не эхо-ят серверные поля `usage`.** `/decisions/batch/jobs` отдаёт `usage` бэкенда без `cost_usd`/`route`/`latency_ms`/`abstained`/`abstentions`, включая `usage.fallback`: внешний SystemOne — недоверенный источник, и чужой `cost_usd` не должен выглядеть как реальный счёт. Тесты — `tests/test_async_jobs.py`.

- **Slack-пример проверяет подпись.** `examples/integrations/slack_app.py` с `--serve` требует `SLACK_SIGNING_SECRET` и проверяет `X-Slack-Signature`/timestamp; демо без `--serve` остаётся офлайн. Тесты — `tests/test_slack_security.py`.

## [1.12.0] — 2026-12-02

### Added

- **Tool-routing пак и синтетический замер.** `python -m training.recipe.tool_routing` собирает пак выбора инструмента (linear или option_scoring, по умолчанию linear) из JSONL `state` + `tools` + `correct`, с гейтом «лучше chance»; `--choice-head linear|option_scoring`, по умолчанию linear. `python -m eval.tool_routing.run` измеряет accuracy, p50/p95 и `cost_units=0` на синтетическом наборе; методика и ограничения — `docs/tool-routing.md`. Тесты — `tests/test_tool_routing.py`.

- **Динамические option-scoring наборы.** При `DECISION_CHOICE_HEAD=option_scoring` сервис ищет пак по шаблону choice-вопроса без `options` (у `score` `levels` остаются частью шаблона: ширина `ScoreHead` зависит от их числа), строит эмбеддинги новых вариантов на лету и переиспользует обученные `state_proj`/`option_proj`; переобучение не требуется. `usage.route="option_scoring"`. Тесты — `tests/test_option_scoring_dynamic.py`.

- **MCP stdio.** `decision mcp --stdio` поднимает локальный MCP-сервер для агентов: инструменты `decide`, `feedback`, `capabilities`, `calibrate`; JSON-RPC 2.0 поверх stdin/stdout, логи — в stderr. `decision mcp --http` — opt-in HTTP только на loopback: Host/Origin allowlist, `DECISION_MCP_TOKEN`, лимит тела, без файловых инструментов. Исходящие HTTP-вызовы только при `DECISION_BACKEND=http|cascade`. Тесты — `tests/test_mcp_stdio.py`, `tests/test_mcp_security.py`.

### Security

- **Аудит W4.** MCP stdio/HTTP, dynamic option-scoring, tool-routing пак проверены на утечки `state`, path traversal, DNS rebinding, token/body limits и DoS: 0 CRITICAL/HIGH/MEDIUM. Закрыты LOW: stdio не падает на глубоком JSON, HTTP выполняет бэкенд в threadpool, браузерный `Origin` без `DECISION_MCP_TOKEN` отклоняется, `calibrate` уважает `DECISION_STATS_TOKEN`, `DECISION_MCP_MAX_BYTES` валидируется. Тесты — `tests/test_mcp_security.py`, `tests/test_mcp_stdio.py`.

## [1.11.0] — 2026-12-01

### Added

- **Дрейф-монитор в `/v1/stats`.** Секция `calibration.drift`: по вопросам паков — `examples`, `accuracy`, `ece` и флаг `drift` (ECE выше `DECISION_DRIFT_ECE`, по умолчанию 0.15, при не менее `DECISION_DRIFT_MIN_EXAMPLES`, по умолчанию 20, примерах); вопросы вне паков — только агрегат без имён. `state` и тексты примеров не возвращаются. Тесты — `tests/test_drift_monitor.py`.

- **`explain=true` в `/decisions`.** Опционально возвращает объяснение по каждому вопросу: вероятности вариантов, до 5 ближайших размеченных примеров пака (`question`, `correct`, `distance`) и калибровку (`ece`, `temperature`, `threshold`). Тексты примеров, `state` и пути не отдаются; у внешнего и каскадного бэкенда объяснений нет. SDK: `DecisionClient.decisions(..., explain=True)`. Тесты — `tests/test_explain_privacy.py`.

- **Статус калибровки в `/v1/stats`.** По каждому вопросу из пака видны число накопленных примеров фидбэка, ECE, вердикт гейта и признак переобучения few-shot модели; `retraining_threshold` берётся из каскада (`null`, если выключено), вопросы вне паков показаны только агрегатом `unpacked` без имён. Без `state`, примеров и путей. Тесты — `tests/test_auto_calibration.py`.

- **Роутер вопросов.** `DECISION_QUESTION_ROUTER=off|exact|embedding` переносит парафраз имени на известный вопрос из загруженного пака; `DECISION_QUESTION_ROUTER_THRESHOLD` задаёт порог косинуса для embedding. Ответы остаются под исходными именами, `usage.route="transferred"` и `usage.transferred` показывают перенос; ниже порога вопрос не подменяется. Тесты — `tests/test_question_router.py`.

- **`GET /v1/questions`.** Каталог вопросов из загруженных паков: имя, тип, подпись, имена паков, число примеров, ECE на val/test и вердикт гейта (`ok`/`rejected`/`unknown`). Не отдаёт `state`, примеры и пути к чекпоинтам. Тесты — `tests/test_question_catalog.py`.

- **`decision pack init`.** Собирает пак голов из JSONL с `state` и метками одного вопроса (`{"state": ..., "labels": {"refund": 1}}`): спецификация Noul/Choice/Score, train/holdout, гейт «не навреди» против случайной инициализации и temperature scaling. При провале гейта каталог не создаётся; `--dry-run` показывает отчёт без записи. На 10–20 примерах температура часто остаётся 1.0 — это фиксируется в `temperature.json`/`metadata.json`. Тесты — `tests/test_pack_builder.py`.

### Security

- **Аудит W3.** `/v1/questions`, роутер вопросов, `explain`, `calibration.drift` и `pack init` проверены на утечки `state`/PII/путей, path traversal и усиление нагрузки: 0 CRITICAL/HIGH. `explain` отдаёт только метки, расстояния и калибровку; `state` и тексты примеров остаются на сервере. Приняты два LOW: первый `explain` кодирует до 500 примеров пака (opt-in, кэш 16), а `dataset.jsonl` со `state` лежит в каталоге пака и не публикуется в HF. Тесты — `tests/test_explain_privacy.py`, `tests/test_drift_monitor.py`, `tests/test_logging_privacy.py`.

## [1.10.0] — 2026-12-01

### Added

- **CLI `decision`.** Пакет ставит точку входа `decision` (`api.cli:main`): `decision serve` запускает API, `decision serve --dry-run` проверяет `DECISION_*`, энкодер, устройство, каталог паков и журнал, не загружая модель и не обращаясь в сеть. `decision doctor` проверяет Python, torch/transformers, устройство, паки и хэши кэша, права на журнал, медиа-корень, порт и прокси: `FAIL` печатается с подсказкой, `--json` скрывает секреты. Команды `eval`, `train` и `batch` зарегистрированы и возвращают понятную заглушку с кодом `3` до своей волны. Тесты — `tests/test_cli.py`, `tests/test_doctor.py`.

- **Менеджер паков `decision pack`.** `install owner/name@rev` скачивает ревизию, сверяет sha256 и делает её текущей; `verify` проверяет локальный кэш без сети; `list` показывает ревизии и текущую; `update` перекачивает плавающую ветку `main` и отказывается перезаписывать закреплённый тег; `rollback` переключает указатель на предыдущую ревизию и печатает `DECISION_PACK_REPO`. Кэш по-прежнему задаётся `DECISION_PACK_CACHE`, `--cache` переопределяет каталог. Тесты — `tests/test_pack_manager.py`.

- **SQLite-журнал обратной связи.** `DECISION_FEEDBACK_BACKEND=sqlite` переключает журнал с JSONL на SQLite: WAL, `busy_timeout`, дедуп одинаковых событий и ретенция по лимиту; JSONL остаётся дефолтом, старый файл автоматически не мигрирует. `decision feedback stats` показывает число событий и разбивку по `risk`/`benefit` для обоих бэкендов. Тесты — `tests/test_feedback_sqlite.py`.

- **Batch CLI `decision batch`.** `--in/--out`, `--shard I/N`, `--resume`, общий `--questions` и прогресс: строки JSONL прогоняются через запущенный сервис, ошибка одной строки не останавливает остальные, недописанный хвост выхода отрезается при resume, а уже обработанные `id` пропускаются. Тесты — `tests/test_batch_cli.py`.

- **Hardening systemd и supply chain.** Юнит получил `NoNewPrivileges`, `PrivateTmp`, `ProtectSystem=strict`, `ProtectHome` под путь установки, `CapabilityBoundingSet=`, `ReadWritePaths` только для `data/` и `.cache/`, `checkpoints/` только на чтение, `MemoryMax=4G`; сервис больше не запускается под `root`. CI и deploy ставят точные версии из `uv.lock` (`uv export --locked`), GitHub Actions запинены по SHA, `bootstrap-user.sh` ставит Python через uv и проверяет sha256 архива `gh`. Тесты — `tests/test_systemd_unit.py`.

## [1.9.0] — 2026-11-29

### Added

- **Карточка HF: теги для поиска и `--update-card`.** В карточку добавлены `model-routing`, `llm-routing`, `model-cascade`, `local-first`, `cost-efficient-inference`, `uncertainty-estimation`, `conformal-prediction`, `systemone`; `publish_hf.py --update-card` обновляет только `README.md` на `main`, не трогая паки и ревизию `v1.5.0`.

- **Сравнение conformal-методов.** `python -m eval.conformal.compare` обучает головы и риск-модель один раз и строит сертификаты тремя валидными схемами: fixed-sequence (продукт), Бонферрони по фиксированной сетке и split-half. На публичном наборе при `limit 32000` fixed-sequence даёт покрытие 0.650 при `alpha=0.05`, Бонферрони и split-half — 0; при `alpha=0.1` — 0.825, 0.797 и 0. Тесты — `tests/test_conformal_methods.py`, методика — `docs/conformal.md`.

- **Фидбэк по `decision_id`.** `POST /v1/feedback` принимает `items` (`decision_id`, `correct`, опциональный `question`) вместо полного примера; сервер берёт решение из аудит-журнала. Неизвестный id — 404, истёкший — 410, несколько вопросов без `question` — 422. `idempotency_key` на 24 часа (не более 256 записей) предотвращает повторное добавление примеров; другой payload с тем же ключом — `409 IDEMPOTENCY_CONFLICT`. Тесты — `tests/test_feedback_idempotency.py`, контракт — `docs/stability.md` §15.

- **`GET /v1/stats`.** Агрегаты процесса: решения, отказы, эскалации, маршруты, покрытие фидбэком, LRU-кэш голов и число паков. Пользовательские строки и `state` не отдаются; счётчики обнуляются при рестарте. `DECISION_STATS_TOKEN` включает `Authorization: Bearer`. Тесты — `tests/test_stats_cardinality.py`, контракт — `docs/stability.md` §14.

- **`usage.route/cost_units/latency_ms`.** Ответы решений показывают фактический путь (`local`/`fallback`/`mixed`), суммарную стоимость эскалаций в абстрактных единицах и измеренную задержку бэкенда. `cost_units` — не доллары; для локального пути 0. Тесты — `tests/test_usage_route_cost.py`, контракт — `docs/stability.md` §13.

- **`policy` и `abstain` на запрос.** `POST /decisions`, `/decisions/batch` и `/v1/systemone` принимают `policy` (`off`/`abstain`/`risk`/`conformal`) с `risk_budget`, `max_cost_units`, `latency_ms`. `abstain` помечает низкую уверенность (`DECISION_ABSTAIN_CONFIDENCE`), `risk`/`conformal` используют risk-модель/сертификат; ответ сохраняет `DecisionResult`, а `usage.abstained`/`usage.abstentions` показывают, что проверить. Серверные пределы — `DECISION_MAX_RISK_BUDGET`/`_COST_UNITS`/`_LATENCY_MS`; превышение — `422 POLICY_LIMIT_EXCEEDED`, неподдерживаемый режим — `409 POLICY_UNSUPPORTED`. Тесты — `tests/test_abstain.py`, контракт — `docs/stability.md` §12.

- **Аудит-журнал решений.** `DECISION_DECISION_LOG` включает JSONL `decision_id -> решение`; `DECISION_DECISION_LOG_STATE=1` добавляет `state` (по умолчанию не пишется), `DECISION_DECISION_LOG_TTL_HOURS` и `DECISION_DECISION_LOG_MAX_EVENTS` ограничивают объём, файл создаётся с правами `600`. `DELETE /v1/decisions/{decision_id}` удаляет запись. Тесты — `tests/test_audit_privacy.py`, контракт — `docs/stability.md` §11.

- **`decision_id` в ответах решений.** `/decisions` и `/decisions/batch` возвращают непрозрачный `dec_<uuid4.hex>` (`decision_ids` в порядке `results`), `/v1/systemone` — заголовок `X-Decision-Id`. Поле аддитивное, `schema_version` остаётся `1`; `state` в идентификатор не попадает. Тесты — `tests/test_decision_ids.py`, контракт — `docs/stability.md` §10.

### Security

- **Vision больше не читает произвольные файлы.** При `DECISION_VISION_MODEL_ID` переменная `DECISION_MEDIA_ROOT` обязательна: без allow-list сервис не стартует. Без корня допустимы только `bytes` и `data:`-URI; с корнем отклоняются symlink, не-regular файлы (FIFO/устройства) и файлы больше `DECISION_MEDIA_MAX_BYTES`; число пикселей ограничено `DECISION_MEDIA_MAX_PIXELS` (проверяется до `load()`, чтобы не декодировать bomb). Ошибки медиа маппятся в `422 MEDIA_INVALID`, а не 500. Закрывает H1 из аудита; тесты — `tests/test_media_security.py`, `tests/test_vision.py`.
- **Кэш голов ограничен, метки не растут от запросов.** `DecisionService` держит `_heads_cache` как LRU (`DECISION_HEADS_CACHE_SIZE`, по умолчанию 64), а Prometheus схлопывает неизвестные вопросы в `__other__`, 404 — в `__unmatched__`, неизвестные HTTP-методы — в `OTHER`. Закрывает H2; тесты — `tests/test_metrics_cardinality.py`.
- **Верхние границы запроса.** `state`, `instructions`, число вопросов, опции/уровни/критерии, число медиа и тело запроса ограничены (`DECISION_MAX_*`); дефолты не сужают прежний контракт (`255` опций, `1024` символа на опцию, `256` вопросов). Pydantic возвращает `REQUEST_INVALID`, middleware — `REQUEST_TOO_LARGE`. Тесты — `tests/test_api_limits.py`.
- **Ответ внешнего SystemOne валидируется.** `answer_to_result` проверяет диапазоны, конечность, типы и `score` в пределах `legend`; негодный ответ превращается в `502 BACKEND_UNAVAILABLE`, а не в `noul=5`/`NaN`/`choice=42`/`score=-1`. Тесты — `tests/test_external_validation.py`.
- **Бэкап и restore безопаснее.** Архив с `.env` создаётся с `umask 077` и правами `600`, каталог — `700`; restore проверяет членов архива, распаковывает в staging и копирует только allowlist, отклоняя `..`, абсолютные пути и symlink. Тесты — `tests/test_backup_safety.py`.
- **Паки не выходят за кэш.** `parse_source` валидирует `owner/name` и `revision`, `verify_manifest` — имена файлов и sha256, `resolve` держит target внутри кэша. Тесты — `tests/test_packs_hub.py`.
- **`media_kwargs` валидируется.** `max_frames` — int `1..64`, `media_weight` — finite `0..1`, неизвестные ключи запрещены. Тесты — `tests/test_api_limits.py`.

## [1.8.0] — 2026-11-20

### Added

- **Обратная связь переживает рестарт.** `DECISION_FEEDBACK_PATH` включает журнал фидбэка: JSONL, по строке на событие, с версией схемы и типом (`risk` — размеченное решение для few-shot, `benefit` — исход ответа внешней модели). Раньше `POST /v1/feedback` отчитывался «принято», а после перезапуска сервис снова опирался на срез, снятый при развёртывании: копилка few-shot примеров и счётчики `q` жили только в памяти процесса. Теперь при старте примеры поднимаются, и если для вопроса уже набран `DECISION_RISK_FEW_SHOT_N`, few-shot модель переобучается сразу; `q` восстанавливается из накопленных наблюдений. Журнал дописывается, при переполнении старые события вытесняются (10 000 событий; 1 000 примеров на вопрос), файл переписывается атомарно через `tmp` + `os.replace`, битые строки и строки чужой версии пропускаются с предупреждением в лог. Журнал отпечатков выданных решений не сохраняется: фидбэк по эскалациям действует в пределах жизни процесса. Видно в `GET /info → engine`: `feedback_path` и `feedback_restored`. Контракт — `docs/stability.md` §7–§8, тесты — `tests/test_feedback_store.py`.
- **Исследовательские эскалации и IPS-оценка `q`.** `DECISION_CASCADE_EXPLORE` (0…1, по умолчанию 0) отправляет наружу долю решений, которые политика оставила бы локально: без этого `q` оценивается только по эскалациям, то есть по трудным случаям, и смещение замыкается в цикл «ниже `q` → меньше эскалаций → труднее выборка». Наблюдения взвешиваются по вероятности эскалации (`1` для политики, `1 / epsilon` с потолком 20 для исследования), вероятность пишется в журнал `DECISION_FEEDBACK_PATH` и переживает рестарт. Симуляция `python -m eval.feedback.run` на двух знаках корреляции: без исследования смещение −21 п.п. и +4 п.п., случайная подвыборка без весов оставляет −18 п.п., IPS при 5% даёт −0.0003 и +0.0021 и снижает regret с 0.068 до 0.017. Методика и числа — `docs/exploration.md`, тесты — `tests/test_feedback_sim.py`.
- **Паки весов на Hugging Face.** `training/recipe/publish_hf.py` собирает из каталога паков манифест (`schema_version`, версия, commit, sha256 каждого файла, тестовые метрики) и карточку репозитория, проверяет схему и лицензии, а затем публикует [`slavabars/decision-cascade-packs`](https://huggingface.co/slavabars/decision-cascade-packs). Пак — это головы, `metadata.json` и отчёт калибровки (~66 КБ), без весов энкодера и без датасетов; карточка прямо говорит, что это не `transformers`-модель. `--check` и `--dry-run` работают офлайн, `--publish` требует `HF_TOKEN` и не перезаписывает существующую ревизию (сверка по sha256), `--verify` проверяет опубликованное. Workflow `publish-hf.yml` запускается вручную, скачивает архив весов из GitHub Release и пишет на Хаб только при `vars.HF_PUBLISH_ENABLED == 'true'` и заданном токене. Паки `chess`, `maze`, `ru-rubert-tiny2` исключены; AG News и RouterBench в карточке помечены как датасеты с неопределёнными условиями. Методика — `docs/huggingface.md`, тесты — `tests/test_publish_hf.py`.
- **Паки с Хаба по `DECISION_PACK_REPO` (beta).** `owner/name[@revision]` скачивает паки в кэш `DECISION_PACK_CACHE` (по умолчанию `~/.cache/decision-cascade/packs`), проверяет `manifest.json` и sha256 каждого файла, а при битом кэше перекачивает его. Сеть нужна только при промахе кэша; ошибка загрузки — ошибка старта, а не тихий откат на случайные головы. Переменная взаимоисключающая с `DECISION_CHECKPOINT_DIR`.

### Changed

- `DECISION_CHECKPOINT_DIR` теперь может указывать прямо на каталог пака (`metadata.json` + `heads.pt` в корне), а не только на родителя паков: так пак, скачанный с Hugging Face, работает без обходных путей.
- Пак выбирается не только по подписи вопросов и `feature_dim`, но и по энкодеру из `metadata.json`: при совпадении подписи и размерности сервис сверяет `encoder` с id загруженного энкодера (алиасы `gpt2` и `openai-community/gpt2` считаются одной моделью). Раньше `public-distilgpt2` мог выиграть у `public-gpt2` по сортировке и отдать головы чужого энкодера.

### Fixed

- **Conformal-гарантия считалась неверно: выбор порога не учитывал multiplicity.** Прежний сертификат перебирал все наблюдаемые пороги на одной калибровке и брал самый широкий, где верхняя граница Клоппера–Пирсона уложилась в `alpha`. Каждая граница по отдельности верна, но максимум по множеству порогов — это post-selection inference: вероятность ложной сертификации растёт с числом кандидатов. Синтетическая проверка (`alpha=0.05`, `delta=0.1`, `min_coverage=0.3`, 1000 примеров, истинный риск 5.01%, 1000 испытаний) давала 26.6% ложных сертификаций против номинальных 10%. Теперь порог выбирается fixed-sequence тестом по фиксированной сетке (Learn then Test, arXiv:2110.01052): кандидаты идут от узкого к широкому, первый провал останавливает перебор, `delta` по-прежнему делится между вопросами. Тот же синтетический нуль даёт 8.2% (тест `tests/test_conformal.py::test_selection_error_rate_stays_within_delta`), то есть гарантия снова выполняется. Старые сертификаты (`method = "split_conformal_clopper_pearson"`) при чтении отклоняются с требованием пересчёта. Числа мягкого режима почти не изменились (покрытие 0.913, риск 0.0698, тест 0.916/0.0782). Строгий `alpha=0.05` требует вдвое больше калибровки: на 2400 решениях (limit 16000) он отказывает, на 4800 (limit 32000) даёт покрытие 0.650 при риске 0.0244 и верхней границе 0.0470, на тесте — 0.635/0.0290; прежние 0.547/0.0175 отозваны.

## [1.7.0] — 2026-11-14

### Added

- **Conformal-каскад: selective prediction с гарантией доли ошибок.** `DECISION_CASCADE_POLICY=conformal` берёт порог на `P(ошибка)` из сертификата `conformal.json`, посчитанного на отложенной калибровке: split-conformal плюс точная верхняя граница Клоппера–Пирсона. С вероятностью `1 − delta` доля ошибок среди локально принятых решений не выше `alpha`, причём по каждому вопросу одновременно — уровень `delta` делится между вопросами по Бонферрони, потому что решения разных вопросов на одном состоянии коррелированы. Если данных не хватает, сертификат честно отдаёт покрытие 0, а не выдумывает порог. Контракт — `docs/stability.md` §9, методика и числа — `docs/conformal.md`.
- `python -m eval.conformal.run`: CLI сертификата. Делит val на риск-модель и калибровку, пишет `conformal.json` и `metrics.json`, проверяет порог на отложенном тесте. На публичном наборе с gpt2 (`alpha=0.1`, `delta=0.1`) покрытие 0.915 при риске 0.0711 и верхней границе 0.0999; на тесте — 0.918 и 0.0785. Строгий `alpha=0.05` даёт покрытие 0.547 и риск 0.0175 (тест: 0.534 и 0.0226 против 0.0413 у уверенности).
- Гейт «не навреди» на отложенном тесте: покрытие не ниже `min_coverage`, риск не выше `alpha` с допуском и не хуже ранжирования по уверенности при том же покрытии. При отказе каскад фолбэчит на `DECISION_CASCADE_THRESHOLD`, `usage.reason = "conformal_gate"`, причина видна в `GET /info → engine.conformal_gate_worse`.
- `GET /info → engine` при conformal-каскаде отдаёт `policy`, `conformal_alpha`, `conformal_delta`, `conformal_threshold`, `conformal_coverage`, `conformal_risk`, `conformal_upper_bound`, `conformal_calibration_n`, `conformal_gate`, `conformal_gate_worse` и `conformal_test` со срезом гейта и по-вопросными числами.
- `DECISION_CONFORMAL_PATH` в `.env.example`, таблице переменных README и troubleshooting; английские `docs/en/conformal.md` и §9 в `docs/en/stability.md`.
- Строка conformal в `docs/benchmarks.md` и тест контракта `tests/test_conformal_contract.py`; статистика границы и файла — `tests/test_conformal.py`.

### Changed

- Приоритет политик зафиксирован: benefit > conformal > risk-бюджет. `DECISION_CASCADE_POLICY=conformal` важнее `DECISION_CASCADE_RISK_BUDGET`, но уступает benefit.
- `409 FEEDBACK_UNSUPPORTED` объясняет, что conformal-каскад с фиксированным сертификатом обратную связь не принимает.
- `GET /info` conformal-каскада не смешивает risk-ключи (`risk_budget`, `risk_gate`) с conformal-параметрами.

### Fixed

- Подбор conformal-порога считается по кумулятивным счётчикам по вопросам, а не пересчитывает группы на каждом кандидате: на 10k решений это O(n), а не O(n²).

### Compatibility

- Ломающих изменений нет: `schema_version` остаётся `"1"`, смысл существующих переменных и формат паков прежние. Conformal-политика — новый режим; без `DECISION_CASCADE_POLICY=conformal` поведение сервиса не меняется.

## [1.6.0] — 2026-11-12

### Added

- **Benefit-каскад стабилен с 1.6.** `DECISION_CASCADE_POLICY=benefit` переведён из beta в stable: зафиксирован контракт `docs/stability.md` §8 — переменные окружения, ключи `GET /info -> engine`, `usage.reason = "benefit"`, обратная связь по `q` и приоритет над risk-бюджетом. Поведение политики не менялось, обещание теперь проверяется `tests/test_benefit_contract.py`.
- `GET /info -> engine` при benefit-каскаде отдаёт `policy`, `remote_accuracy`, `remote_accuracy_default`, `escalation_cost`, `error_cost`, `feedback_shrinkage`, `benefit_threshold`, `benefit_thresholds` и `benefit_feedback` — видно, с каким `q` и ценами работает каскад и сколько фидбэка накоплено.
- Валидация `DECISION_CASCADE_REMOTE_ACCURACY_BOUND`: допустимы только `point` и `lower`, остальное — ошибка старта.
- Английский §8 в `docs/en/stability.md`, строки про ошибки политики и границы `q` в `docs/troubleshooting.md` и `docs/en/troubleshooting.md`, переменные benefit в `.env.example`.

### Changed

- README описывает `/info` benefit-каскада, приоритет над risk-бюджетом и ссылку на контракт.
- `409 FEEDBACK_UNSUPPORTED` объясняет оба режима обратной связи — benefit и few-shot risk, а не только risk.

### Fixed

- **Неизвестная `DECISION_CASCADE_POLICY` больше не откатывается молча на порог уверенности.** Опечатка в политике — ошибка старта с перечнем допустимых значений, как и недопустимая граница `q`.

### Compatibility

- Ломающих изменений нет: `schema_version` остаётся `"1"`, смысл переменных и формат паков прежние. Benefit-политика важнее risk-бюджета и раньше — теперь это закреплено тестом и документацией.

## [1.5.0] — 2026-11-12

### Added

- **Python 3.12 и 3.13 в CI.** Тестовая матрица гоняет 3.11, 3.12 и 3.13; классификаторы пакета перечисляют все три версии. Линт, аудит зависимостей и сборка wheel остаются однократными на минимальной версии — матрица проверяет именно совместимость.
- **Английские версии ключевых доков** в `docs/en/`: `stability.md`, `deploy.md`, `troubleshooting.md` и `risk-aware-cascade.md`. У каждой страницы есть переключатель языка в обе стороны, `README.en.md` ссылается на английские версии. В `risk-aware-cascade.md` переведены контракт, референсные числа и выводы, а полный журнал замеров остаётся в русском оригинале.

### Changed

- В README указано, что CI проверяет 3.11–3.13, а не только 3.11.
- Ночной регресс по-прежнему идёт на 3.11: он не зависит от версии Python, матрицу держит CI.

### Compatibility

- Ломающих изменений нет: `schema_version` остаётся `"1"`, переменные, формат паков и зависимости прежние. Python 3.12 и 3.13 теперь проверяются, а не просто разрешены в `requires-python`.

## [1.4.0] — 2026-11-11

### Added

- **Игровые примеры: шахматы и лабиринт.** `examples/games/chess` — движок предлагает три хода, обученная голова решает, когда нужен глубокий просчёт: 19% эскалаций закрывают половину разрыва до «всегда глубоко» при 38% его цены. `examples/games/maze` — своя аркада в духе Pac-Man с точками, призраками и бонусом по времени: голова предсказывает, что жадный шаг закончится потерей жизни, и каскад собирает 94% очков осторожной политики при 33% эскалаций. У обеих игр есть запись в GIF, генератор данных и метрики.
- **Необязательный extra `games`** (`python-chess`) для шахматного примера: основная установка не потяжелела.
- `--specs chess` в `train_heads` и `calibrate_temperature`, вопросы в `eval/datasets/chess.py`.
- Блок `config` в `GET /info`: применённые энкодер, устройство, dtype, обрезка, батч и каталог паков.

### Changed

- README начинается с демо: две гифки и одно число под каждой, дальше быстрый старт и бенчмарки.
- Документация переписана по правилу «абзац одной строкой» (README, `docs/`, CHANGELOG, README примеров) — как и описания релизов.

### Fixed

- **Ссылки в README на странице PyPI вели в никуда.** Относительные пути (`docs/...`, `LICENSE`, `pyproject.toml`, `README.en.md`) на PyPI превращаются в 404, а картинки — в битые. Все внутренние ссылки стали абсолютными, тест не даст вернуть относительные.
- Устаревшие ссылки на релиз `v0.2.0` в разделе паков весов (сейчас `v1.4.0`).
- systemd-юнит читает `.env` (`EnvironmentFile=-<project>/.env`).

### Compatibility

- Ломающих изменений нет: `schema_version` остаётся `"1"`, переменные и формат паков прежние, `games` — необязательная зависимость.

## [1.3.0] — 2026-11-11

### Added

- **Быстрый старт в начале README**: `pip install` → `uvicorn` → `curl` с реальным ответом сервиса. Установка больше не начинается на 123-й строке.
- **Таблица публичных бенчмарков наверху README** (AG News и RouterBench против Clef-Flash и Laya) и оглавление. Синтетический домен `support` в верхнюю таблицу не входит — только в `docs/benchmarks.md`.
- **Бейджи**: CI, версия PyPI, поддерживаемые версии Python, лицензия и гейт покрытия (не статический «94%», который гниёт, а обещание `>=90%` из `pyproject.toml`).
- **`README.en.md`** — английская версия для читателей, которым русский README недоступен: позиционирование, quickstart, бенчмарки, SDK, обучение, деплой.
- **`.env.example`** — production-набор `DECISION_*` с комментариями и минимальный набор из пяти переменных в README.
- `GET /info` отдаёт блок `config`: применённые энкодер, устройство, dtype, обрезку, батч, каталог паков, политику untrained и голову выбора (после разбора окружения, а не сырые значения).

### Fixed

- **systemd-юнит не читал `.env`**, хотя `docs/deploy.md` называет его носителем `DECISION_*`: на сервере конфигурация из `.env` молча игнорировалась. Добавлен `EnvironmentFile=-<project>/.env` (файл необязателен — без него сервис работает на дефолтах).
- Устаревшие ссылки на релиз `v0.2.0` в разделе паков весов (сейчас `v1.3.0`, семь паков, включая `routerbench-gpt2`).

### Compatibility

- Ломающих изменений нет: `schema_version` остаётся `"1"`, блок `config` в `/info` аддитивен (клиенты, которые его не читают, работают как раньше), новых зависимостей и переменных окружения нет.
- Юнит теперь читает `.env`: если файл существовал и раньше игнорировался, сервис начнёт применять значения из него. Это и есть исправление, но при апгрейде стоит сверить содержимое `.env` с тем, что вы ожидали (`GET /info → config`).

## [1.2.0] — 2026-11-10

### Added

- **Авто-перекалибровка после дообучения.** `python -m training.feedback.run` сам подбирает температуру на отдельном срезе обратной связи (`--calibration`, по умолчанию 10%) с гейтом «ECE не хуже, Brier не хуже»; температуры и метрики до/после лежат в `metadata.json -> feedback.calibration`. `--no-recalibrate` отключает. Раньше это был ручной шаг, который забывался, и `confidence` переставала быть вероятностью.
- **Русскоязычный набор** `eval.datasets.ru_sentiment` (`MonoHime/ru_sentiment_dataset`, ревизия закреплена): вопросы `sentiment` (choice) и `is_positive`/`is_negative` (noul). `--specs ru_sentiment` поддержан в `train_heads` и `calibrate_temperature`. Числа и baseline — `docs/ru-benchmark.md` (rubert-tiny2: test 0.708 против baseline 0.584, ECE `sentiment` 0.176 → 0.022 после калибровки).
- **Свип латентности** `python -m eval.latency.sweep`: батчинг, длина входа, dtype, с честной методикой (каждый замер кодирует новые состояния). Числа — `docs/latency.md`; там же замер dynamic-int8 (1.35× ценой 2 п.п.) и решение его не внедрять.
- `eval.latency.run` получил `--max-length`, `--batch`, `--kind`.

### Changed

- `training.recipe.calibrate_temperature.accept_calibration` — публичное имя гейта калибровки (используется дообучением по обратной связи).

### Compatibility

- Ломающих изменений нет; новых переменных окружения и зависимостей нет. Русский набор — только чтение по закреплённой ревизии, веса на нём не публикуются (лицензия датасета не указана).

## [1.1.0] — 2026-11-10

### Added

- **Risk-aware каскад стабилен.** Контракт зафиксирован в `docs/stability.md` §7: переменные `DECISION_CASCADE_RISK_BUDGET`, `DECISION_RISK_MODEL_PATH`, `DECISION_RISK_FEW_SHOT_N`, `DECISION_RISK_GATE_DELTA`; ключи `GET /info -> engine`; словарь `usage.reason` (`risk`, `risk_gate`); поля ответа `/v1/feedback`; правило «hard gate не ослабляется без явного `DECISION_RISK_GATE_DELTA > 0`». `tests/test_risk_contract.py` проверяет и код, и документацию, чтобы они не разъехались.
- **Публикация пакета на PyPI** (`.github/workflows/pypi.yml`): по тегу `v*` тесты → сборка → smoke wheel → публикация (если версии ещё нет) → установка из индекса. Повторный запуск идемпотентен.
- **Ночной регресс латентности**: бюджет `p50`/`p95` в `eval/nightly_baseline.json`, режимы `--latency off|warn|fail`, в CI — `fail`; job запускается и на `push` в `main` по путям кода решений.

### Fixed

- **deploy: Python 3.11+ вместо жёсткого `python3`.** CentOS Stream 9 даёт `python3 = 3.9`, и установка собирала venv на нём. Теперь интерпретатор выбирается (`DECISION_PYTHON` или первый 3.13/3.12/3.11/3 с проверкой версии), `centos/install.sh` ставит `python3.11`, `upgrade.sh` и `restore.sh` используют тот же выбор.

### Changed

- `docs/deploy.md`: реальный прогон на CentOS Stream 9 (полный цикл install → health/ready/metrics → upgrade → backup/restore → teardown) рядом с Ubuntu 24.04; требования по Python.

### Compatibility

- Ломающих изменений относительно `1.0.0` нет. Две переменные, которые были и раньше (`DECISION_RISK_FEW_SHOT_N`, `DECISION_RISK_GATE_DELTA`), теперь входят в стабильный контракт: их смысл и значения по умолчанию не менялись.

## [1.0.0] — 2026-11-10

Первый стабильный релиз. Функционально `1.0.0` совпадает с `0.16.0`: новых возможностей нет — меняются статус и обещания.

### Added

- **Стабильный контракт `1.x`**: `schema_version = "1"`, эндпоинты `/decisions`, `/decisions/batch`, `/v1/systemone`, `/v1/feedback`, `/info`, `/health`, `/ready`, `/metrics`, формат паков (`heads.pt` + `metadata.json` + `temperature.json`) и смысл переменных `DECISION_*` не ломаются. Ломающие изменения — только в major, после окна депрекации в две минорные версии (`docs/stability.md` §5).
- **Классификатор пакета** `Development Status :: 5 - Production/Stable`.

### Changed

- README и `docs/stability.md` переведены из беты в стабильный статус: что обещает `1.x`, какие поверхности остаются beta (risk-aware и benefit каскады, option-scoring голова, дообучение энкодера и по обратной связи) и как объявляется депрекация.
- Все двенадцать критериев выхода закрыты и продолжают проверяться автоматически: контрактные тесты и покрытие в CI, ночной регресс на паках текущего релиза, деплой и откат — тестами и чек-листом `docs/deploy.md`.

### Compatibility

- Ломающих изменений относительно `0.16.0` нет: API, паки и переменные окружения те же, поэтому обновление — обычный `deploy/upgrade.sh`.
- Паки, собранные любой версией `1.x`, читаются всеми версиями линейки.

## [0.16.0] — 2026-10-29

### Added

- **Дообучение голов на обратной связи** (`python -m training.feedback.run`): свежие размеченные примеры (`state` + `labels`) смешиваются с replay старого `dataset.jsonl` и дообучают пак. Принимается только если на отложенной части новых примеров стало не хуже порога, а старый домен не просел больше допуска; иначе остаются прежние головы, а `<out>/feedback.report.json` объясняет отказ.
- **Эксперимент дрейфа домена** (`python -m eval.drift.run`): сдвиг приора и новый домен на AG News, K примеров обратной связи, контроль «просто ещё шагов». Числа и выводы — `docs/drift.md`.

### Changed

- `--replay` принимает значения больше 1 (старые строки повторяются): при большом K фиксированная доля replay не удерживает старый домен.
- `eval.benchmark.core.build_targets` — публичное имя для рецептов дообучения.

## [0.15.0] — 2026-10-29

### Added

- **Метрики Prometheus** (`GET /metrics`): `decision_http_requests_total`, `decision_http_request_duration_seconds`, `decision_decisions_total`, `decision_untrained_refusals_total`, `decision_ready`, `decision_heads_loaded`. Путь в метках — шаблон маршрута, поэтому кардинальность не растёт с трафиком (`api/server/metrics.py`).
- **Request id и структурированные логи**: каждый ответ несёт `X-Request-ID` (клиентский сохраняется, если безопасен), строка доступа `decision.access` содержит метод/путь/код/длительность, `DECISION_LOG_FORMAT=json` включает JSON-логи (`api/server/observability.py`, `docs/observability.md`).
- **Слабая разметка** (`python -m training.labeling.run`): ответы учителя SystemOne на неразмеченных текстах превращаются в датасет, который принимает `train_heads`; отчёт считает уверенность учителя и распределение меток (`docs/weak-labeling.md`).
- **Многодоменные паки**: сервис находит `*/heads.pt` + `metadata.json` и выбирает пак по `questions_signature`; дубли подписи разрешаются первым по сортировке с `WARNING`, источник виден в `GET /info` → `engine.heads[].source` (`api/server/service.py`, `tests/test_multidomain.py`).

### Changed

- **`prometheus-client>=0.20`** в зависимостях.
- `docs/routerbench.md`: дообученный энкодер — опубликованный ассет `v0.12.0-encoder-routerbench-bert.tar.gz`, а не «рецепт вместо весов».
- `docs/stability.md`: P2 (пункты 13–16) закрыт.

### Deprecated

- Пока нет.

## [0.14.0] — 2026-10-29

### Added

- **Политика депрекации** (`docs/stability.md` §5): реестр `api/server/deprecation.py`, заголовки `Deprecation`/`Sunset`/`Link` на устаревших путях, предупреждение в лог один раз за процесс и проверка «не раньше двух минорных версий» на старте.
- **Ночной регресс качества** (`.github/workflows/nightly.yml`, `eval/nightly.py`): паки из последнего релиза на закреплённых сплитах AG News и RouterBench; падение accuracy больше 1 п.п. — красный job.
- **Upgrade/rollback** (`deploy/upgrade.sh`, `deploy/backup.sh`, `deploy/restore.sh`): бэкап `.env`, паков и `risk.json`, обновление с авто-откатом данных и кода, если `/ready` не поднялся.
- **`docs/troubleshooting.md`**: все коды ошибок API, `/ready` 503, отсутствие `q`, несовпадение `choice_head`/`dim`.
- **`tests/fixtures/pack_v0.8.0.pt`**: эталонный пак, собранный кодом `v0.8.0`; `tests/test_pack_compat.py` фиксирует чтение старых паков текущей версией.
- **Graceful shutdown**: systemd-юнит получил `KillSignal=SIGTERM`, `TimeoutStopSec=30` и `--timeout-graceful-shutdown 30`; `tests/test_graceful_shutdown.py` проверяет, что `SIGTERM` не обрывает выполняющийся запрос.

### Changed

- **CI**: добавлен `pip-audit -r requirements.txt` (известных уязвимостей нет).

### Deprecated

- Пока нет. Механизм объявления описан в `docs/stability.md` §5; первая депрекация появится в этом разделе.

## [0.13.0] — 2026-10-29

### Added

- **`GET /health` и `GET /ready`**: liveness отвечает всегда, readiness — только когда загружен энкодер и читаемы головы (`503` иначе). У каскада недоступный fallback помечается как `degraded`, но локальные решения продолжают работать.
- **Прогрев паков при старте** (`DECISION_WARMUP`, по умолчанию включён): головы загружаются в кэш до первого запроса, поэтому `/ready` не врёт и первый запрос не платит за чтение чекпоинтов.
- **Бюджет внешнего вызова**: `DECISION_BACKEND_TIMEOUT` ограничивает весь вызов (все retry внутри), `DECISION_BACKEND_RETRIES` (по умолчанию 1) повторяет сетевые ошибки, таймауты, 429 и 5xx. После исчерпания — `502 BACKEND_UNAVAILABLE` с именем бэкенда, без тела запроса.
- **`scripts/smoke_wheel.sh`**: установка wheel в чистый venv, проверка `/health`, `/ready` и одного `POST /decisions`; CI гоняет smoke после сборки.
- **`uv.lock`**: зафиксированные версии зависимостей; CI проверяет актуальность через `uv lock --check`.

### Changed

- **CI**: гейт покрытия `--cov-fail-under=90` для `src` + `api`, сборка wheel и smoke установленного пакета.
- **AG News** закреплён ревизией `eb185aade064a813bc0b7f42de02595523103ca4`: числа из `docs/benchmarks.md` воспроизводятся на одном срезе датасета.
- **Логи**: `state`, `images` и тела `/v1/feedback` не логируются; тест `tests/test_logging_privacy.py` это фиксирует.

## [0.12.0] — 2026-10-29

### Added

- **Каталог дообучения сразу пригоден для сервиса**: `finetune_encoder` пишет головы и как `<signature>.pt`, поэтому `DECISION_CHECKPOINT_DIR` на каталог дообучения поднимается без ручного копирования.
- **`training/recipe/publish_encoder.sh`**: пакует дообученный энкодер вместе с головами, температурой, README и `manifest.json` (sha256) в артефакт релиза.

### Docs

- **`docs/benchmarks.md`** — публичная сводка замеров: три набора против Clef-Flash и Laya, латентность, три политики каскада, калибровка, дообучение энкодера, честный список ограничений и команды воспроизведения.
- **`docs/stability.md`** — что значит «выйти из беты»: стабильные и экспериментальные поверхности, 12 проверяемых критериев `1.0` с текущим статусом, план P0/P1/P2 и черновик политики депрекации.

## [0.11.0] — 2026-10-29

### Added

- **Отчёт по test-сплиту в `finetune_encoder`**: рецепт дообучения энкодера печатает и пишет в `metadata.json` метрики на отложенном test (раньше только train/val), без них нельзя честно сравнить дообученный энкодер с замороженным.

### Docs

- **RouterBench: энкодер против дообучения** (`docs/routerbench.md`): по 5 сидов на конфигурацию измерено, что смена замороженного энкодера (gpt2 → bert-base) не даёт ничего (0.551 ± 0.040 против 0.554 ± 0.035), а дообучение энкодера даёт 0.601 ± 0.019 (Mann–Whitney p = 0.016) и вдвое снижает разброс; прирост в `route` и `benefit`, `escalate` остаётся около базовой частоты. На AG News дообучение тоже помогает: 0.880 → 0.900.

## [0.10.0] — 2026-10-28

### Added

- **Обновление `q` по обратной связи**: `POST /v1/feedback` для benefit-каскада уточняет точность внешней модели по вопросу. Каскад помнит отпечатки решений, ушедших наружу, и учитывает только их; оценка сдвигается байесовски с весом `DECISION_CASCADE_FEEDBACK_SHRINKAGE` (50 псевдонаблюдений), новое `q` приходит в ответе полем `remote_accuracy`. Ответы локальных голов оценку не меняют, переобучения нет (`retrained = false`).

### Fixed

- **Нормализация вероятностей внешнего сервиса** (`answer_to_result`): Laya отдаёт распределение, округлённое до четырёх знаков (сумма 1.0001). Сервис принимал такое решение, а собственный `/v1/feedback` отклонял его с 422 — клиент не мог вернуть нам решение, которое мы же ему отдали. Теперь `choice`/`score` нормализуются на входе.

## [0.9.0] — 2026-10-28

### Added

- **Benefit-aware каскад** (`src/backends/benefit.py`): эскалация по ожидаемой выгоде, а не по порогу уверенности. Порог выводится из измеренной точности внешней модели на конкретном вопросе `q` и цены вызова: `p < q - C/(1+D)`. Включается `DECISION_CASCADE_POLICY=benefit` (или `--policy benefit` в `eval.competitors.run`); причина эскалации в `usage` — `"benefit"`. `DECISION_CASCADE_REMOTE_ACCURACY_BOUND=lower` берёт нижнюю границу Уилсона: на срезе в 100 примеров точечная `q` завысила точность laya и каскад на RouterBench эскалировал 33% решений, теряя 2.7 п.п.; с границей он не эскалирует вовсе. На AG News benefit обходит лучший порог уверенности (0.910–0.915 против 0.890).
- **Измерение точности внешней модели по вопросам** (`eval/competitors/fit_remote_accuracy.py`): гоняет внешний сервис по train-срезу домена и пишет `accuracy`, `per_question` и их нижние границы Уилсона — это вход `q` для benefit-политики. `reproduce_real.sh` с `BENEFIT=1` снимает `q` и считает каскад этой политикой.

## [0.8.0] — 2026-10-28

### Added

- **Температурная калибровка голов** (`training/recipe/calibrate_temperature.py`): `T` подбирается по NLL на отложенном val и делит логиты перед softmax/sigmoid. Argmax не меняется, поэтому accuracy остаётся прежней, а вероятности становятся честными; без этого головы переуверены (`confidence ≈ 1.0`) и каскад не эскалирует вовсе. Температура хранится в чекпоинте полем `"temperature"` рядом с `state_dict`, применяется сервером и замерным харнессом автоматически, старые чекпоинты без поля читаются как `T = 1.0`. Нижняя граница сетки — `T = 1.0`: калибровка только смягчает, иначе идеальное разделение на маленьком val даёт уверенность 1.0. Перед сохранением работает гейт «не навреди»: `T` применяется, только если ECE на val улучшился **и** Brier не ухудшился (для бинарного `noul` NLL-оптимум иногда портит ECE — тогда остаётся `T = 1.0`). Замер: ECE на test падает с 0.547 до 0.024 (`route`, RouterBench) и с 0.144 до 0.024 (`topic`, AG News); каскад после калибровки даёт +3.4 п.п. на `support` и +1.7 п.п. на `public` (см. `docs/competitor-benchmark.md`).
- **Пак `routerbench-gpt2` и `--specs routerbench` в рецептах**: `training/recipe/train_heads.py` и `calibrate_rlcd.py` принимают RouterBench (`--shot 0shot|5shot`), `train_weight_packs.sh` обучает матрицу `{support, public, routerbench} × {gpt2, distilgpt2, gpt2-medium}`. Пак RouterBench 0-shot, gpt2, n=4000: test acc 0.548.
- **Фасад под реальные релизы конкурентов** (`eval/competitors/release.py`): Laya (`Router.predict`), Clef-Flash в transformers (`joint_schema_model`) и Clef-Flash в llama.cpp (`--base-url` к `llama-server`) поднимаются как `POST /v1/systemone`, поэтому `eval.competitors.run --remote` меряет их теми же метриками, что и наши головы. Фасад переводит `options`/`levels` в `criteria` и возвращает `score`-вероятности по названиям уровней. В `docs/competitor-benchmark.md` — зафиксированные прогоны на `support`, AG News и RouterBench (Clef-Flash 0.855 и Laya 0.662 против 0.857 у наших голов, обученных на AG News).
- **Скрипт воспроизведения сравнения** (`eval/competitors/reproduce_real.sh`): поднимает `llama-server` с GGUF Clef-Flash, фасад Clef и Laya, при необходимости обучает и калибрует паки, гоняет три набора и три `--sweep`, складывает JSON в `OUT` и гасит участников по `trap`. Числа из `docs/competitor-benchmark.md` воспроизводятся этой командой.
- **Артефакт прогонов** (`eval/competitors/publish_benchmarks.sh`): пакует сырые JSON, сводки калибровки и `manifest.json` с sha256 в `dist/<tag>-benchmarks.tar.gz` — прикладывается к релизу, потому что `data/` в git не попадает.
- **Дообучение энкодера состояния** (`training/finetune/`, рецепт `training/recipe/finetune_encoder.py`): энкодеры получили путь с градиентом (`encode_trainable`, `set_trainable`, `trainable_parameters`, `save_pretrained`; протокол `TrainableStateEncoder`), а тренер `FinetuneTrainer` совместно дообучает энкодер и головы (фаза задачи) и, по желанию, энкодер с общей головой ошибки при замороженных головах (фаза ошибки). Дообученный энкодер сохраняется как обычный каталог `from_pretrained`, поэтому подставляется и в `--encoder` замерного харнесса, и как `DECISION_MODEL_ID` сервиса.
- **Транспорт размеченных примеров в сервисе — `POST /v1/feedback`**: few-shot дообучение риск-модели перестало быть программным швом. Клиент повторяет решение, которое ему отдал сервис, и размечает, верным ли оно было — пример это `(вопрос, решение, корректность)`, признаки риск-модели выводятся из одного решения (`src.risk.decision_features`), состояние кодировать заново не нужно. Набрав `DECISION_RISK_FEW_SHOT_N` примеров, каскад переобучает риск-модель вопроса и применяет её только к нему. Чужие строки схемы {чужие + свои} берутся из накопленных примеров **других** вопросов — тот же смысл, что у `others` офлайновой кривой (`eval.risk.features.shots_report`), то есть сервис воспроизводит измеренную схему, а не упрощённую. Копилка закрыта блокировкой (`example_counts` и `add_examples` потокобезопасны: эндпоинт идёт в threadpool, как и остальные), `Capabilities.accepts_feedback` и `/info → accepts_feedback` объявляют поддержку, а без неё эндпоинт отвечает `409 FEEDBACK_UNSUPPORTED`. В ответе по вопросу — `examples` (сколько примеров накоплено после запроса) и `reference` (сколько чужих строк реально ушло в обучение: 0 — обучение только на своих). SDK `DecisionClient.feedback()` делает то же из Python. Hard gate few-shot не обходит. Пример — `examples/cascade/risk_aware.py`.
- **Абляция кривой few-shot без чужих строк — `--shots-no-others`** в `eval.risk.features`: обучение только на своих `n` строках вопроса, без валидации остальных вопросов. Опт-ин: дефолтный протокол и его числа не изменены; выборка строк та же, поэтому кривые двух режимов попарно сопоставимы по `(seed, вопрос, n)` (точка `n=0` в этом режиме не считается — обучать не на чем).

### Измерено и закрыто

- **Сигнал риска из обученного энкодера не переносится на новый вопрос.** Замер на RouterBench (gpt2, 3 seed'а, `--state --loo`) с парными CI по совпадающим парам (seed, вопрос): ни для `production`, ни для `state`, ни для `prod+state` разница с замороженным энкодером не отрывается от нуля (`prod+state` — `+0.0064 [−0.0268, +0.0358]`). Фаза задачи делает сырую уверенность голов *хуже* как сигнал риска (LOO 0.3894 → 0.4320), фаза ошибки внутри своего прогона значимо помогает `production` (−0.0194 [−0.0411, −0.0028]), но на фоне замороженного энкодера это не выигрыш, и точность голов она ломает (val 0.567 → 0.376). Замена/дополнение `production` в риск-режиме не следует; методика и числа — в `docs/risk-aware-cascade.md`, «Обученный энкодер: измерено, направление закрыто».
- **Чужие строки нужны, пока своих мало.** Абляция `--shots-no-others` (обучение только на своих `n` строках — режим первого вопроса в сервисе, которому ещё не присылали примеров других вопросов) на RouterBench (3 seeds, парные разницы по (seed, вопрос) после усреднения по порядкам выбора строк): значимая разница есть только при малых `n`, то есть в дефолтном режиме `DECISION_RISK_FEW_SHOT_N=10`, — а при `n=20` и при сотнях своих строк на обоих энкодерах ноль в CI: чужие строки компенсируют нехватку своих, сверху ничего не добавляют. Чем ломается без них, зависит от энкодера: на hash страдает ранжирование (AURC +0.0400/+0.0204/+0.0251 при `n=5/10/20`, все значимо), на gpt2 — калибровка (ECE +0.113/+0.064, Brier +0.068/+0.034 при `n=5/10`, значимо; AURC в пределах шума), что для продукта одинаково критично: смещённая оценка `P(ошибка)` бьёт по бюджету эскалации. Отсюда правило транспорта: примеры собирать по нескольким вопросам, а не только по целевому; ответ `/v1/feedback` называет `reference`, чтобы режим был виден клиенту. Числа и команда — `docs/risk-aware-cascade.md`, «Нужны ли чужие строки».
- **Кандидат `no_noul_logit` отклонён при нынешнем `C=0.2`.** Абляция Шага 5 измерялась при старом дефолте `C=1.0`, где удаление `noul_logit` давало переносный выигрыш (hash LOO −0.0029 \*). Пересчёт на `RISK_C_DEFAULT = 0.2` (RouterBench, hash 10 seeds / gpt2 3 seeds, `--C 0.2 --ablate --loo`, парные разницы по (seed, вопрос)): выигрыш исчез (hash +0.0000 [−0.0004,+0.0005], gpt2 −0.0029 ns), а цена in-dist осталась (AURC +0.0022 \* / +0.0023 \*, на gpt2 значимо хуже и Brier). Оба эффекта объясняются одним артефактом — переобучением межвопросных констант при слабой L2, который сильная регуляризация убирает. Якорная сверка при `C=1.0` воспроизводит прежние числа побитово. Побочное наблюдение: на новом вопросе вариант без `noul_logit` калибруется лучше (hash LOO ECE −0.0126 \*) — зафиксировано как ориентир для few-shot калибровки, не как основание менять состав признаков. `noul_logit` остаётся в `production`; методика и числа — `docs/risk-aware-cascade.md`, «Кандидат `no_noul_logit` перепроверен при нынешнем `C=0.2`».

## [0.7.0] — 2026-10-17

### Added

- **Калибровка `P(ошибка)` в замерах** (Шаг 1): ECE и Brier score считаются на вероятности ошибки `1 − score` против факта `1 − correct` — в `risk_report`/`calibration_report` (`eval/risk/features.py`) и в `ranker_report` (`eval/risk/core.py`, значит и в `metrics.json`/`risk.json`). Метрики выводятся в отчётах `print_report`, `print_loo_calibration` и `print_shots_report` и попадают во все агрегаты `features.json` (`per_seed`, `loo`, `shots`) как mean ± std по seed'ам.
- **Калибровка в hard gate — только там, где она разрешима:** ECE/Brier входят в гейт **пула** (`GATE_AB_METRICS`, `GATE_RANKER_METRICS`) со своими допусками (`GATE_TOL_ECE = 0.02`, `GATE_TOL_BRIER = 0.01` ≈1σ измеренного seed-разброса; AURC-допуск остался жёстким 0.0005). В по-вопросный гейт (`GATE_LOO_METRICS`, новый `GATE_SHOTS_METRICS`) калибровка не входит: измеренный шум разницы на одном вопросе (σ 0.019–0.026) сравним с эффектом, и постоянный допуск отвергал бы на шуме — вернём через bootstrap-CI в Шаге 3. Метрика гейта — теперь `GateMetric(ключ, меньше_лучше, допуск)`; `tol` в `gate_risk_vs_confidence` по умолчанию берётся по метрике и может быть переопределён числом.
- **Кривая few-shot по нескольким порядкам примеров** (Шаг 2): флаг `--shot-seeds`; `shots_report` отдаёт точки по каждому порядку, а `average_shot_seeds` усредняет их перед гейтом и агрегацией (удачный порядок не должен выглядеть улучшением). Разброс по порядкам хранится рядом (`<метрика>_shot_std`), печатается `print_shots_stability` и попадает в `features.json` вместе с `shot_seeds`, `shots_per_question` и `shots_per_shot_seed`.
- **Оценка разброса: bootstrap-CI и стабильность по seeds** (Шаг 3). Точечные числа не отвечают на вопрос «реальна ли разница», поэтому добавлены: `bootstrap_mean_ci` (перцентильный CI среднего), `bootstrap_ranker_ci` (перевыборка тестовых строк с повторным `ranker_report`; интервалы уезжают в `ranking_ci` и `gate.ci` сертификата `risk.json`), `paired_differences` (разница `candidate − baseline` по парам «seed × вопрос», знак нормирован так, что «+» всюду = «кандидат хуже») и `stability_report` (CI, доля замеров с худшим результатом, признак значимости). Worst-case по вопросам даёт `worst_case_by_question`, печать — `print_stability`, всё складывается в `features.json → stability` (`in_dist`, `loo`, `loo_worst_auc`, `shots`, `shots_worst_auc`).
- **Синтетические сценарии S1–S6** (`eval/risk/simulate.py`, Шаг 4): управляемые данные, где причины разделены по построению — латентная сложность `z`, сдвиг и наклон вопроса, зашумлённые признаки, а `n_classes` — атрибут **вопроса**. Сценарии: S1 коллизия классов, S2 разные `n_classes`, S3 дрейф связи (`noul_logit` перевёрнут на новом вопросе), S4 кривая few-shot при коллизии, S5 отчёт по калибровке, S6 худший случай (вопрос вне диапазона обучения). Метрики те же, что в замерной части (`_fit_logistic`, `risk_report`), вывод — в консоль и `summary.json`.
- **Hard gate «принимать только лучшее решение»** (`eval/risk/core.py`, `gate_risk_vs_confidence`): вариант принимается, только если он не хуже baseline `confidence` по AURC, eAURC, coverage@5% risk и acc@0.7 (допуск 0.0005 поедает только шум). Считается в `eval/risk/run.py` и в `eval/risk/features.py` — по in-dist, по LOO (новый вопрос) и по кривой few-shot (точка против baseline при том же числе примеров); вердикты печатаются в отчёт и пишутся в `features.json`/`metrics.json` → `gate`.
- **Сертификат гейта в `risk.json`** (`ErrorRiskModel.gate`) и продакшен-фолбэк: при `accepted: false` `RiskAwareCascadeBackend` безусловно переходит на порог уверенности (`DECISION_CASCADE_THRESHOLD`), причина эскалации в `usage` становится `risk_gate`, в лог пишется предупреждение, `/info → engine.risk_gate` показывает `rejected`. Без сертификата режим работает как прежде.
- Замеры гейта (доля проходов `production` против `confidence`): in-dist — 2/3 (RouterBench/hash, 3 seeds), 1/1 (RouterBench/gpt2), 1/1 (AG News/gpt2); LOO 0-shot — 5/9, 0/3 и 3/3 соответственно. Кривая few-shot: на gpt2 `escalate` проходит с `n ≥ 5`, `route` и `benefit` не проходят ни при каком `n` (включая «все»); на hash — 4–5 из 9 при любом `n`; на AG News — 3/3 при `n = 0` и 2/3 дальше (добавление своих примеров переобучает `business`).
- Вариант `confidence` в кривой `--shots`: однопризнаковая baseline-модель в той же точке кривой — с ней и сравнивается гейт.
- Флаг `--state` в `eval/risk/features.py` и варианты `state[C]` / `prod+state[C]`: замер, несёт ли **замороженное состояние энкодера** (пулированный вектор промпта) сигнал об ошибке сверх шести признаков `DecisionResult`. Сила L2 у вариантов с состоянием своя (`--state-C`), потому что 768 измерений на 400 строках валидации переобучаются.
- Базовая линия `random` в `eval/risk/features.py` — случайный балл («без навыка»), его AURC ≈ базовая частота ошибок; отделяет «модель не работает» от «модель хуже случайной».
- Флаг `--shots` в `eval/risk/features.py`: кривая дообучения на новом вопросе — модель обучается на валидации остальных вопросов плюс `n` случайных строк валидации отложенного вопроса, тест — его тест. Точки вложены (`n=0` = LOO, `shots=None` = in-dist). Позволяет оценить, сколько размеченных примеров нового вопроса нужно, чтобы снять потерю переноса.
- Флаги `--qmean`/`--qmean-C` и `--ablate` в `eval/risk/features.py` (Шаг 5): `--qmean` добавляет варианты со средним пулированным вектором вопроса (`qmean[C]`, `prod+qmean[C]`), `--ablate` — drop-one варианты `production` (`no_n_classes`/`no_log_odds_gap`/`no_noul_logit`). В `features.json` пишутся ключи `qmean_cs` и `ablated`.
- Флаг `--C-grid` в `eval/risk/features.py` (Шаг 5а): варианты `production[C]` делят с `production` ту же матрицу признаков, отличаясь только силой L2. Сетка по `C` — один прогон вместо прогона на значение (кодирование и обучение голов общие). Ключ `c_grid` в `features.json`.
- **Правила перехода risk-aware в stable (Шаг 6):** `src.risk.gate_verdict` и `ErrorRiskModel.gate_verdict` пересчитывают вердикт гейта с допуском `delta` по-метричным превышениям `gate.excess` (пишется `eval.risk.run`, считает `eval.risk.core.gate_excess`); конфиг `DECISION_RISK_GATE_DELTA` (`> 0` ослабляет гейт, `< 0` ужесточает) и `DECISION_RISK_FEW_SHOT_N`.
- **Few-shot переобучение риск-модели под новый вопрос (Шаг 6):** numpy-решатель `src.risk.fit_logistic` (Ньютон/IRLS с L2, без sklearn — соглашение о `C` как у `LogisticRegression`) и `ErrorRiskModel.retrained_with` (схема {общие строки + свои `n`}). В `RiskAwareCascadeBackend` порог `few_shot_n` и `add_examples`: набрав `DECISION_RISK_FEW_SHOT_N` (дефолт `RISK_FEW_SHOT_MIN_N = 10`) размеченных примеров вопроса, каскад переобучает модель и применяет её только к этому вопросу. Константа `RISK_FEW_SHOT_MIN_N`; `/info` отдаёт `risk_few_shot_n`/`risk_few_shot`/`risk_gate_delta`.
- Раздел «Правила перехода в stable» в `docs/risk-aware-cascade.md` — формализует условия beta→stable (включение, hard gate и его допуск, zero-shot, few-shot, возврат). Транспорт размеченных примеров в сервисе пока не подключён: это программный шов, не продуктовый API.

### Changed

- **Дефолт силы L2 риск-модели — `C=0.2` вместо `1.0`** (Шаг 5а). Причина — перерегуляризация: при `C=1.0` `production` переобучает межвопросные константы и на hash значимо проигрывает `confidence` на новом вопросе (+0.0079 \* по LOO). Сетка `C` (замерный харнесс `eval.risk.features`, новый флаг `--C-grid`) монотонно улучшает LOO до `C≈0.2` (−0.0072 \* [−0.0155,−0.0011]) при неизменном in-dist, и разрыв с `confidence` исчезает (+0.0007 ns); подтверждено на RouterBench/gpt2 (−0.0062 \* по LOO, in-dist ns), нейтрально на AG News, разброс по seeds не растёт. Единый источник — `RISK_C_DEFAULT` в `src/risk.py`, его используют и продукт (`training.recipe.risk`), и замер (`eval.risk.features`). Разбор — в `docs/risk-aware-cascade.md` («Находка: провал hash — это перерегуляризация, а не признак»).
- **По-вопросная калибровка не стала критерием гейта (отрицательный результат)**: в первом замере (один seed) на `escalate`/`benefit` виделись провалы ECE (0.326 против 0.277 и 0.141 против 0.095), но на нескольких seeds и порядках примеров они не воспроизводятся (`escalate` даёт +0.007 ± 0.030). Поэтому вердикты LOO/кривой считаются по SLO-метрикам (AURC/eAURC/coverage/acc), а калибровка — по пулу. Bootstrap-CI Шага 3 подтвердил это и уточнил: по ECE на новом вопросе интервал накрывает ноль на всех трёх наборах, а в пуле знак ECE зависит от энкодера (hash −0.031 значимо лучше, gpt2 +0.015 и +0.006 значимо хуже), тогда как Brier значимо лучше везде. Замер-обоснование — в `docs/risk-aware-cascade.md`.
- Кривая `--shots` считает и baseline `confidence` в каждой точке, поэтому `SHOT_COLUMNS`/агрегат группируются по `(variant, shots)` — иначе точки разных вариантов смешивались бы в одну строку.
- `eval/risk/features.py` считает `production` и варианты с состоянием при одном и том же `C` (`--C`), а для вариантов с состоянием берёт `--state-C`; это убирает сравнение, в котором выигрыш давала не новая информация, а более сильная регуляризация.

### Fixed

- **RLCD-обучение не училось (вырожденный градиент)**: награда считалась по вероятности политики (`−|p − o|`), а не по *взятому* действию-сэмплу, поэтому `E_s[∇ log π(s)] = 0` — ожидаемый градиент был строго нулевым, и «обучение» шло только конечновыборочным шумом (улучшение примерно на половине seeds; на одном seed это выглядело как успех, а на CI с другой версией torch тест падал). Теперь награда — за сэмпл (`−|s − o|`) с GRPO-нормализацией (`group_advantages`, ранее не использовалась). Замер на 20 seeds: MAE `0.50 → 0.04`, улучшение `20/20` (было `6/20`); регрессионный тест проверяет сходимость сразу на нескольких seeds. Продуктовый путь (`calibrate_noul_heads`) и раньше был защищён гейтом «не навреди».

### Измерено и не подключено

- Сигнал из **замороженного** состояния энкодера: на новый вопрос он переносится только на AG News (AURC 0.0403 против 0.0487 у `production` при равном L2) и только при сильной регуляризации; на RouterBench (и gpt2, и hash) улучшается только упорядочивание внутри вопроса. Подробности и таблицы — `docs/risk-aware-cascade.md`.
- Явный **свободный член на вопрос** вместо суррогата `n_classes`: на новом вопросе хуже (AURC 0.4182 против 0.4040 на gpt2/RouterBench), на фиксированном наборе — в пределах шума. Замена не выигрывает, поэтому `n_classes` оставлен. Много-seed CI Шага 3 подтвердил это и перевернул исходную постановку: `+n_classes` — **единственный** вариант, который нигде не значимо хуже `confidence` на новом вопросе (hash +0.000 ns, gpt2 +0.005 ns), тогда как `base(3)` в одиночку на gpt2 значимо хуже (+0.019), а `production` на hash значимо хуже `+n_classes` (+0.008), но на gpt2 — неотличим. Экономия признаков как hash-эффект на рабочем энкодере не воспроизвелась.
- **`noul_logit` ломает перенос на новом вопросе** (оба энкодера): +0.007 [0.001, 0.015] на RouterBench/hash и +0.032 [0.007, 0.059] на gpt2 (разница `+noul_logit − confidence` по LOO), при заметном выигрыше в пуле (−0.041 и −0.075). `log_odds_gap` — на hash тоже значимо хуже (+0.006), на gpt2 нейтрален. Кандидат на уборку или понижение веса при ревизии признаков (Шаг 5).
- **Кривая дообучения на новом вопросе** (`--shots 0 5 20 ...`): десятка примеров достаточно, чтобы закрыть львиную долю потери переноса. Без GPU, не подключено в сервис (опт-ин измерение).
- **Синтетические границы применимости (S1–S6).** `n_classes` — это «число исходов», а не «номер вопроса»: при коллизии (все вопросы по 3 варианта) `+n_classes` неотличим от `base(3)` и в пуле (0.2272 против 0.2271), и в переносе (0.4255 против 0.4255). Его in-dist выигрыш — **ровно** межвопросное выравнивание уровней (в S2: −0.085 в пуле, +0.001 на новом вопросе), то есть «выигрыш в пуле» и «бесплатность в переносе» — одна причина (константа внутри вопроса), а не две. Явный one-hot работает как суррогат, но и на нём уровень нового вопроса взять неоткуда — переносить нечего, поэтому замена формы признака его не закрывает.
- **Перенос ломает дрейф связи, а не «новая группа».** В S3, где связь `noul_logit` на отложенном вопросе перевёрнута, `production` хуже `base(3)` на новом вопросе (+0.002), причём `+n_classes` остаётся на уровне `base(3)`; в S6 (тот же дрейф, но вопрос вне диапазона обучения) штраф вырастает до +0.010. Это изолированное воспроизведение реальной находки про `noul_logit`.
- **AURC слеп к сдвигу уровня, калибровка — нет.** В S1 на новом вопросе ECE `base(3)` = 0.2977 при AURC 0.4255 (внутри вопроса ранжирует нормально, уровнем вопроса ошибается), а в S6 наоборот — `production` откалиброван (ECE 0.0433), но ранжирует хуже `base(3)`. Знаки ECE и AURC расходятся — то же, что «ECE против Brier» в Шаге 3, и объясняет, зачем гейту обе группы метрик.
- **Что чинят свои строки нового вопроса.** Калибровка — сразу: одна размеченная строка срезает ECE вдвое (0.3164 → 0.1590), две — втрое (0.1237). Ранжирование — только при дрейфе и к десяткам строк (S3: 0.4276 → 0.4236 при `n=20`); там, где сигнал и так переносится (S4), AURC не двигается при любом `n`. Это уточняет вывод про «5–20 строк»: они закрывают калибровочную часть потери, ранжировочная требует десятков.
- **Мягкий prior вопроса (`qmean`) не подключается (Шаг 5).** Средний пулированный вектор вопроса (`--qmean`, варианты `qmean[C]`/`prod+qmean[C]`) на hash формально улучшает перенос (`prod+qmean[0.05]`: LOO −0.0072 \*, in-dist +0.0012 ns), но контроль `production@C=0.05` (без `qmean`) даёт **тот же** LOO бит в бит — выигрыш даёт сила L2, а не prior. На gpt2 знак эффекта зависит от `C` (+0.0069 при `C=0.001`, −0.0048 при `C=0.0001`, оба ns) при значимо худшем in-dist; `qmean` без `production` везде ≈ `random` (hash LOO 0.4316 против `random` 0.4307) — константа внутри вопроса не несёт ранжирования. Класс «`n_classes`/one-hot» исчерпан (подтверждает предсказание Шага 4).
- **Абляция носителя риска (`--ablate`, Шаг 5).** `no_noul_logit`: перенос нигде не хуже (hash −0.0029 \*, gpt2 −0.0027 ns, AGN −0.0000), но in-dist значимо хуже на hash (+0.0010) и gpt2 (+0.0079) и до `confidence` не доводит — кандидат, не подключён. `no_log_odds_gap` значимо хуже по переносу на gpt2 (+0.0231 \*), а `no_n_classes` — на AGN (LOO +0.0036 \*, in-dist +0.0055 \*) → оба признака держать.

## [0.6.0] — 2026-10-16

### Added

- Голова выбора option-scoring (`DECISION_CHOICE_HEAD=option_scoring`): оценивает вариант общим билинейным скорером по его текстовому эмбеддингу, поэтому число параметров не зависит от числа вариантов, а набор вариантов можно подменить на инференсе без переобучения. Добавлены `build_option_prompt`, `build_option_embeddings`, замер `eval/option_transfer/run.py` и честные числа в `docs/option-scoring.md` (перенос работает на близких вариантах, но не на произвольных новых словах и не при конкуренции со знакомыми вариантами). Режим по умолчанию — `linear`; старые чекпоинты читаются без изменений.
- Флаг `--choice-head` в `eval/report/run.py` и `training/recipe/train_heads.py`.
- Флаг `--loo` в `eval/risk/features.py`: leave-one-question-out проверка переноса риск-модели на **новый** вопрос. Показала, что выигрыш новых признаков — это подстройка под известные вопросы, а не новый сигнал о конкретном решении; разбор и оговорка — в `docs/risk-aware-cascade.md`.

### Changed

- `ErrorRiskModel.from_dict` определяет имена признаков по числу весов, если в файле нет `feature_names`: трёхвесовый `risk.json` без списка признаков больше не падает при загрузке, а читается как модель прежнего формата.
- Оценщик риска `P(ошибка)` (`src/risk.py`) получил три признака к прежним трём: `log_odds_gap` (`ln(p1/p2)` двух лучших исходов), `n_classes` (число исходов) и `noul_logit` (знаковый логит `noul`). На RouterBench при `--train-steps 500` это даёт AURC 0.2633 против 0.3116 у прежней модели на gpt2 (+5.8 п.п. принятой точности при 50% эскалации) и 0.2547 против 0.2625 на hash; на AG News AURC 0.0357 против 0.0509. Это метрика по всем вопросам сразу; проверка `--loo` показала, что выигрыш — **межвопросное упорядочивание**: внутри вопроса и на новом вопросе `confidence` не хуже, а на AG News новые признаки вредят. Числа, оговорки и команда воспроизведения — в `docs/risk-aware-cascade.md`. Модели, обученные на трёх прежних признаках, загружаются и работают в прежней семантике: признаки берутся по именам (`LEGACY_FEATURE_NAMES`).
- Замер состава признаков вынесен в `eval/risk/features.py`; вариант `production` в нём побитово совпадает с `risk_model` из `eval.risk.run`.

## [0.5.0] — 2026-10-16

### Added

- Политика обслуживания необученных голов `DECISION_UNTRAINED` (`allow`/`refuse`/`fallback`/`auto`): не отдавать решения со случайно инициализированных голов. `refuse` отвечает `409 UNTRAINED_HEADS`, `fallback` эскалирует каскад во внешнюю модель.
- Поле `trained` в ответах `POST /decisions` и `POST /decisions/batch` и новый эндпоинт `GET /info` (бэкенд, модальности, устройство, статус голов).
- Risk-aware каскад: эскалация по оценке `P(ошибка)` (`src/risk.py`) с бюджетом ошибок `DECISION_CASCADE_RISK_BUDGET` вместо порога на сырой уверенности (`DECISION_RISK_MODEL_PATH`, по умолчанию `<checkpoint>/risk.json`); причина эскалации — `usage.reason = "risk"`.
- Selective-метрики `eval/calibration/selective.py` (risk–coverage, AURC/eAURC, покрытие при бюджете риска) и честное сравнение `eval/risk/run.py` (локально / порог / бюджет) с обучением оценщика риска (`training/recipe/risk.py`). Методика и честные числа — в `docs/risk-aware-cascade.md`.

## [0.4.0] — 2026-10-14

### Added

- Self-hosted «живой» конкурент `eval/competitors/serve.py`: локальная causal-LM под протоколом SystemOne, отвечает по правдоподобию вариантов (sequence log-likelihood), а не генерацией. Реальные числа зафиксированы в `docs/competitor-benchmark.md`.
- CI-регрессия конвейера бенчмарка (`tests/test_competitors_regression.py`) и офлайн-тесты сервиса на крошечной локальной модели (`tests/test_competitors_live.py`).

### Changed

- Vision-энкодер `ClipVisionEncoder` грузит бэкбон через `AutoModel`/`AutoImageProcessor`, поэтому поддерживает не только CLIP, но и **SigLIP** (`google/siglip-*`) по одному `model_id` (токенизатор не грузится).
- Бренд унифицирован на **decision-cascade**: README, NOTICE, метаданные пакета, заголовок HTTP-API и служебные описания. `SystemOne` остаётся названием внешнего протокола совместимости (Jev/TypeSafe AI); в README добавлен раздел «О названии».

## [0.3.0] — 2026-10-13

### Added

- Публичный decision-датасет **RouterBench**: адаптер `eval/datasets/routerbench.py` (пин ревизии Hugging Face, вопросы `escalate`/`route`/`benefit`), интеграция в отчёт untrained-vs-trained (`eval/report`) и в сравнение с конкурентами (`eval/competitors`), а также свип `--sweep` для кривой «качество/доля эскалаций».
- Гигиена релиза: лицензия Apache-2.0 (`LICENSE`, `NOTICE`), упаковка (`pyproject.toml`, дистрибутив `decision-cascade`, единый `src.__version__`), CI (GitHub Actions: ruff + shellcheck + pytest), этот `CHANGELOG.md` и `SECURITY.md`.
- `pandas` добавлен в зависимости (нужен адаптеру RouterBench).

### Changed

- README: раздел публичной оценки RouterBench; позиционирование уточнено до честной beta вместо «проекта-прототипа».

## [0.2.0] — 2026-10-13

### Added

- Каталог запускаемых примеров `examples/` по сценариям (базовые вызовы, каскад, чат-агент, мультимодальность, интеграции, эксплуатация) с `examples/README.md`.
- Пак весов `v0.2.0-weights.tar.gz` (6 паков: `support-*`/`public-*` × gpt2-family).

### Changed

- README приведён к каталогу примеров и актуализирован под v0.2.0.

## [0.1.0] — 2026-10-13

### Added

- Ядро: энкодеры (`Hash`, transformer, CLIP vision), типизированные головы решений (Noul/Choice/Score), схемы с `SCHEMA_VERSION`, батч-инференс.
- FastAPI-сервер (`/decide`, `/v1/systemone`) и Python SDK/чат-агент.
- Бэкенды: локальные головы, HTTP-прокси (SystemOne), каскад.
- Обучение: SFT, RLCD-калибровка, рецепт обучения голов и публикации весов.
- Оценка: калибровка (ECE/Brier), latency, датасеты (AG News), сравнение с конкурентами, отчёт untrained-vs-trained.
- Деплой: Ubuntu/CentOS + systemd; bootstrap без `sudo`.
- Первый пак весов `v0.1.0-weights.tar.gz`.

[Unreleased]: https://github.com/slavabars/decision-cascade/compare/v1.16.4...HEAD
[1.16.4]: https://github.com/slavabars/decision-cascade/compare/v1.16.3...v1.16.4
[1.16.3]: https://github.com/slavabars/decision-cascade/compare/v1.16.2...v1.16.3
[1.16.2]: https://github.com/slavabars/decision-cascade/compare/v1.16.1...v1.16.2
[1.16.1]: https://github.com/slavabars/decision-cascade/compare/v1.16.0...v1.16.1
[1.16.0]: https://github.com/slavabars/decision-cascade/compare/v1.15.1...v1.16.0
[1.15.1]: https://github.com/slavabars/decision-cascade/compare/v1.15.0...v1.15.1
[1.15.0]: https://github.com/slavabars/decision-cascade/compare/v1.14.0...v1.15.0
[1.14.0]: https://github.com/slavabars/decision-cascade/compare/v1.13.0...v1.14.0
[1.13.0]: https://github.com/slavabars/decision-cascade/compare/v1.12.0...v1.13.0
[1.12.0]: https://github.com/slavabars/decision-cascade/compare/v1.11.0...v1.12.0
[1.11.0]: https://github.com/slavabars/decision-cascade/compare/v1.10.0...v1.11.0
[1.10.0]: https://github.com/slavabars/decision-cascade/compare/v1.9.0...v1.10.0
[1.9.0]: https://github.com/slavabars/decision-cascade/compare/v1.8.0...v1.9.0
[1.8.0]: https://github.com/slavabars/decision-cascade/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/slavabars/decision-cascade/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/slavabars/decision-cascade/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/slavabars/decision-cascade/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/slavabars/decision-cascade/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/slavabars/decision-cascade/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/slavabars/decision-cascade/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/slavabars/decision-cascade/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/slavabars/decision-cascade/compare/v0.16.0...v1.0.0
[0.16.0]: https://github.com/slavabars/decision-cascade/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/slavabars/decision-cascade/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/slavabars/decision-cascade/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/slavabars/decision-cascade/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/slavabars/decision-cascade/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/slavabars/decision-cascade/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/slavabars/decision-cascade/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/slavabars/decision-cascade/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/slavabars/decision-cascade/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/slavabars/decision-cascade/releases/tag/v0.7.0
[0.6.0]: https://github.com/slavabars/decision-cascade/releases/tag/v0.6.0
[0.4.0]: https://github.com/slavabars/decision-cascade/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/slavabars/decision-cascade/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/slavabars/decision-cascade/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/slavabars/decision-cascade/releases/tag/v0.1.0
