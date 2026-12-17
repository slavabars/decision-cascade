# Примеры

Готовые скрипты «на все случаи». Большинство работают **в процессе, без сервера и без скачивания моделей** (детерминированный hash-энкодер), поэтому запускаются мгновенно. Все команды выполняются из корня репозитория.

> По умолчанию головы необучены: числа демонстрируют конвейер, а не качество
> решений. Для реального качества обучите головы (`training/`) или возьмите пак
> весов — см. `ops/weight_pack.py`.

Общие хелперы примеров — `_common.py` (сборка сервиса, наборы вопросов, печать, JSONL/CSV). Примеры подключают его как `from examples._common import ...`.

Условные обозначения: **Сервер** — нужен ли запущенный API (`uvicorn …`), или пример поднимает его сам, или обходится без него (in-process).

---

## Быстрый старт

### `quickstart/hello.py` — сервер: нет

Минимальный вход: одно текстовое состояние и шесть вопросов всех трёх типов (`noul` / `choice` / `score`), посчитанных in-process. Ничего скачивать не нужно.

```bash
.venv/bin/python examples/quickstart/hello.py
```

Печатает исходное состояние и человекочитаемый блок решений: для `noul` — вероятность и уверенность, для `choice` — выбор и распределение по опциям, для `score` — балл и распределение по уровням.

### `quickstart/quickstart.sh` — сервер: поднимает сам

Полный HTTP-цикл: запускает `uvicorn`, ждёт готовности, делает `POST /decisions` по трём вопросам, печатает JSON и останавливает сервер. Удобно как первая проверка, что окружение собрано.

```bash
bash examples/quickstart/quickstart.sh
```

Переменные: `PYTHON` (по умолчанию `.venv/bin/python`), `PORT` (`8000`), `MODEL_ID` (если задать — поднимет сервер с реальным энкодером).

### `quickstart/http_client.py` — сервер: да

Работа с сервисом через Python SDK (`DecisionClient`): те же шесть вопросов разного типа, но по сети. Показывает, как получить решения и напечатать вероятности по каждой опции.

```bash
.venv/bin/python -m uvicorn api.server.main:app --port 8000
.venv/bin/python examples/quickstart/http_client.py
```

Печатает разбор обращения (команда, причина, накал, эскалация, риск оттока) и `schema_version` ответа.

---

## Батчи и данные

### `batch/inprocess_batch.py` — сервер: нет

Батч `DecisionService.decide_many`: много обращений за один прогон энкодера, без HTTP. Печатает компактную таблицу `id / команда / срочность / накал / эскалация` и затраченное время.

```bash
.venv/bin/python examples/batch/inprocess_batch.py --n 8
```

Флаги: `--n` (число обращений), `--seed`.

### `batch/csv_triage.py` — сервер: нет

Готовая ETL: читает CSV с колонкой текста, прогоняет все строки одним батчем и дописывает колонки с решениями (`команда/срочность/эскалация/накал`). Без `--input` генерирует демонстрационную выгрузку.

```bash
.venv/bin/python examples/batch/csv_triage.py --n 20
.venv/bin/python examples/batch/csv_triage.py --input tickets.csv --output out.csv
```

Флаги: `--input`, `--output` (по умолчанию `data/examples/triage.csv`), `--text-column` (`text`), `--n`, `--seed`.

### `batch/jsonl_batch.py` — сервер: да

Серверный батч через `POST /decisions/batch`: строки JSONL `{"id","state"}` отправляются чанками (до 256 за запрос), результат пишется в JSONL с решениями.

```bash
.venv/bin/python -m uvicorn api.server.main:app --port 8000
.venv/bin/python examples/batch/jsonl_batch.py --n 10
```

Флаги: `--base-url`, `--input`, `--output` (`data/examples/batch.jsonl`), `--n`, `--seed`.

---

## Протокол SystemOne

### `protocol/systemone.sh` — сервер: поднимает сам

`POST /v1/systemone` — тот же протокол, что у Clef/Clef-Flash, vLLM, SGLang. Показывает вопросы, заданные только через `criteria` (опции/уровни выводятся автоматически), и типизированную ошибку `MODALITY_NOT_SUPPORTED` при передаче `images`, которую локальный текстовый бэкенд не поддерживает.

```bash
bash examples/protocol/systemone.sh
```

### `protocol/systemone_client.py` — сервер: да

Минимальный клиент протокола на голом `httpx` (без нашего SDK) — класс `SystemOneClient`. Тем же кодом вызывается и наш сервер, и внешняя модель: достаточно поменять `--base-url` и `--model`.

```bash
.venv/bin/python -m uvicorn api.server.main:app --port 8000
.venv/bin/python examples/protocol/systemone_client.py
.venv/bin/python examples/protocol/systemone_client.py --base-url http://127.0.0.1:30000 --model clef-flash
```

Флаги: `--base-url`, `--model`.

### `protocol/gateway.sh` — сервер: поднимает сам

Шлюз `DECISION_BACKEND=http`: поднимает «внешний» сервис (порт 8001) и наш сервер как шлюз (8000), который проксирует к нему. Показывает, как подключить любую внешнюю SystemOne-модель, не меняя протокол.

```bash
bash examples/protocol/gateway.sh
```

Переменные: `UPSTREAM_PORT` (`8001`), `GATEWAY_PORT` (`8000`).

---

## Каскады

### `cascade/hash_to_llm.py` — сервер: нет

Двухуровневый каскад in-process на `CascadeBackend`: дешёвый локальный бэкенд решает всё уверенно, остальное эскалируется в fallback. Роль «LLM» играет заглушка `StubFallback` — она считает вызовы. Показывает `usage.escalated`.

```bash
.venv/bin/python examples/cascade/hash_to_llm.py --threshold 0.6
```

Флаги: `--threshold` (порог уверенности), `--seed`. В продакшене fallback — это `HttpSystemOneBackend` (см. `protocol/gateway.sh`).

### `cascade/risk_aware.py` — сервер: нет

Risk-aware каскад `RiskAwareCascadeBackend`: эскалация не по порогу уверенности, а по оценке `P(ошибка)` относительно **бюджета ошибок**. Оценщик риска обучается прямо в примере на синтетическом отложенном наборе (полностью офлайн). В конце пример показывает few-shot: как размеченные примеры подключают риск-модель к конкретному вопросу (в сервисе — `POST /v1/feedback`).

```bash
.venv/bin/python examples/cascade/risk_aware.py --budget 0.3
```

Флаги: `--budget` (доля допустимых локальных ошибок), `--threshold` (для сравнения). Методика и честные числа — в `docs/risk-aware-cascade.md`.

### `cascade/client_fallback.py` — сервер: да (два)

Клиентский каскад: запрашивает primary, считает минимальную уверенность по ответам и, если она ниже порога, повторяет запрос к fallback. Полезно, когда primary и fallback разнородны (наш сервер + внешний LLM).

```bash
.venv/bin/python -m uvicorn api.server.main:app --port 8000
.venv/bin/python -m uvicorn api.server.main:app --port 8001
.venv/bin/python examples/cascade/client_fallback.py --fallback http://localhost:8001
```

Флаги: `--primary`, `--fallback`, `--threshold`.

### `cascade/server_cascade.sh` — сервер: поднимает сам

Серверный каскад: апстрим (8001) + каскадный сервер (8000) с порогом. Низко­ уверенные вопросы каскад эскалирует сам, ответ содержит `usage.escalated`.

```bash
bash examples/cascade/server_cascade.sh
```

Переменные: `UPSTREAM_PORT` (`8001`), `CASCADE_PORT` (`8000`), `THRESHOLD` (`0.9`).

---

## Vision / мультимодальность

### `vision/make_sample_images.py` — сервер: нет

Генерирует синтетические изображения (фигуры разных цветов/типов) и манифест `manifest.jsonl` с метками. Материал для остальных vision-примеров.

```bash
.venv/bin/python examples/vision/make_sample_images.py --n 8
```

Флаги: `--n`, `--out` (`data/examples/vision/images`), `--seed`.

### `vision/image_single.py` — сервер: нет

Одно изображение → решения: текст состояния и картинка идут в один запрос, признаки сливаются с весом `media_weight`. Если файла нет — сгенерирует его.

```bash
.venv/bin/python examples/vision/image_single.py
.venv/bin/python examples/vision/image_single.py --image shot.png --weight 0.8
```

Флаги: `--image`, `--weight`. По умолчанию `HashVisionEncoder` (офлайн); CLIP включается переменной `DECISION_VISION_MODEL_ID` на стороне сервера.

### `vision/image_folder.py` — сервер: нет

Пакетная обработка папки PNG: решения по каждому файлу плюс агрегат (распределение по типу и число «критичных»). При пустой папке изображения генерируются автоматически.

```bash
.venv/bin/python examples/vision/image_folder.py
```

Флаги: `--dir`, `--weight`, `--seed`, `--show-first` (сколько файлов распечатать подробно).

### `vision/video_frames.py` — сервер: нет

Видео → кадры: из картинок собирается псевдо-клип, запрос передаёт `videos` и `media_kwargs={"max_frames": N}`. Показывает, как обрабатывать видеопоток (`HashVisionEncoder`; CLIP поддерживает только изображения).

```bash
.venv/bin/python examples/vision/video_frames.py
```

Флаги: `--dir`, `--clip`, `--frames` (число кадров), `--weight`.

### `vision/vision_offline.py` — сервер: нет

Минимум по мультимодальности: список модальностей сервиса и влияние `media_weight` (`0.0` / `0.5` / `1.0`) на ответ. Детерминированно, без сети — годится для тестов и CI.

```bash
.venv/bin/python examples/vision/vision_offline.py
```

---

## Интеграции

### `integrations/chat_agent.py` — сервер: да

Интеграция решений в чат-агента через SDK + `route_ticket`: по типизированным решениям выбираются команда, приоритет, эскалация и тон ответа. При `--fallback` включён клиентский каскад — низкоуверенное обращение переспрашивает внешний SystemOne-сервис.

```bash
.venv/bin/python -m uvicorn api.server.main:app --port 8000
.venv/bin/python examples/integrations/chat_agent.py
.venv/bin/python examples/integrations/chat_agent.py --fallback http://remote:8080
```

Флаги: `--base-url`, `--fallback`.

### `integrations/telegram_bot.py` — сервер: нет

Telegram-бот: long polling `getUpdates`, ответ формируется решениями in-process, отправляется `sendMessage`. Без токена запускается dry-run на демо-сообщении (наружу ничего не уходит).

```bash
.venv/bin/python examples/integrations/telegram_bot.py
TELEGRAM_BOT_TOKEN=... .venv/bin/python examples/integrations/telegram_bot.py --max-updates 5
```

Флаги: `--token` (или env `TELEGRAM_BOT_TOKEN`), `--max-updates` (`0` — бесконечно).

### `integrations/discord_bot.py` — сервер: нет

Ответ в канал Discord через REST (без websocket-зависимостей). Без токена и канала — dry-run; с `--send` реально отправляет сообщение.

```bash
.venv/bin/python examples/integrations/discord_bot.py
DISCORD_BOT_TOKEN=... DISCORD_CHANNEL_ID=... .venv/bin/python examples/integrations/discord_bot.py --send
```

Флаги: `--token`, `--channel` (или env `DISCORD_BOT_TOKEN`, `DISCORD_CHANNEL_ID`), `--send`.

### `integrations/slack_app.py` — сервер: нет / `--serve`

Слэш-команда `/triage` на FastAPI: тело (form-urlencoded) разбирается стандартным `urllib.parse`, ответ формируется решениями. Без `--serve` — демо через `TestClient`.

```bash
.venv/bin/python examples/integrations/slack_app.py           # демо
.venv/bin/python examples/integrations/slack_app.py --serve   # uvicorn :8000
```

Флаги: `--serve`, `--port`. URL команды в Slack: `https://<host>/slack/triage`. Для `--serve` обязателен `SLACK_SIGNING_SECRET`: пример проверяет `X-Slack-Signature` и timestamp; демо без `--serve` работает через `TestClient` без секрета.

### `integrations/webhook_fastapi.py` — сервер: нет

Готовый `APIRouter` (`/decisions/analyze`), который подключается к любому своему FastAPI-приложению через `app.include_router(decision_router)`. Демо — через `TestClient`.

```bash
.venv/bin/python examples/integrations/webhook_fastapi.py
```

### `integrations/openai_tools.py` — сервер: нет

Решения как инструмент (function calling): JSON-схема `analyze_ticket`, симуляция tool-call от «модели», выполнение и результат в формате tool-сообщения. Годится как точка входа для OpenAI/Anthropic/LangChain.

```bash
.venv/bin/python examples/integrations/openai_tools.py
```

### `integrations/email_triage.py` — сервер: нет

Письмо → карточка триажа: команда, приоритет, эскалация, тон, накал, риск оттока, черновик ответа и обоснование.

```bash
.venv/bin/python examples/integrations/email_triage.py
.venv/bin/python examples/integrations/email_triage.py --subject "Двойное списание" --body "Верните деньги"
```

Флаги: `--subject`, `--body`.

### `integrations/support_copilot.py` — сервер: нет

Карточка рабочего места агента поддержки: маршрут, предлагаемый макрос ответа, следующие шаги (эскалация, business-critical, риск оттока) и черновик.

```bash
.venv/bin/python examples/integrations/support_copilot.py
```

### `integrations/moderation.py` — сервер: нет

Модерация контента на своём наборе вопросов (токсичность / категория / серьёзность) → действие `allow` / `review` / `block`. Показывает, как заменять вопросы под задачу. В конце — пометка про необученные головы.

```bash
.venv/bin/python examples/integrations/moderation.py
```

### `integrations/sentiment_router.py` — сервер: нет

Маршрутизация по тональности и срочности → очередь (`VIP-эскалация`, старшая линия, обычная линия, запрос отзыва). Ещё один способ связать решения с действием.

```bash
.venv/bin/python examples/integrations/sentiment_router.py
```

---

## Эксплуатация и веса

### `ops/local_heads.py` — сервер: нет

In-process работа без HTTP плюс сохранение и загрузка голов: `save_heads` пишет чекпоинт, новый сервис подхватывает его из каталога (сид уже не влияет).

```bash
.venv/bin/python examples/ops/local_heads.py
```

Флаги: `--dir` (`data/examples/heads`).

### `ops/option_transfer.py` — сервер: нет

Голова выбора option-scoring: оценка вариантов общим скорером по их текстовым эмбеддингам, поэтому набор вариантов подменяется **без переобучения**. Обучает голову на трёх вариантах, затем подменяет набор на два невиданных теми же весами и печатает обе точности. Для офлайн-прогона достаточно `--encoder hash` (по умолчанию), семантический эффект — на реальной модели.

```bash
.venv/bin/python examples/ops/option_transfer.py
.venv/bin/python examples/ops/option_transfer.py --encoder openai-community/gpt2 --dim 768
```

Флаги: `--encoder` (`hash` / model_id), `--dim`, `--train-steps`, `--lr`, `--n-per-label`. Методика и границы переноса — в `docs/option-scoring.md`.

### `ops/weight_pack.py` — сервер: нет

Запуск с обученным паком весов: реальный трансформер-энкодер + обученные головы, заданные явно (`encoder + checkpoint_dir`). Если пака нет — печатает подсказку, как его получить, и завершается успешно.

```bash
.venv/bin/python examples/ops/weight_pack.py
.venv/bin/python examples/ops/weight_pack.py --pack checkpoints/packs/public-gpt2 --model openai-community/gpt2 --dim 768
```

Флаги: `--pack`, `--model`, `--dim`, `--device`, `--dtype`, `--kind`. Паки — из релиза `v0.2.0` (см. README).

### `ops/device_select.py` — сервер: нет

Выбор устройства и типа вычислений: `resolve_device` / `resolve_dtype` / `check_dtype_device` (та же логика, что в сервере) и замер кодирования небольшого батча.

```bash
.venv/bin/python examples/ops/device_select.py
.venv/bin/python examples/ops/device_select.py --device cuda --dtype bfloat16
```

Флаги: `--device` (`auto` / `cpu` / `cuda` / `cuda:0` / `mps`), `--dtype` (`float32` / `float16` / `bfloat16`), `--n`.

### `ops/health_check.sh` — сервер: поднимает сам

Проверка живости: поднимает сервер, ждёт готовности, проверяет `/openapi.json` и делает smoke-запрос к `/decisions`. Возвращает ненулевой код, если сервер не ответил — удобно для CI и мониторинга.

```bash
bash examples/ops/health_check.sh
```

Переменные: `PYTHON` (`.venv/bin/python`), `PORT` (`8000`).

---

## Игры

### `games/chess/` — сервер: нет (нужен бинарник Stockfish)

Партия в шахматы, где движок предлагает три лучших хода, а **обученная голова решает, когда быстрому просчёту нельзя верить** и нужен глубокий. Ход — это типизированное решение (`Choice` из кандидатов), а не текст.

```bash
bash examples/games/chess/fetch_engine.sh            # Stockfish в .tools/, без sudo
.venv/bin/pip install "decision-cascade[games]"      # python-chess для доски

.venv/bin/python -m examples.games.chess.dataset --engine .tools/stockfish --out-dir data/chess
.venv/bin/python -m training.recipe.train_heads --specs chess --dataset data/chess \
  --encoder hash --dim 256 --out-dir checkpoints/packs/chess
.venv/bin/python -m examples.games.chess.evaluate --pack checkpoints/packs/chess --data data/chess
.venv/bin/python -m examples.games.chess.play --engine .tools/stockfish \
  --pack checkpoints/packs/chess --skill 0
```

Честная рамка: это не «мы научили модель играть в шахматы». Движок играет сильнее нас; наш вклад — слой решений над его кандидатами: сколько думать и когда рискнуть. Подробности, числа и ограничения — в `games/chess/README.md`.

### `games/maze/` — сервер: нет

Своя аркада в духе Pac-Man: призраки, точки, энергайзеры. Голова `need_deep` предсказывает, что жадный шаг к точке закончится потерей жизни, и только тогда включает осторожный маршрут. Это вторая половина истории: в шахматах решалась цена хода, здесь — риск в реальном времени.

```bash
.venv/bin/python -m examples.games.maze.dataset --out data/maze/maze.jsonl
.venv/bin/python -m examples.games.maze.train \
  --data data/maze/maze.jsonl --out checkpoints/packs/maze
.venv/bin/python -m examples.games.maze.evaluate --pack checkpoints/packs/maze
.venv/bin/python -m examples.games.maze.play --pack checkpoints/packs/maze --seed 3
```

Каскад при пороге 0.3 собирает 95% очков осторожной политики, тратя 42% эскалаций. Числа, запись и ограничения — в `games/maze/README.md`.

### `games/dino/` — сервер: нет

Chrome Dinosaur Game в браузере: голова `action` выбирает `run` / `jump` / `duck`, а при уверенности ниже 0.999 включается симулятор, который перебирает действия на 40 кадров вперёд. Максимальная скорость поднята до 25, ночь и спавн исправлены; запись — `games/dino/demo.gif`. Обученные головы лежат в релизе [`dino-v1`](https://github.com/slavabars/decision-cascade/releases/tag/dino-v1) и скачиваются скриптом быстрого старта.

```bash
.venv/bin/pip install "decision-cascade[dino]"
bash examples/games/dino/quickstart.sh   # проверит/скачает головы и откроет игру
bash examples/games/dino/fetch_heads.sh  # только скачать головы
```

Полный цикл (если переобучать головы или пересобирать запись):

```bash
.venv/bin/python -m examples.games.dino.dataset --out data/dino/dino.jsonl
.venv/bin/python -m examples.games.dino.train \
  --data data/dino/dino.jsonl --out checkpoints/packs/dino
.venv/bin/python -m examples.games.dino.play_sim --pack checkpoints/packs/dino --episodes 10
.venv/bin/python -m examples.games.dino.play_browser \
  --pack checkpoints/packs/dino --start-speed 25 --duration 120
bash examples/games/dino/record.sh
```

В симуляторе со старта 25 — 0 падений за 5×5000 кадров и 29% эскалаций; в браузере за 120 секунд — счёт 4490 без падений. Числа, данные и ограничения — в `games/dino/README.md`.

### `games/snake/` — сервер: нет

Классическая змейка на поле 10×10: тело держится дугой вдоль гамильтонова цикла, а голова `need_safe` решает, когда жадный срез к еде расходится с безопасным ходом и нужно идти по циклу. Победа — доесть всё поле (97 яблок); жадная политика гибнет на 23 яблоках. Обученные головы лежат в релизе [`snake-v1`](https://github.com/slavabars/decision-cascade/releases/tag/snake-v1) и скачиваются скриптом быстрого старта.

```bash
bash examples/games/snake/quickstart.sh   # проверит/скачает головы и запустит партию
bash examples/games/snake/fetch_heads.sh  # только скачать головы
```

Полный цикл (если переобучать головы или пересобирать запись):

```bash
.venv/bin/python -m examples.games.snake.dataset --out data/snake/snake.jsonl
.venv/bin/python -m examples.games.snake.train \
  --data data/snake/snake.jsonl --out checkpoints/packs/snake
.venv/bin/python -m examples.games.snake.evaluate --pack checkpoints/packs/snake
.venv/bin/python -m examples.games.snake.play --pack checkpoints/packs/snake --seed 1005
bash examples/games/snake/record.sh
```

Каскад при пороге 0.1 доедает поле на 20/20 партий вне датасета, тратя 41% эскалаций; безопасная политика — 100%. Размер поля задаётся `--size WxH` (чётная высота). Числа, запись и ограничения — в `games/snake/README.md`.

---

## Smoke-проверка

Быстрая проверка, что примеры действительно запускаются (offline-примеры выполняются в процессе, сетевые — через `--help`):

```bash
.venv/bin/python -m pytest tests/test_examples.py -q
```
