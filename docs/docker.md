# Docker

**Русский** · [English](en/docker.md)

Образ поднимает HTTP API на CPU с hash-энкодером по умолчанию: без скачивания модели, без GPU и без весов внутри. Собирается из git-тега, поэтому версия образа совпадает с версией пакета.

## Быстрый старт

```bash
docker run --rm -p 8000:8000 slavabars/decision-cascade:1.16.3
curl -fsS http://127.0.0.1:8000/health
curl -fsS -X POST http://127.0.0.1:8000/decisions \
  -H 'content-type: application/json' \
  -d '{"state":"Не приходит выплата Stripe третьи сутки","questions":{"срочность":{"type":"noul","instructions":"Клиент сигнализирует о срочности"}}}'
```

Теги: точная версия (`1.16.3`), `major.minor` (`1.16`) и `latest`. `latest` и `major.minor` двигаются только по git-тегу, не при ручном запуске.

## Веса

В образе нет чекпоинтов. Два способа подключить:

```bash
# 1. Локальный каталог паков (только чтение).
docker run --rm -p 8000:8000 \
  -v "$PWD/checkpoints/packs/public-gpt2:/packs:ro" \
  -e DECISION_CHECKPOINT_DIR=/packs \
  slavabars/decision-cascade:1.16.3

# 2. Скачать с Hugging Face при старте (нужна сеть; для закрытых репозиториев — HF_TOKEN).
docker run --rm -p 8000:8000 \
  -e DECISION_PACK_REPO=slavabars/decision-cascade-packs@v1.5.0 \
  slavabars/decision-cascade:1.16.3
```

Пак должен соответствовать энкодеру. У hash-энкодера паков нет; чтобы использовать реальный энкодер, задайте `DECISION_MODEL_ID`:

```bash
docker run --rm -p 8000:8000 \
  -e DECISION_MODEL_ID=openai-community/gpt2 \
  -e DECISION_DEVICE=cpu \
  -e DECISION_PACK_REPO=slavabars/decision-cascade-packs@v1.5.0 \
  slavabars/decision-cascade:1.16.3
```

Модель и паки кэшируются в `/app/.cache`; смонтируйте том, чтобы не качать их при каждом рестарте.

## Настройка

| Переменная | Значение в образе | Назначение |
| --- | --- | --- |
| `DECISION_DEVICE` | `cpu` | `cpu`, `cuda`, `cuda:N`, `mps` (для GPU нужен CUDA-образ и CUDA-сборка torch) |
| `DECISION_DTYPE` | `float32` | dtype энкодера |
| `DECISION_MODEL_ID` | не задана | id энкодера на HF; без неё работает hash-энкодер |
| `DECISION_CHECKPOINT_DIR` | `/app/checkpoints` | каталог паков |
| `DECISION_UNTRAINED` | `allow` | отдавать решения без обученного пака; в продакшене — `refuse` |
| `DECISION_PACK_REPO` | не задана | `owner/repo@revision`; скачивание и проверка паков при старте |
| `DECISION_PACK_CACHE` | `/app/.cache/packs` | кэш паков |
| `DECISION_API_TOKEN` | не задана | bearer-токен API, если включён |

Остальные `DECISION_*` работают как при обычной установке: см. [deploy.md](deploy.md) и [observability.md](observability.md).

## Что внутри

- Python 3.11, CPU-only torch, FastAPI/uvicorn, CLI `decision` и алиас `decision-cascade`;
- пакеты `src/`, `api/`, `eval/`, `training/` из тега;
- без датасетов, чекпоинтов, тестов, документации и тренировочных зависимостей (`trl`, `datasets`, `peft`, `accelerate`, `pytest`, `ruff`).

Поэтому `decision eval` и `decision train` в образе недоступны: запускайте их из полной установки или производного образа.

## Сборка локально

```bash
docker build --build-arg VERSION="$(.venv/bin/python -c 'import src; print(src.__version__)')" \
  -t slavabars/decision-cascade:dev .
```

Контейнер работает под непривилегированным пользователем `decision`, healthcheck — `GET /health`. CI публикует образ на каждый тег `v*` после smoke-теста `/decisions`.
