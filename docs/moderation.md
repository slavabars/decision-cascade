# Модерация: новый синтетический домен

**Русский** · [English](en/moderation.md)

Домен `moderation` показывает маршрутизацию сообщений: категория, действие, нужен ли человек и насколько нарушение серьёзное. Генератор (`eval/datasets/moderation_dataset.py`) синтетический, тексты намеренно мягкие. Это **не** датасет токсичности и не готовый модератор: домен проверяет рецепт и пайплайн, а реальную безопасность нужно мерить на своей разметке.

## Вопросы

| Вопрос | Тип | Что означает |
| --- | --- | --- |
| `category` | `choice`: `safe`, `spam`, `harassment`, `adult` | тип контента |
| `action` | `choice`: `allow`, `flag`, `remove`, `escalate` | что делать |
| `needs_review` | `noul` | нужен ли человек-модератор |
| `severity` | `score`: `none`, `low`, `medium`, `high` | серьёзность нарушения |

Правила меток:

- `safe` → `allow`, без ревью, `none`;
- `spam` → `remove`, без ревью, `low`;
- `harassment` → `escalate`, ревью, `medium`/`high`;
- `adult` → `remove`, ревью, `medium`.

Около 12% сообщений обезличены («Please review this post…»), поэтому метка не читается по одному слову — это честная часть ошибки модели.

## Обучение и калибровка

```bash
DECISION_DEVICE=cuda DECISION_MAX_LENGTH=256 \
.venv/bin/python -m training.recipe.train_heads --specs moderation \
  --generate 4000 --encoder openai-community/gpt2 --dim 768 \
  --train-steps 500 --rlcd-steps 200 --seed 0 \
  --out-dir checkpoints/packs/moderation-gpt2

DECISION_DEVICE=cuda DECISION_MAX_LENGTH=256 \
.venv/bin/python -m training.recipe.calibrate_temperature --specs moderation \
  --limit 4000 --encoder openai-community/gpt2 --dim 768 \
  --checkpoint-dir checkpoints/packs/moderation-gpt2 --seed 0
```

## Замер (gpt2, 124M, RTX 5060 Ti)

n=800 test, после калибровки:

| Вопрос | Accuracy | Brier | ECE |
| --- | ---: | ---: | ---: |
| `category` | 0.916 | 0.102 | 0.030 |
| `action` | 0.940 | 0.085 | 0.036 |
| `needs_review` | 0.934 | 0.037 | 0.033 |
| `severity` | 0.785 | 0.284 | 0.112 |
| **overall** | **0.894** | — | — |

Температура заметно снизила ECE: `severity` 0.215 → 0.112, `category` 0.076 → 0.030; accuracy не изменилась.

## Запуск

```bash
DECISION_MODEL_ID=openai-community/gpt2 DECISION_FEATURE_DIM=768 \
DECISION_MAX_LENGTH=256 \
DECISION_CHECKPOINT_DIR=checkpoints/packs/moderation-gpt2 \
  .venv/bin/python -m uvicorn api.server.main:app --port 8000
```

`state` — текст сообщения; для продакшена добавьте политику: `action = remove` или `escalate` не выполнять автоматически без второго сигнала, `needs_review = 1` — в очередь модераторов.

## Ограничения

- 0.894 — проверка рецепта на шаблонах, а не качество на реальном контенте; настоящая модерация требует размеченных данных, оценки по классам и анализа ложных срабатываний.
- `severity` — самый шумный вопрос (0.785): у `safe`/`spam`/`adult` severity почти константа, а `harassment` делится на medium/high.
- Не используйте пак как единственный фильтр безопасности: это сигнал для маршрутизации, а не замена правилам и человеку.
