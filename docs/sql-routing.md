# SQL-маршрутизация: новый синтетический домен

**Русский** · [English](en/sql-routing.md)

Домен `sql` показывает, как маршрутизировать SQL-запросы по типизированным решениям: операция, форма запроса, нужен ли человек и насколько запрос разрушителен. Генератор (`eval/datasets/sql_dataset.py`) синтетический: SQL собирается по шаблонам, а метки выводимы из синтаксиса. Это проверка рецепта и пака, а не качество на реальных логах.

## Вопросы

| Вопрос | Тип | Что означает |
| --- | --- | --- |
| `operation` | `choice`: `select`, `insert`, `update`, `delete` | что делает запрос |
| `complexity` | `choice`: `simple`, `aggregate`, `join`, `window` | форма запроса |
| `needs_review` | `noul` | нужен ли человек до выполнения |
| `risk` | `score`: `safe`, `read`, `write`, `destructive` | насколько запрос опасен |

Правила меток:

- `needs_review = 1` для любого `DELETE` и для записи без `WHERE` (`risk = destructive`);
- `risk`: `SELECT` с `WHERE` и `LIMIT` — `safe`, остальные `SELECT` — `read`, `INSERT`/`UPDATE` с `WHERE` — `write`, `DELETE`/запись без `WHERE` — `destructive`;
- `complexity` для записи — `simple`, для `SELECT` — по шаблону.

## Обучение и калибровка

```bash
DECISION_DEVICE=cuda DECISION_MAX_LENGTH=256 \
.venv/bin/python -m training.recipe.train_heads --specs sql \
  --generate 4000 --encoder openai-community/gpt2 --dim 768 \
  --train-steps 500 --rlcd-steps 200 --seed 0 \
  --out-dir checkpoints/packs/sql-gpt2

DECISION_DEVICE=cuda DECISION_MAX_LENGTH=256 \
.venv/bin/python -m training.recipe.calibrate_temperature --specs sql \
  --limit 4000 --encoder openai-community/gpt2 --dim 768 \
  --checkpoint-dir checkpoints/packs/sql-gpt2 --seed 0
```

## Замер (gpt2, 124M, RTX 5060 Ti)

n=800 test, после калибровки:

| Вопрос | Accuracy | Brier | ECE |
| --- | ---: | ---: | ---: |
| `operation` | 1.000 | 0.000 | 0.000 |
| `complexity` | 1.000 | 0.000 | 0.000 |
| `needs_review` | 1.000 | 0.000 | 0.000 |
| `risk` | 1.000 | 0.000 | 0.000 |
| **overall** | **1.000** | — | — |

Идеальные числа здесь ожидаемы: операция и форма запроса написаны в самом SQL, а генератор не добавляет неоднозначности. Температура осталась 1.0 — калибровать нечего.

## Запуск

```bash
DECISION_MODEL_ID=openai-community/gpt2 DECISION_FEATURE_DIM=768 \
DECISION_MAX_LENGTH=256 \
DECISION_CHECKPOINT_DIR=checkpoints/packs/sql-gpt2 \
  .venv/bin/python -m uvicorn api.server.main:app --port 8000
```

`state` — текст SQL-запроса, `questions` — четыре вопроса выше. Для маршрутизации в проде добавьте политику: `risk = destructive` или `needs_review = 1` — запрет автоматического выполнения, `read` — отдельный пул только для чтения.

## Ограничения

- 1.000 — это проверка конвейера на шаблонах, а не качество на реальных запросах; реальные логи содержат ORM-обёртки, неявные подзапросы и комментарии.
- Для своего домена возьмите размеченные логи (операция, форма, риск) и оставьте те же вопросы/сплиты; рецепт и калибровка не меняются.
- `needs_review` сильно коррелирует с `operation`/`risk`; на реальных данных правила ревью стоит задать отдельно от модели.
