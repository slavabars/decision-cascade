# Email-триаж: новый синтетический домен

**Русский** · [English](en/email-triage.md)

Домен `email` показывает, как добавить свой набор вопросов и обучить под него головы тем же рецептом, что `support`/AG News/RouterBench. Это **синтетический** генератор писем, а не публичный датасет: он проверяет конвейер, рецепт и метрики, но не заменяет разметку на реальной почте.

## Вопросы

| Вопрос | Тип | Что означает |
| --- | --- | --- |
| `priority` | `choice`: `low`, `normal`, `high`, `urgent` | насколько письмо срочное |
| `category` | `choice`: `billing`, `technical`, `account`, `spam` | какая очередь должна обработать |
| `needs_reply` | `noul` | ждёт ли отправитель ответа человека |
| `sentiment` | `score`: `positive`, `neutral`, `negative`, `angry` | тон письма |

Генератор (`eval/datasets/email_dataset.py`) строит письмо из латентных переменных и добавляет ключевые слова, коррелирующие с метками. Чтобы домен не был тривиальным keyword matching, около 20% писем получают обезличенную категорию/срочность, 10% — нейтральный тон и 10% — общую тему; метка при этом остаётся латентной. `spam` никогда не требует ответа.

## Обучение и калибровка

```bash
# 4000 писем -> train/val/test 60/20/20
DECISION_DEVICE=cuda DECISION_MAX_LENGTH=256 \
.venv/bin/python -m training.recipe.train_heads --specs email \
  --generate 4000 --encoder openai-community/gpt2 --dim 768 \
  --train-steps 500 --rlcd-steps 200 --seed 0 \
  --out-dir checkpoints/packs/email-gpt2

DECISION_DEVICE=cuda DECISION_MAX_LENGTH=256 \
.venv/bin/python -m training.recipe.calibrate_temperature --specs email \
  --limit 4000 --encoder openai-community/gpt2 --dim 768 \
  --checkpoint-dir checkpoints/packs/email-gpt2 --seed 0
```

## Замер (gpt2, 124M, RTX 5060 Ti)

n=800 test, после калибровки температуры:

| Вопрос | Accuracy | Brier | ECE |
| --- | ---: | ---: | ---: |
| `priority` | 0.794 | 0.300 | 0.085 |
| `category` | 0.976 | 0.040 | 0.012 |
| `needs_reply` | 1.000 | 0.00004 | 0.003 |
| `sentiment` | 0.931 | 0.139 | 0.070 |
| **overall** | **0.925** | — | — |

Температура снизила ECE `priority` с 0.185 до 0.085 и `category` с 0.021 до 0.012; для `sentiment` гейт «не навреди» её отклонил, для `needs_reply` она осталась 1.0. Accuracy не изменилась.

## Запуск

```bash
DECISION_MODEL_ID=openai-community/gpt2 DECISION_FEATURE_DIM=768 \
DECISION_MAX_LENGTH=256 \
DECISION_CHECKPOINT_DIR=checkpoints/packs/email-gpt2 \
  .venv/bin/python -m uvicorn api.server.main:app --port 8000
```

Запрос — как обычно: `state` — тема и тело письма, `questions` — четыре вопроса выше. Если `DECISION_CHECKPOINT_DIR` указывает на каталог с паками, сервис выберет `email-gpt2` по подписи вопросов и не перепутает с другими доменами.

## Ограничения

- Набор синтетический и in-distribution: 0.925 — проверка рецепта, а не качество на вашей почте.
- `needs_reply` почти идеален, потому что фраза «no reply needed»/«please reply» есть в тексте; на реальных письмах без такого маркера метрика будет ниже.
- `priority` — самый шумный вопрос: обезличенные письма не содержат сигнала, и точность падает до 0.79.
- Для своего домена замените генератор на разметку и оставьте те же вопросы/сплиты; рецепт и калибровка не меняются.
