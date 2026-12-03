# Moderation: a new synthetic domain

**English** · [Русский](../moderation.md)

The `moderation` domain shows message routing: category, action, whether a human is needed and how severe the violation is. The generator (`eval/datasets/moderation_dataset.py`) is synthetic and deliberately mild. It is **not** a toxicity dataset and not a ready moderator: it checks the recipe and pipeline; real safety must be measured on your own labels.

## Questions

| Question | Type | Meaning |
| --- | --- | --- |
| `category` | `choice`: `safe`, `spam`, `harassment`, `adult` | content type |
| `action` | `choice`: `allow`, `flag`, `remove`, `escalate` | what to do |
| `needs_review` | `noul` | whether a human moderator is required |
| `severity` | `score`: `none`, `low`, `medium`, `high` | violation severity |

Label rules:

- `safe` → `allow`, no review, `none`;
- `spam` → `remove`, no review, `low`;
- `harassment` → `escalate`, review, `medium`/`high`;
- `adult` → `remove`, review, `medium`.

About 12% of messages are generic ("Please review this post…"), so the label cannot be read from a single keyword; that is an honest part of the model's error.

## Training and calibration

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

## Measurement (gpt2, 124M, RTX 5060 Ti)

n=800 test, after calibration:

| Question | Accuracy | Brier | ECE |
| --- | ---: | ---: | ---: |
| `category` | 0.916 | 0.102 | 0.030 |
| `action` | 0.940 | 0.085 | 0.036 |
| `needs_review` | 0.934 | 0.037 | 0.033 |
| `severity` | 0.785 | 0.284 | 0.112 |
| **overall** | **0.894** | — | — |

Temperature lowered ECE noticeably: `severity` 0.215 → 0.112, `category` 0.076 → 0.030; accuracy is unchanged.

## Running

```bash
DECISION_MODEL_ID=openai-community/gpt2 DECISION_FEATURE_DIM=768 \
DECISION_MAX_LENGTH=256 \
DECISION_CHECKPOINT_DIR=checkpoints/packs/moderation-gpt2 \
  .venv/bin/python -m uvicorn api.server.main:app --port 8000
```

`state` is the message text; for production add a policy: `action = remove` or `escalate` must not execute automatically without a second signal, `needs_review = 1` goes to the moderator queue.

## Limitations

- 0.894 checks the recipe on templates, not quality on real content; real moderation needs labelled data, per-class evaluation and false-positive analysis.
- `severity` is the noisiest question (0.785): `safe`/`spam`/`adult` severity is almost constant, while `harassment` splits into medium/high.
- Do not use the pack as the only safety filter: it is a routing signal, not a replacement for rules and humans.
