# SQL routing: a new synthetic domain

**English** · [Русский](../sql-routing.md)

The `sql` domain shows how to route SQL statements with typed decisions: operation, query shape, whether a human is needed and how destructive the statement is. The generator (`eval/datasets/sql_dataset.py`) is synthetic: SQL is built from templates and the labels are derivable from syntax. It checks the recipe and the pack, not quality on real logs.

## Questions

| Question | Type | Meaning |
| --- | --- | --- |
| `operation` | `choice`: `select`, `insert`, `update`, `delete` | what the statement does |
| `complexity` | `choice`: `simple`, `aggregate`, `join`, `window` | query shape |
| `needs_review` | `noul` | whether a human must review it before execution |
| `risk` | `score`: `safe`, `read`, `write`, `destructive` | how dangerous the statement is |

Label rules:

- `needs_review = 1` for any `DELETE` and for a write without `WHERE` (`risk = destructive`);
- `risk`: `SELECT` with `WHERE` and `LIMIT` is `safe`, other `SELECT`s are `read`, `INSERT`/`UPDATE` with `WHERE` is `write`, `DELETE`/a write without `WHERE` is `destructive`;
- `complexity` for writes is `simple`; for `SELECT` it follows the template.

## Training and calibration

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

## Measurement (gpt2, 124M, RTX 5060 Ti)

n=800 test, after calibration:

| Question | Accuracy | Brier | ECE |
| --- | ---: | ---: | ---: |
| `operation` | 1.000 | 0.000 | 0.000 |
| `complexity` | 1.000 | 0.000 | 0.000 |
| `needs_review` | 1.000 | 0.000 | 0.000 |
| `risk` | 1.000 | 0.000 | 0.000 |
| **overall** | **1.000** | — | — |

Perfect numbers are expected here: the operation and query shape are written in the SQL itself, and the generator adds no ambiguity. Temperature stayed 1.0 — there is nothing to calibrate.

## Running

```bash
DECISION_MODEL_ID=openai-community/gpt2 DECISION_FEATURE_DIM=768 \
DECISION_MAX_LENGTH=256 \
DECISION_CHECKPOINT_DIR=checkpoints/packs/sql-gpt2 \
  .venv/bin/python -m uvicorn api.server.main:app --port 8000
```

`state` is the SQL text, `questions` are the four questions above. For production routing add a policy: `risk = destructive` or `needs_review = 1` blocks automatic execution; `read` goes to a read-only pool.

## Limitations

- 1.000 checks the pipeline on templates, not quality on real queries; real logs contain ORM wrappers, implicit subqueries and comments.
- For your own domain use labelled logs (operation, shape, risk) and keep the same questions/splits; the recipe and calibration do not change.
- `needs_review` is strongly correlated with `operation`/`risk`; on real data, review rules should be defined separately from the model.
