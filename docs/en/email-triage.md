# Email triage: a new synthetic domain

**English** · [Русский](../email-triage.md)

The `email` domain shows how to add your own question set and train heads with the same recipe as `support`/AG News/RouterBench. It is a **synthetic** email generator, not a public dataset: it checks the pipeline, recipe and metrics, but does not replace labels from real mail.

## Questions

| Question | Type | Meaning |
| --- | --- | --- |
| `priority` | `choice`: `low`, `normal`, `high`, `urgent` | how urgent the email is |
| `category` | `choice`: `billing`, `technical`, `account`, `spam` | which queue should handle it |
| `needs_reply` | `noul` | whether the sender expects a human reply |
| `sentiment` | `score`: `positive`, `neutral`, `negative`, `angry` | the sender's tone |

The generator (`eval/datasets/email_dataset.py`) builds an email from latent variables and adds keywords correlated with the labels. To avoid trivial keyword matching, about 20% of emails get a generic category/priority, 10% a neutral tone and 10% a generic subject; the label stays latent. `spam` never needs a reply.

## Training and calibration

```bash
# 4000 emails -> train/val/test 60/20/20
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

## Measurement (gpt2, 124M, RTX 5060 Ti)

n=800 test, after temperature calibration:

| Question | Accuracy | Brier | ECE |
| --- | ---: | ---: | ---: |
| `priority` | 0.794 | 0.300 | 0.085 |
| `category` | 0.976 | 0.040 | 0.012 |
| `needs_reply` | 1.000 | 0.00004 | 0.003 |
| `sentiment` | 0.931 | 0.139 | 0.070 |
| **overall** | **0.925** | — | — |

Temperature lowered `priority` ECE from 0.185 to 0.085 and `category` from 0.021 to 0.012; the "do not harm" gate rejected it for `sentiment`, and it stayed 1.0 for `needs_reply`. Accuracy is unchanged.

## Running

```bash
DECISION_MODEL_ID=openai-community/gpt2 DECISION_FEATURE_DIM=768 \
DECISION_MAX_LENGTH=256 \
DECISION_CHECKPOINT_DIR=checkpoints/packs/email-gpt2 \
  .venv/bin/python -m uvicorn api.server.main:app --port 8000
```

A request is the usual one: `state` is the subject and body, `questions` are the four questions above. If `DECISION_CHECKPOINT_DIR` points at a packs directory, the service picks `email-gpt2` by its question signature and does not confuse it with other domains.

## Limitations

- The dataset is synthetic and in-distribution: 0.925 checks the recipe, not quality on your mail.
- `needs_reply` is almost perfect because the text contains "no reply needed"/"please reply"; real emails without such a marker will score lower.
- `priority` is the noisiest question: generic emails carry no signal, and accuracy drops to 0.79.
- For your own domain replace the generator with labels and keep the same questions/splits; the recipe and calibration do not change.
