# Docker

**English** · [Русский](../docker.md)

The image runs the HTTP API on CPU with the hash encoder by default: no model download, no GPU, no weights baked in. It is built from the git tag, so the image version matches the package version.

## Quick start

```bash
docker run --rm -p 8000:8000 slavabars/decision-cascade:1.16.3
curl -fsS http://127.0.0.1:8000/health
curl -fsS -X POST http://127.0.0.1:8000/decisions \
  -H 'content-type: application/json' \
  -d '{"state":"Stripe payout is late, we are losing revenue",
       "questions":{"urgent":{"type":"noul","instructions":"The customer signals urgency"}}}'
```

Tags: the exact version (`1.16.3`), `major.minor` (`1.16`) and `latest`. `latest` and `major.minor` move only on a git tag, never on a manual run.

## Weights

The image contains no checkpoints. Two ways to add them:

```bash
# 1. Local pack directory (read-only mount).
docker run --rm -p 8000:8000 \
  -v "$PWD/checkpoints/packs/public-gpt2:/packs:ro" \
  -e DECISION_CHECKPOINT_DIR=/packs \
  slavabars/decision-cascade:1.16.3

# 2. Download from Hugging Face at startup (needs network and HF_TOKEN for gated repos).
docker run --rm -p 8000:8000 \
  -e DECISION_PACK_REPO=slavabars/decision-cascade-packs@v1.5.0 \
  slavabars/decision-cascade:1.16.3
```

The pack must match the encoder. The default hash encoder has no packs; set `DECISION_MODEL_ID` to use a real encoder:

```bash
docker run --rm -p 8000:8000 \
  -e DECISION_MODEL_ID=openai-community/gpt2 \
  -e DECISION_DEVICE=cpu \
  -e DECISION_PACK_REPO=slavabars/decision-cascade-packs@v1.5.0 \
  slavabars/decision-cascade:1.16.3
```

The model and packs are cached under `/app/.cache`; mount a volume to keep them between restarts.

## Configuration

| Variable | Default in the image | Purpose |
| --- | --- | --- |
| `DECISION_DEVICE` | `cpu` | `cpu`, `cuda`, `cuda:N`, `mps` (GPU images need a CUDA base and torch build) |
| `DECISION_DTYPE` | `float32` | encoder dtype |
| `DECISION_MODEL_ID` | unset | HF encoder id; unset means the hash encoder |
| `DECISION_CHECKPOINT_DIR` | `/app/checkpoints` | pack directory |
| `DECISION_UNTRAINED` | `allow` | serve untrained heads when no pack matches; set `refuse` in production |
| `DECISION_PACK_REPO` | unset | `owner/repo@revision`; downloads and verifies packs at startup |
| `DECISION_PACK_CACHE` | `/app/.cache/packs` | pack cache |
| `DECISION_API_TOKEN` | unset | bearer token for the API, if enabled |

Other `DECISION_*` variables work as on a bare install; see [deploy.md](deploy.md) and [observability.md](observability.md).

## What is inside

- Python 3.11, CPU-only torch, FastAPI/uvicorn, the `decision` CLI and the `decision-cascade` alias;
- `src/`, `api/`, `eval/`, `training/` packages from the tag;
- no datasets, checkpoints, tests, docs, dev or training extras (`trl`, `datasets`, `peft`, `accelerate`, `pytest`, `ruff`).

`decision eval` and `decision train` are therefore not available in the image; run them from a full install or a derived image.

## Build locally

```bash
docker build --build-arg VERSION="$(python -c 'import src; print(src.__version__)')" \
  -t slavabars/decision-cascade:dev .
```

The container runs as the unprivileged `decision` user and exposes `GET /health` as its healthcheck. CI publishes the image on every `v*` tag after a smoke test against `/decisions`.
