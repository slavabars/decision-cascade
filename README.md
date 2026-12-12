<p align="center">
  <img src="https://raw.githubusercontent.com/slavabars/decision-cascade/main/docs/assets/logo-animated.gif" width="128" alt="decision-cascade">
</p>

# decision-cascade

<p align="center"><b>Local calibrated decisions; the big model only when it pays off.</b></p>

[![CI](https://github.com/slavabars/decision-cascade/actions/workflows/ci.yml/badge.svg)](https://github.com/slavabars/decision-cascade/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/decision-cascade?logo=pypi&logoColor=white)](https://pypi.org/project/decision-cascade/)
[![PyPI downloads](https://img.shields.io/pypi/dm/decision-cascade?logo=pypi&logoColor=white)](https://pypi.org/project/decision-cascade/)
[![Python](https://img.shields.io/pypi/pyversions/decision-cascade)](https://pypi.org/project/decision-cascade/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-decision--cascade--packs-yellow)](https://huggingface.co/slavabars/decision-cascade-packs)
[![Nightly quality](https://github.com/slavabars/decision-cascade/actions/workflows/nightly.yml/badge.svg)](https://github.com/slavabars/decision-cascade/actions/workflows/nightly.yml)
[![Coverage gate](https://img.shields.io/badge/coverage_gate-%E2%89%A590%25-brightgreen)](https://github.com/slavabars/decision-cascade/blob/main/pyproject.toml)
[![License](https://img.shields.io/pypi/l/decision-cascade)](https://github.com/slavabars/decision-cascade/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24901894.svg)](https://doi.org/10.5281/zenodo.24901894)

[Русский](https://github.com/slavabars/decision-cascade/blob/main/README.ru.md) · **English**

A local, machine-native decision engine in the spirit of **Jev (TypeSafe AI)** — open source, running entirely on your hardware, with the full loop "train → calibrate → evaluate → deploy".

Instead of asking an LLM to generate an answer, the model **decides**: a state becomes features, and decision heads return **typed, probabilistic, calibrated** answers — Noul (yes/no), Choice (pick an option), Score (value on a scale) — without generating a single token.

<!-- mcp-name: io.github.slavabars/decision-cascade -->

**Status: stable (1.16.3).** The API contract (`schema_version = "1"`), the pack format and the meaning of `DECISION_*` variables do not break inside `1.x`: changes land only in a major, with a two-minor deprecation window. What exactly is promised, which surfaces are still beta and how deprecation is announced — see [`docs/stability.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/stability.md).

**Compared with Jev and open peers.** A standalone comparison with Jev, Laya, jevos, Kev, Nimble and OpenDecision — hosting, protocol, calibration, cascade, MCP and honest limitations — is in [`docs/en/comparison.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/comparison.md).

## For AI agents

- Machine context: [`llms.txt`](https://github.com/slavabars/decision-cascade/blob/main/llms.txt) and [`llms-full.txt`](https://github.com/slavabars/decision-cascade/blob/main/llms-full.txt) — what it is, when to call it, how to wire it in.
- Integration guide: [`docs/en/agent-integration.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/agent-integration.md) — install, MCP, SDK, limitations.
- MCP: `decision mcp --stdio`, tools `capabilities`, `decide`, `feedback`, `calibrate` — [`docs/en/mcp.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/mcp.md).

## Demo: two games

The engine does not generate an answer as text — it **decides**: it proposes candidates and chooses when to pay for a deeper search. Games show the whole loop, and the result is measured in points rather than labels.

| Chess vs Stockfish | Pac-Man-style maze |
| :---: | :---: |
| [![Chess: the head decides when to think deeper](https://raw.githubusercontent.com/slavabars/decision-cascade/main/examples/games/chess/demo.gif)](https://github.com/slavabars/decision-cascade/blob/main/examples/games/chess/README.en.md) | [![Maze: the head decides when to play it safe](https://raw.githubusercontent.com/slavabars/decision-cascade/main/examples/games/maze/demo.gif)](https://github.com/slavabars/decision-cascade/blob/main/examples/games/maze/README.en.md) |
| 19% escalations close half the gap to "always deep" at 38% of its cost | 94% of the cautious policy's score at 33% escalations; twice the greedy score |
| [code, data and numbers](https://github.com/slavabars/decision-cascade/blob/main/examples/games/chess/README.en.md) | [code, data and numbers](https://github.com/slavabars/decision-cascade/blob/main/examples/games/maze/README.en.md) |

Both games are ours: map, environment and rules are written in this repository, no third-party assets. The heads learn from outcomes, not from hints: in chess, when the engine's fast search is unreliable; in the maze, when a greedy step will cost a life.

## Quick start (2 minutes)

You need Python 3.11+ (CI runs 3.11, 3.12 and 3.13) and network access only to install the package: no model download, no GPU, no trained weights — the server starts on a `hash` encoder.

The offline smoke test below is about the wire shape, not quality: with the `hash` encoder the heads are untrained (`trained: false`). For meaningful numbers, start with a published pack instead; the pack is downloaded, hash-checked and cached on startup:

```bash
DECISION_PACK_REPO=slavabars/decision-cascade-packs@v1.5.0 \
DECISION_MODEL_ID=openai-community/gpt2 \
  python -m uvicorn api.server.main:app --port 8000
```

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install decision-cascade
python -m uvicorn api.server.main:app --port 8000
```

The same service runs in Docker without Python on the host: `docker run --rm -p 8000:8000 slavabars/decision-cascade:1.16.3` — see [`docs/en/docker.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/docker.md).

After installing the package, the same service starts with `decision serve --port 8000`. `decision --help` lists the other commands, and `decision serve --dry-run` prints the applied `DECISION_*` configuration, encoder, device and pack directory without loading weights or touching the network. `decision doctor` checks Python, torch/transformers, device, packs and Hub cache hashes, journal permissions, media root, port and proxy; every `FAIL` line includes a hint, and `--json` returns a machine-readable report with secrets redacted. `decision pack install/verify/list/update/rollback` manages the pack cache without a manual `snapshot_download`. `decision feedback stats` summarises the feedback journal. `decision pack init --from feedback.jsonl --question refund --out checkpoints/packs/refund` builds a new pack from 10–50 labelled examples, calibrates temperature and writes nothing when the do-not-harm gate rejects it. For `pack init` a line is `{"state": ..., "labels": {"refund": 1}}`; with 10–20 examples temperature often stays 1.0, which is recorded in `temperature.json` and `metadata.json`. `decision batch --in in.jsonl --out out.jsonl --shard 0/4 --resume` runs JSONL through a live service and resumes after a crash. `decision eval report|calibration|latency|competitors` and `decision train heads|calibrate` run the existing `eval.*` and `training.recipe.*` entry points. `decision mcp --stdio` starts a local MCP server for agents (decide, feedback, capabilities, calibrate); it accepts no incoming connections and makes outbound HTTP calls only with `DECISION_BACKEND=http|cascade`. Client config: `{"command": "decision", "args": ["mcp", "--stdio"]}`. HTTP is opt-in: `decision mcp --http` (loopback only, `DECISION_MCP_TOKEN` and a body limit); see [docs/en/mcp.md](https://github.com/slavabars/decision-cascade/blob/main/docs/en/mcp.md). An input line is `{"id", "state", "questions"}` (`id` is normalised to a string; shared questions can go into `--questions`), an output line is `{"id", "result"}`.

In a second terminal, one request with all three question types:

```bash
curl -sS -X POST http://127.0.0.1:8000/decisions \
  -H 'content-type: application/json' \
  -d '{
    "state": "Stripe checkout has been failing for 3 days, we are losing revenue",
    "questions": {
      "urgent": {"type": "noul", "instructions": "Is the customer reporting urgency?"},
      "team": {"type": "choice", "instructions": "Which team should take it?",
               "options": ["billing", "integration", "sales", "support"]},
      "severity": {"type": "score", "instructions": "How upset is the customer?",
                   "levels": ["calm", "mild", "angry", "furious"]}
    }
  }'
```

The response is typed decisions with probabilities (real output, unabridged):

```json
{
  "schema_version": "1",
  "decisions": {
    "urgent": {"type": "noul", "noul": 0.5031822323799133, "confidence": 0.00636446475982666},
    "team": {
      "type": "choice",
      "choice": "support",
      "probabilities": {"billing": 0.251, "integration": 0.211, "sales": 0.248, "support": 0.290},
      "confidence": 0.29038938879966736
    },
    "severity": {
      "type": "score",
      "score": 1.486896499991417,
      "probabilities": {"calm": 0.255, "mild": 0.240, "angry": 0.268, "furious": 0.237},
      "confidence": 0.26786985993385315,
      "legend": ["calm", "mild", "angry", "furious"]
    }
  },
  "trained": false
}
```

The near-uniform probabilities and `trained: false` are honest: the encoder is `hash` and the heads are untrained. The point of this step is the shape of the response and the fact that everything runs locally and deterministically. Meaningful numbers require a trained pack (the heads are ~66 KB, the encoder is downloaded separately):

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("slavabars/decision-cascade-packs", revision="v1.5.0",
                  local_dir="hf", allow_patterns=["packs/public-gpt2/*"])
PY

DECISION_CHECKPOINT_DIR=hf/packs/public-gpt2 \
DECISION_MODEL_ID=openai-community/gpt2 DECISION_FEATURE_DIM=768 \
  python -m uvicorn api.server.main:app --port 8000
```

The GitHub Release archive is a fallback: `gh release download v1.5.0 --pattern '*-weights.tar.gz'`. Details — [`docs/en/huggingface.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/huggingface.md).

`public-gpt2` is trained on AG News: 0.880 on the test split. See the table below.

## Benchmarks on public datasets

Same question set, one run, n=200, one 16 GB GPU. Ours is 124M (gpt2 + heads trained for the domain); the competitors are real releases: `Clef-Flash` 9.4B (GGUF Q4_K_M in `llama-server`) and `Laya` 421M (ModernBERT-large).

| Public dataset | decision-cascade 124M | Clef-Flash 9.4B | Laya 421M |
| --- | ---: | ---: | ---: |
| AG News — accuracy | **0.873** | 0.855 | 0.662 |
| AG News — p50 | **10 ms** | 130 ms | 16 ms |
| RouterBench — accuracy | **0.542** | 0.442 | 0.312 |
| RouterBench — p50 | **21 ms** | 170 ms | 27 ms |

On AG News the local heads match a model 75× larger while being 13× faster. On RouterBench the gap is smaller: the dataset is counterfactual, absolute numbers are low for everyone (the trivial "always yes" constant scores 0.775), so the comparison is between participants, not against 1.0.

Two things people usually ask next:

- **cascade**: +3.4 pp on `support` and +3.7 pp on AG News at 11–18% escalation rate; on RouterBench the benefit policy refuses to pay for a model that is weaker than the local one; `DECISION_PRICE_TABLE` turns escalation cost into per-call USD (`usage.cost_usd`, `policy.max_cost_usd`, with the batch budget checked against the total), and the local path stays at zero; a configured table must cover the external model or startup fails;
- **calibration**: temperature scaling drops ECE from 0.144 to 0.024 on AG News and from 0.547 to 0.024 on RouterBench without changing accuracy; on the Russian dataset from 0.176 to 0.022.

The synthetic `support` domain (0.915 vs 0.667 and 0.500), three escalation policies, reliability diagrams and caveats are in [`docs/benchmarks.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/benchmarks.md) (Russian); methodology and `--sweep` in [`docs/competitor-benchmark.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/competitor-benchmark.md). Reproduce with one command: `eval/competitors/reproduce_real.sh`. Raw JSON ships in `*-benchmarks.tar.gz` of every release.

## Why this is different

- **No generation.** The whole path is `encode → heads → decide`; latency is bounded and there is no token loop to run away. gpt2 on GPU: 9–25 ms p50 per request depending on input truncation, 0.2 ms per state in a batch on a small encoder ([`docs/latency.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/latency.md)).
- **Probabilities that mean something.** Temperature scaling is fitted on a held-out slice and accepted only if ECE and Brier do not get worse (`accept_calibration`). `confidence` is a probability, not a logit in disguise.
- **Typed answers.** Noul / Choice / Score with a JSON schema (`schema_version = "1"`), validated on the server and in the SDK. Downstream code switches on types instead of parsing prose.
- **Cascade instead of a bigger model.** Local heads answer what they know; only uncertain questions escalate to a remote model. With `DECISION_CASCADE_RISK_BUDGET` escalation is driven by an error budget (`P(mistake)` model) instead of a raw confidence threshold.
- **Feedback loop.** `POST /v1/feedback` collects labelled decisions, retrains the risk model per question and re-fits temperature; the "do not harm" gate compares against a control run before accepting the new pack. `DECISION_FEEDBACK_BACKEND=sqlite` keeps the journal in SQLite with WAL, duplicate suppression and retention; JSONL stays the default and is not migrated automatically.

## Use it from Python

```python
from api.sdk.client import DecisionClient

with DecisionClient("http://127.0.0.1:8000") as client:
    body = client.decisions(
        "Stripe checkout has been failing for 3 days, we are losing revenue",
        {
            "urgent": {"type": "noul", "instructions": "Is this urgent?"},
            "team": {
                "type": "choice",
                "instructions": "Which team should take it?",
                "options": ["billing", "integration", "sales", "support"],
            },
        },
    )
    print(body["decisions"]["urgent"]["noul"])
```

The response is validated against the schema before you see it (`validate_response`), so a contract break fails loudly instead of silently.

`AsyncDecisionClient` mirrors the same API on `httpx.AsyncClient`, and a dependency-free TypeScript client with `index.d.ts` lives in [`sdk/typescript`](https://github.com/slavabars/decision-cascade/blob/main/sdk/typescript/README.md).

`state` is an **opaque string**, not JSON: the server never parses it, sorts its keys or normalizes whitespace, and the string goes into the encoder prompt as is. If your state is a JSON object, serialize it canonically on the client (`json.dumps(..., sort_keys=True, separators=(",", ":"))` or `api.sdk.client.canonical_state`): key order and whitespace are part of the prompt, so two semantically identical requests with different key order produce different features. Pass a mapping and `DecisionClient` does this for you; a plain string is sent verbatim. Option order is part of the question contract too: it enters the prompt and `questions_signature`, and a `linear` head binds logits to option positions, so a trained pack must keep its order. `option_scoring` accepts a different option set, but embeddings are still computed in the order you send.

## Train your own heads

```bash
# public AG News: train/val/test with a real test split
.venv/bin/python -m training.recipe.train_heads --specs public \
  --encoder openai-community/gpt2 --dim 768 --limit 4000 \
  --train-steps 500 --out-dir checkpoints/packs/public-gpt2

# calibrate probabilities on val (accuracy unchanged, ECE down)
.venv/bin/python -m training.recipe.calibrate_temperature --specs public \
  --encoder openai-community/gpt2 --dim 768 --limit 4000 \
  --checkpoint-dir checkpoints/packs/public-gpt2
```

Russian sentiment (`--specs ru_sentiment`, rubert-tiny2, 0.708 vs 0.584 majority baseline) — [`docs/ru-benchmark.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/ru-benchmark.md). Feedback retraining with an automatic re-calibration and a "do not harm" gate — [`docs/drift.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/drift.md).

## Deploy

```bash
sudo bash deploy/ubuntu/install.sh   # or deploy/centos/install.sh
```

Installs a venv, a hardened systemd template unit (`decision-api@api`: `NoNewPrivileges`, `ProtectSystem=strict`, `ProtectHome`, `ReadWritePaths`, `MemoryMax`; never runs as root) and reads `DECISION_*` from `.env` (`EnvironmentFile=-<project>/.env`; without the file the service runs on defaults). Production variable set with comments: [`.env.example`](https://github.com/slavabars/decision-cascade/blob/main/.env.example). `GET /info` shows what was actually applied (`config`: encoder, device, dtype, truncation, batch, packs). Upgrade, rollback, backup and restore — [`docs/deploy.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/deploy.md).

## Documentation

The contract, deployment, troubleshooting, cascade and measurement docs are available in English; the Russian sentiment benchmark remains in Russian for now. The API, CLI and code comments are self-explanatory, and this page covers the essentials.

| Doc | What is there |
| --- | --- |
| [`docs/en/stability.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/stability.md) | what `1.x` promises, beta surfaces, deprecation policy |
| [`docs/en/risk-aware-cascade.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/risk-aware-cascade.md) | error-budget cascade, hard gate, `risk.json`, reference numbers |
| [`docs/en/conformal.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/conformal.md) | conformal selective prediction, `conformal.json` certificate, "do no harm" gate |
| [`docs/en/benchmarks.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/benchmarks.md) | competitor comparison, cascade policies, calibration, nightly regression |
| [`docs/en/exploration.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/exploration.md) | feedback bias, exploratory escalation, IPS weights, measured cost |
| [`docs/en/huggingface.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/huggingface.md) | published weight packs on the Hub, download, running and limitations |
| [`docs/en/latency.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/latency.md) | batching, input truncation, dtype budgets (CPU and GPU) |
| [`docs/en/observability.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/observability.md) | metrics, alerts, request id, log format |
| [`docs/en/deploy.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/deploy.md) | Ubuntu/CentOS install, upgrade, backup, rollback |
| [`docs/en/troubleshooting.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/troubleshooting.md) | error codes and known failure modes |
| [`docs/en/tool-routing.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/tool-routing.md) | tool routing without an LLM call, synthetic benchmark, limits |
| [`docs/en/leaderboard.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/leaderboard.md) | reproducible competitor leaderboard: run artifacts, manifest, hashes |
| [`docs/en/email-triage.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/email-triage.md) | synthetic email triage domain: questions, training, numbers, limits |
| [`docs/en/sql-routing.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/sql-routing.md) | synthetic SQL routing domain: operation, shape, risk, review |
| [`docs/en/moderation.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/moderation.md) | synthetic moderation domain: category, action, severity, limits |
| [`docs/en/onnx.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/onnx.md) | ONNX export and int8 head benchmark; not integrated |
| [`docs/ru-benchmark.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/ru-benchmark.md) (Russian) | Russian sentiment benchmark |

Game walkthroughs are available in English too: [chess](https://github.com/slavabars/decision-cascade/blob/main/examples/games/chess/README.en.md) and [maze](https://github.com/slavabars/decision-cascade/blob/main/examples/games/maze/README.en.md).

The Russian originals of the translated pages are in [`docs/`](https://github.com/slavabars/decision-cascade/tree/main/docs); the risk-aware cascade page there also carries the full measurement log.

## Tests

```bash
.venv/bin/python -m pytest                     # 842 passed, 14 skipped (no GPU)
.venv/bin/python -m pytest --cov=src --cov=api  # coverage gate 90% (pyproject)
```

CI runs ruff, shellcheck, `uv lock --check`, the full test suite with the coverage gate, a wheel smoke test, and a nightly regression on the released packs (quality deltas and a latency budget).

## Contributing

Issues and pull requests are welcome. Start with [`CONTRIBUTING.md`](https://github.com/slavabars/decision-cascade/blob/main/CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](https://github.com/slavabars/decision-cascade/blob/main/CODE_OF_CONDUCT.md). For security reports, use the private channel in [`SECURITY.md`](https://github.com/slavabars/decision-cascade/blob/main/SECURITY.md) — do not open a public issue.

## License

Apache-2.0. `SystemOne` is an external protocol (Jev / TypeSafe AI); the names are kept as-is for compatibility.
