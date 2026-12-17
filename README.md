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
[![JSR](https://jsr.io/badges/@slavabars/decision-cascade)](https://jsr.io/@slavabars/decision-cascade)
[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-slavabars-decision-cascade-35e94c06/badge.svg)](https://www.tensorblock.co/mcp/servers/github-slavabars-decision-cascade-35e94c06)
[![Glama](https://glama.ai/mcp/servers/slavabars/decision-cascade/badges/score.svg)](https://glama.ai/mcp/servers/slavabars/decision-cascade)


[Русский](https://github.com/slavabars/decision-cascade/blob/main/README.ru.md) · **English**

A local, machine-native decision engine in the spirit of **Jev (TypeSafe AI)** — open source, running entirely on your hardware, with the full loop "train → calibrate → evaluate → deploy".

Instead of asking an LLM to generate an answer, the model **decides**: a state becomes features, and decision heads return **typed, probabilistic, calibrated** answers — Noul (yes/no), Choice (pick an option), Score (value on a scale) — without generating a single token.

<!-- mcp-name: io.github.slavabars/decision-cascade -->

**Status: stable (1.16.4).** The API contract (`schema_version = "1"`), the pack format and the meaning of `DECISION_*` variables do not break inside `1.x`: changes land only in a major, with a two-minor deprecation window. What exactly is promised, which surfaces are still beta and how deprecation is announced — see [`docs/stability.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/stability.md).

**Compared with Jev and open peers.** A standalone comparison with Jev, Laya, jevos, Kev, Nimble and OpenDecision — hosting, protocol, calibration, cascade, MCP and honest limitations — is in [`docs/en/comparison.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/comparison.md).

<details>
<summary><b>Contents</b></summary>

- [For AI agents](#for-ai-agents) · [Demo: four games](#demo-four-games) · [Quick start](#quick-start-2-minutes)
- [Benchmarks](#benchmarks-on-public-datasets) · [How it works](#how-it-works) · [Positioning](#positioning)
- [Installation](#installation) · [Environment setup](#environment-setup) · [Running the server](#running-the-server)
- [Configuration](#configuration) · [API reference](#api-reference) · [Use it from Python](#use-it-from-python)
- [Evaluation](#evaluation) · [Train your own heads](#train-your-own-heads) · [Tests, lint, coverage](#tests-lint-coverage)
- [Deploy](#deploy) · [Observability](#observability) · [Repository structure](#repository-structure)
- [Limitations and plans](#limitations-and-plans) · [Documentation](#documentation) · [Contributing](#contributing)
- [License](#license) · [Security](#security)

</details>

## For AI agents

- Machine context: [`llms.txt`](https://github.com/slavabars/decision-cascade/blob/main/llms.txt) and [`llms-full.txt`](https://github.com/slavabars/decision-cascade/blob/main/llms-full.txt) — what it is, when to call it, how to wire it in.
- Integration guide: [`docs/en/agent-integration.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/agent-integration.md) — install, MCP, SDK, limitations.
- MCP: `decision mcp --stdio`, tools `capabilities`, `decide`, `feedback`, `calibrate` — [`docs/en/mcp.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/mcp.md).
- MCP directory: [decision-cascade on Glama](https://glama.ai/mcp/servers/slavabars/decision-cascade) — browse the exposed tools, check the quality score, or try the server online with [MCP Inspector](https://glama.ai/mcp/inspector).
- Static landing page: [Hugging Face Space](https://huggingface.co/spaces/slavabars/decision-cascade) — what it is, quick start and comparison links.

## Demo: four games

The engine does not generate an answer as text — it **decides**: it proposes candidates and chooses when to pay for a deeper search. Games show the whole loop, and the result is measured in points rather than labels.

| Chess vs Stockfish | Pac-Man-style maze | Snake | Dino |
| :---: | :---: | :---: | :---: |
| [![Chess: the head decides when to think deeper](https://raw.githubusercontent.com/slavabars/decision-cascade/main/examples/games/chess/demo.gif)](https://github.com/slavabars/decision-cascade/blob/main/examples/games/chess/README.en.md) | [![Maze: the head decides when to play it safe](https://raw.githubusercontent.com/slavabars/decision-cascade/main/examples/games/maze/demo.gif)](https://github.com/slavabars/decision-cascade/blob/main/examples/games/maze/README.en.md) | [![Snake: the head decides when to follow the cycle](https://raw.githubusercontent.com/slavabars/decision-cascade/main/examples/games/snake/demo.gif)](https://github.com/slavabars/decision-cascade/blob/main/examples/games/snake/README.en.md) | [![Dino: the head decides when to call the simulator](https://raw.githubusercontent.com/slavabars/decision-cascade/main/examples/games/dino/demo.gif)](https://github.com/slavabars/decision-cascade/blob/main/examples/games/dino/README.en.md) |
| 19% escalations close half the gap to "always deep" at 38% of its cost | 94% of the cautious policy's score at 33% escalations; twice the greedy score | 20/20 boards cleared on 10×10 at 41% escalations; the greedy policy dies after 23 apples | 0 crashes in 120 s at speed 25 with 39% escalations; the head alone crashes in 65 frames |
| [code, data and numbers](https://github.com/slavabars/decision-cascade/blob/main/examples/games/chess/README.en.md) | [code, data and numbers](https://github.com/slavabars/decision-cascade/blob/main/examples/games/maze/README.en.md) | [code, data and numbers](https://github.com/slavabars/decision-cascade/blob/main/examples/games/snake/README.en.md) | [code, data and numbers](https://github.com/slavabars/decision-cascade/blob/main/examples/games/dino/README.en.md) |

Chess, the maze and snake are ours: map, environment and rules are written in this repository, no third-party assets. The dino example uses the open-source Chrome Dinosaur Game extracted from Chromium (BSD license, `examples/games/dino/game/LICENSE`); our part is the agent, simulator, features and cascade. The heads learn from outcomes, not from hints: in chess, when the engine's fast search is unreliable; in the maze, when a greedy step will cost a life; in snake, when a greedy shortcut to food diverges from the safe cycle move; in dino, when it is time to call the simulator 40 frames ahead.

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

The same service runs in Docker without Python on the host: `docker run --rm -p 8000:8000 slavabars/decision-cascade:1.16.4` — see [`docs/en/docker.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/docker.md).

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

## How it works

A chat model produces prose; you cannot reliably validate it, calibrate it or aggregate it. This engine produces a **function from state to probability**:

```
state (string) ──► StateEncoder ──► features [batch, dim]
                                      │
             ┌────────────────────────┴─────────────────────────┐
             ▼                        ▼                         ▼
         NoulHead                ChoiceHead                ScoreHead
         (sigmoid)               (softmax)                 (softmax·mean)
             ▼                        ▼                         ▼
      NoulResult (p)          ChoiceResult (profile)     ScoreResult (value)
```

The result is a strict dataclass with `confidence`, a validated distribution (sum = 1.0 ± 1e-6) and a schema version. This is System 1 thinking: fast, discrete, probabilistic decisions over a state, with no deep reasoning loop.

Why this is more reliable:

- **Typed outputs.** Every question has a declared type and schema (Noul / Choice / Score); the client validates the response against the contract (`SCHEMA_VERSION = "1"`).
- **Probabilities, not words.** The model must return a distribution; it can be measured (ECE, Brier) and corrected.
- **Parallel evaluation.** All questions share one encoder pass and N heads; latency and cost stay low.
- **No autoregression.** There is no token loop, so latency is bounded and predictable (CPU numbers are in [Evaluation](#evaluation)).
- **Trainable heads.** Heads can be fine-tuned on your domains with SFT and RLCD (reinforcement learning for calibrated decisions, GRPO-like) to optimise calibration directly.

## Positioning

### Hosted Jev vs local decision-cascade

| Criterion | Jev (paid SaaS) | decision-cascade |
|---|---|---|
| Price | Subscription / API credits | Free, open source |
| Where data lives | Vendor cloud | Locally: your server, your data |
| Model | Closed, fixed | Your choice: from gpt2 (CPU) to gemma-4-12B (GPU) |
| Output contract | Vendor API | Yours: typed SDK, versioned schema |
| Privacy | Requests leave your perimeter | Nothing leaves the machine after the weights are downloaded |
| Vendor lock-in | Yes | No: shell/systemd deployment |
| Calibration | Black box | Built-in ECE/Brier metrics and CLI |
| Domain training | No | SFT + RLCD in the repository |
| Latency | Network (RTT + vendor inference) | Local and tunable (`DECISION_MAX_LENGTH`); see [Evaluation](#evaluation) |
| Integration | Vendor API only | HTTP + Python SDK in your stack |

Latency is measured in the repository (`eval/latency`) and depends on the model, hardware and input length: cap the input with `DECISION_MAX_LENGTH` and budget for the first (cold) inference.

An honest limitation: this is an **open engine for control and transparency**, not a turnkey SaaS with a UI. The heads are random out of the box; meaningful quality requires your labels (SFT/RLCD) or a published weight pack. If you need a button labelled "go", Jev is more convenient; if you need control, privacy, price and calibration, this project is for you.

### Open alternatives and compatibility

The same class of problems is addressed by **Cloudflare Clef** and **Clef-Flash** (open weights for Workers AI / SGLang / vLLM), **Perplexity `pplx-decider-v1-27b`** and **ConvAI Laya**. They share the de-facto `POST /v1/systemone` protocol: `model`, `state`, `questions` with `type`/`instructions`/`criteria` and optional `images`/`videos`; the response is `answers` plus `usage`.

This project **speaks the same protocol** (`/v1/systemone`) and can act as a gateway to those services (`DECISION_BACKEND=http`). You do not have to choose "instead": keep one local decision layer and proxy to an external model when you need to.

### What is unique here

- **Full loop in one repository:** training (SFT) → RLCD calibration → metrics (ECE/Brier) → latency profiling → deploy.
- **Contract-first:** typed results with a schema version, not free text; the client validates the distribution sum and `SCHEMA_VERSION`.
- **Honest multimodality:** the service advertises supported modalities and rejects the rest with a typed error instead of degrading silently.
- **Transparent latency:** per-phase `encode`/`heads`/`decide` measurements out of the box.
- **Protocol + local execution:** Jev/SystemOne compatibility without a cloud dependency.

### About the name

The project is called **decision-cascade** because it is about the mechanism — sequential decisions with a cheap→strong escalation — not about a vendor.

It used to be called "System One Decision Model". `SystemOne` is the **external protocol** `POST /v1/systemone` from the Jev/TypeSafe AI ecosystem. To avoid implying affiliation, the project has its own name, but it is **compatible** with that protocol and can proxy to it.

## Why this is different

- **No generation.** The whole path is `encode → heads → decide`; latency is bounded and there is no token loop to run away. gpt2 on GPU: 9–25 ms p50 per request depending on input truncation, 0.2 ms per state in a batch on a small encoder ([`docs/latency.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/latency.md)).
- **Probabilities that mean something.** Temperature scaling is fitted on a held-out slice and accepted only if ECE and Brier do not get worse (`accept_calibration`). `confidence` is a probability, not a logit in disguise.
- **Typed answers.** Noul / Choice / Score with a JSON schema (`schema_version = "1"`), validated on the server and in the SDK. Downstream code switches on types instead of parsing prose.
- **Cascade instead of a bigger model.** Local heads answer what they know; only uncertain questions escalate to a remote model. With `DECISION_CASCADE_RISK_BUDGET` escalation is driven by an error budget (`P(mistake)` model) instead of a raw confidence threshold.
- **Feedback loop.** `POST /v1/feedback` collects labelled decisions, retrains the risk model per question and re-fits temperature; the "do not harm" gate compares against a control run before accepting the new pack. `DECISION_FEEDBACK_BACKEND=sqlite` keeps the journal in SQLite with WAL, duplicate suppression and retention; JSONL stays the default and is not migrated automatically.

## Installation

The stable package is on PyPI (`1.x`):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install decision-cascade
```

The package installs the library (`src`, `api`, `eval`, `training`) and the server; start it with uvicorn:

```bash
python -m uvicorn api.server.main:app --host 127.0.0.1 --port 8000
```

The same service runs in Docker without Python on the host:

```bash
docker run --rm -p 8000:8000 slavabars/decision-cascade:1.16.4
```

For development, install from source with `uv` and the pinned `uv.lock` (below). The GitHub Release also ships a weights archive; the Hugging Face packs are the recommended path and are documented in [`docs/en/huggingface.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/huggingface.md).

## Environment setup

```bash
bash scripts/bootstrap-user.sh        # uv, Python 3.11, .venv from the lock, gh

# or manually, if uv is already installed:
uv python install 3.11
uv sync --frozen
```

Dependency versions are pinned in `uv.lock`: `uv sync --frozen` installs exactly those, and CI checks the lockfile with `uv lock --check`.

`bootstrap-user.sh` works without `sudo`: it installs `uv` from a versioned URL and Python 3.11 into `~/.local`, creates `.venv` from `uv.lock`, and puts `gh` into `~/.local/bin` (the archive is verified by sha256).

The project is packaged as the `decision-cascade` distribution (`pyproject.toml`), so it can also be installed in editable mode:

```bash
uv pip install --python .venv/bin/python -e .
```

`requirements.txt` is the full development environment; the wheel itself installs only `requirements-runtime.txt`. Training and test dependencies are available through the `train` and `dev` extras:

```bash
uv pip install --python .venv/bin/python -e ".[train,dev]"
```

## Running the server

After installing the package, start the service with `decision serve --host 127.0.0.1 --port 8000`. `decision --help` lists the other commands, and `decision serve --dry-run` prints the applied `DECISION_*` configuration, encoder, device and pack directory without loading a model or touching the network. `decision doctor` checks Python, torch/transformers, the device, packs and Hub cache hashes, journal permissions, media root, port and proxy; every `FAIL` line includes a hint, and `--json` returns a machine-readable report with secrets redacted.

`decision pack install/verify/list/update/rollback` manages the pack cache without a manual `snapshot_download`. `decision feedback stats` summarises the feedback journal. `decision pack init --from feedback.jsonl --question refund --out checkpoints/packs/refund` builds a new pack from 10–50 labelled examples, calibrates temperature, and writes nothing when the do-not-harm gate rejects it. For `pack init` a line is `{"state": ..., "labels": {"refund": 1}}`; with 10–20 examples temperature often stays 1.0, which is recorded in `temperature.json` and `metadata.json`.

`decision batch --in in.jsonl --out out.jsonl --shard 0/4 --resume` runs JSONL through a live service and resumes after a crash. `decision eval report|calibration|latency|competitors` and `decision train heads|calibrate` run the existing `eval.*` and `training.recipe.*` entry points. `decision mcp --stdio` starts a local MCP server for agents (`decide`, `feedback`, `capabilities`, `calibrate`); it accepts no incoming connections and makes outbound HTTP calls only with `DECISION_BACKEND=http|cascade`. Client config: `{"command": "decision", "args": ["mcp", "--stdio"]}`. HTTP is opt-in: `decision mcp --http` (loopback only, `DECISION_MCP_TOKEN` and a body limit); see [`docs/en/mcp.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/mcp.md). An input line is `{"id", "state", "questions"}` (`id` is normalised to a string; shared questions can go into `--questions`), an output line is `{"id", "result"}`.

### Variant 1 — offline / instant check (hash encoder)

```bash
.venv/bin/python -m uvicorn api.server.main:app --host 127.0.0.1 --port 8000
```

The encoder is a deterministic `HashStateEncoder`: the state becomes a 64-dimensional vector from token hashes. Nothing is downloaded; everything runs offline.

### Variant 2 — light model gpt2 (~0.5 GB, hidden 768, CPU)

```bash
DECISION_MODEL_ID=openai-community/gpt2 \
  .venv/bin/python -m uvicorn api.server.main:app --host 127.0.0.1 --port 8000
```

On the first start the weights are downloaded to `~/.cache/huggingface` (allow time on slow links).

### Variant 3 — large model (gemma-4-12B, GPU)

```bash
DECISION_MODEL_ID=google/gemma-4-12B \
  .venv/bin/python -m uvicorn api.server.main:app --host 127.0.0.1 --port 8000
```

Requires ~24 GB and a CUDA GPU. Without an explicit `DECISION_MODEL_ID` the server starts on the hash encoder.

### Stopping the server

Find the process by port and stop it gracefully:

```bash
lsof -ti :8000 | xargs -r kill
```

With systemd, use `systemctl stop 'decision-api@*'`.

## Configuration

### Minimal set

A working server needs **no** variables: the defaults give a `hash` encoder, a local backend and `checkpoints`. Five are changed most often:

| Variable | Why | Default |
|---|---|---|
| `DECISION_MODEL_ID` | Encoder from HF Hub (`openai-community/gpt2`, `cointegrated/rubert-tiny2`, …) | — (`hash`) |
| `DECISION_DEVICE` | `auto`, `cpu`, `cuda`, `cuda:N`, `mps` | `auto` |
| `DECISION_DTYPE` | `float32`, `float16`, `bfloat16` | `float32` |
| `DECISION_MAX_LENGTH` | Input truncation in tokens (`none` — no truncation) | `256` |
| `DECISION_CHECKPOINT_DIR` | Directory with head packs | `checkpoints` |

A production-ready set with comments is in [`.env.example`](https://github.com/slavabars/decision-cascade/blob/main/.env.example) (`cp .env.example .env`, then `set -a; . ./.env; set +a`). What was actually applied — including defaults and parsed values — is shown by `GET /info`, block `config`: encoder, device, dtype, truncation, batch, pack directory.

Input truncation and dtype are the cheapest latency levers: `256 → 64` saves 2.3×, and `bfloat16` on GPU saves another 2.5×. Measurements are in [`docs/en/latency.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/latency.md).

### All variables

Model selection is done through environment variables at server start (`api/server/main.py` → `create_service`):

| Variable | Purpose | Default |
|---|---|---|
| `DECISION_MODEL_ID` | Model name on HF Hub | — (hash encoder) |
| `DECISION_FEATURE_DIM` | Feature dimension | `768` |
| `DECISION_MAX_LENGTH` | Encoder input truncation, tokens (`none` — no truncation) | `256` |
| `DECISION_ENCODE_BATCH` | Batch size for state encoding (1–4096) | `16` |
| `DECISION_ENCODER_KIND` | Text encoder kind: `causal` (LM) or `encoder` (BERT-like) | `causal` |
| `DECISION_DEVICE` | Encoder device: `auto`, `cpu`, `cuda`, `cuda:N`, `mps` | `auto` |
| `DECISION_DTYPE` | Encoder weight type: `float32`, `float16`, `bfloat16` | `float32` |
| `DECISION_CHECKPOINT_DIR` | Head checkpoint directory | `checkpoints` |
| `DECISION_CHOICE_HEAD` | Choice head: `linear` or `option_scoring` (shared scorer over option embeddings) | `linear` |
| `DECISION_UNTRAINED` | Behaviour without trained heads: `allow`, `refuse`, `fallback`, `auto` | `auto` |
| `DECISION_BACKEND` | Decision executor: `local`, `http` or `cascade` | `local` |
| `DECISION_BACKEND_URL` | Base URL of an external SystemOne service | — |
| `DECISION_BACKEND_MODEL` | External model name (the `model` field) | `remote` |
| `DECISION_BACKEND_MODALITIES` | External backend modalities | `text` |
| `DECISION_BACKEND_TIMEOUT` | Budget for one external call, seconds (all retries inside) | `60` |
| `DECISION_BACKEND_RETRIES` | Retries on network/429/5xx (0 — no retries) | `1` |
| `DECISION_WARMUP` | Load head packs at startup (needed for an honest `/ready`) | `1` |
| `DECISION_LOG_FORMAT` | Log format: `text`, `json` or empty (do not change) | empty |
| `DECISION_LOG_LEVEL` | Log level (`DEBUG`, `INFO`, `WARNING`, …) | `INFO` |
| `DECISION_OTEL` | Enable OpenTelemetry traces | `0` |
| `DECISION_OTEL_EXPORTER` | `console` or `otlp`/`otlp-http` | `otlp` when an endpoint is set |
| `DECISION_OTEL_ENDPOINT` | OTLP HTTP endpoint (also `OTEL_EXPORTER_OTLP_ENDPOINT`) | — |
| `DECISION_OTEL_SAMPLE_RATIO` | Trace sample ratio `[0, 1]` | `1.0` |
| `DECISION_OTEL_SERVICE_NAME` | `service.name` in the trace resource | `decision-cascade` |
| `DECISION_CASCADE_FALLBACK_URL` | Fallback URL for `cascade` | — (required) |
| `DECISION_CASCADE_FALLBACK_MODEL` | Fallback model name | `remote` |
| `DECISION_CASCADE_FALLBACK_MODALITIES` | Fallback modalities | `text` |
| `DECISION_CASCADE_THRESHOLD` | Confidence threshold for escalation (0–1) | `0.6` |
| `DECISION_CASCADE_RISK_BUDGET` | Error budget for the risk-aware cascade (0–1); enables the mode | — (threshold) |
| `DECISION_RISK_MODEL_PATH` | Trained `P(error)` estimator file | `<checkpoint>/risk.json` |
| `DECISION_RISK_FEW_SHOT_N` | Examples before retraining the risk model per question (`>= 2`; `0`/`1` disables) | `10` |
| `DECISION_DRIFT_ECE` | ECE threshold above which `/v1/stats` flags a drifting question | `0.15` |
| `DECISION_DRIFT_MIN_EXAMPLES` | Minimum accumulated examples for the `drift` flag | `20` |
| `DECISION_ASYNC_MAX_JOBS` | Maximum in-memory jobs | `32` |
| `DECISION_ASYNC_MAX_STATES` | Maximum states in one async job | `10000` |
| `DECISION_ASYNC_MAX_PAIRS` | Maximum `states × questions` pairs | `65536` |
| `DECISION_ASYNC_TTL_SECONDS` | Job result TTL | `3600` |
| `DECISION_RISK_GATE_DELTA` | Hard-gate certificate tolerance (`> 0` loosens, `< 0` tightens) | `0.0` |
| `DECISION_CASCADE_POLICY` | Escalation policy: `""`/`threshold`/`confidence`, `benefit`, `conformal` | `""` (threshold) |
| `DECISION_PRICE_TABLE` | External model prices per call: JSON file or inline JSON (`models` + `default_per_call_usd`) | empty — price unknown |
| `DECISION_CONFORMAL_PATH` | Conformal certificate file (threshold with an error-share guarantee) | `<checkpoint>/conformal.json` |
| `DECISION_FEEDBACK_PATH` | Feedback journal file (JSONL): few-shot examples and `q` counters survive restarts | empty — memory only |
| `DECISION_FEEDBACK_BACKEND` | Feedback journal backend: `jsonl` or `sqlite` (WAL, dedup, retention) | `jsonl` |
| `DECISION_DECISION_LOG` | Decision audit journal file (JSONL); `DELETE /v1/decisions/{id}` | empty — disabled |
| `DECISION_DECISION_LOG_STATE` | Write `state` to the audit log (explicit opt-in, PII) | `0` |
| `DECISION_DECISION_LOG_KEY_FILE` | AES-256-GCM key for `state` in the audit (hex/base64, file `600`); following lines are previous keys | empty — plaintext `state` |
| `DECISION_DECISION_LOG_TTL_HOURS` | Audit record TTL | `168` |
| `DECISION_DECISION_LOG_MAX_EVENTS` | Maximum audit records | `100000` |
| `DECISION_DECISION_LOG_MAX_BYTES` | Maximum audit bytes | `50000000` |
| `DECISION_ABSTAIN_CONFIDENCE` | `policy.mode=abstain` threshold | `0.6` |
| `DECISION_MAX_RISK_BUDGET` | Server ceiling for `policy.risk_budget` | `1.0` |
| `DECISION_MAX_COST_UNITS` | Server ceiling for `policy.max_cost_units` | `1.0` |
| `DECISION_MAX_COST_USD` | Server ceiling for `policy.max_cost_usd` | `1.0` |
| `DECISION_MAX_LATENCY_MS` | Server ceiling for `policy.latency_ms` | `5000` |
| `DECISION_PACK_REPO` | Packs from Hugging Face: `owner/name@revision` (beta); mutually exclusive with `DECISION_CHECKPOINT_DIR` | — (local packs) |
| `DECISION_PACK_CACHE` | Cache for downloaded packs | `~/.cache/decision-cascade/packs` |
| `DECISION_PACK_PUBKEY` | Ed25519 public key for manifest signatures (base64/hex/PEM) | project's built-in key |
| `DECISION_PACK_PUBKEY_FILE` | File with public keys: one per line, `#` for comments | — |
| `DECISION_PACK_REQUIRE_SIGNATURE` | Reject unsigned pack manifests | `0` |
| `DECISION_QUESTION_ROUTER` | Question-name paraphrase router: `off`/`exact`/`embedding` | `off` |
| `DECISION_QUESTION_ROUTER_THRESHOLD` | Cosine threshold for `embedding` | `0.9` |
| `DECISION_CASCADE_EXPLORE` | Share of exploratory escalations: decisions the policy would keep local are sent out to estimate `q` honestly (0–1) | `0` |
| `DECISION_CASCADE_EXPLORE_SEED` | Seed for exploratory escalations | — (random) |
| `DECISION_VISION_MODEL_ID` | CLIP/SigLIP for local `images` | — (no vision) |
| `DECISION_VISION_DIM` | Vision encoder feature dimension (1–8192) | `512` |
| `DECISION_MEDIA_ROOT` | Allow-listed directory for `images`/`videos` from disk; required when vision is enabled | — (required) |
| `DECISION_MEDIA_MAX_BYTES` | Maximum media file size | `10000000` |
| `DECISION_MEDIA_MAX_PIXELS` | Maximum pixels per image/frame | `40000000` |
| `DECISION_VIDEO` | Video: `auto` (by ffmpeg availability), `on` (require ffmpeg), `off` | `auto` |
| `DECISION_VIDEO_MAX_SECONDS` | Maximum video duration | `120` |
| `DECISION_VIDEO_TIMEOUT` | Timeout for `ffprobe`/`ffmpeg` per clip, seconds | `10` |
| `DECISION_MAX_BODY_BYTES` | Maximum request body; `0` disables the built-in limit | `2097152` |
| `DECISION_MAX_QUESTIONS` | Maximum questions per request | `256` |
| `DECISION_MAX_OPTIONS` | Maximum options/levels | `255` |
| `DECISION_MAX_OPTION_CHARS` | Maximum option/level/criterion length | `1024` |
| `DECISION_HEADS_CACHE_SIZE` | LRU head cache: how many question sets to keep | `64` |
| `DECISION_HEADS_INDEX_DIR` | Shared checkpoint-selection index for multiple workers; empty — disabled | — |
| `DECISION_HEADS_INDEX_VERIFY_SHA` | Verify the checkpoint `sha256` on every index hit (expensive) | `false` |
| `DECISION_STATS_TOKEN` | Bearer token for `GET /v1/stats`; empty — endpoint open on the local perimeter | — |

The actual device and type can be set at launch:

```bash
DECISION_MODEL_ID=openai-community/gpt2 \
DECISION_DEVICE=cuda DECISION_DTYPE=bfloat16 \
  .venv/bin/python -m uvicorn api.server.main:app --port 8000
```

`auto` selects CUDA when available, otherwise CPU. An unavailable device is an explicit error (no silent fallback), and `float16` on CPU is rejected. The encoder always returns CPU tensors, so heads and the feature cache behave identically on any device.

The default text encoder is a causal LM (`GemmaStateEncoder`, `AutoModelForCausalLM`). For bidirectional encoder-only models (BERT-like) set `DECISION_ENCODER_KIND=encoder`; the service then uses `TransformerStateEncoder` (`AutoModel`) with the same masked mean-pooling:

```bash
DECISION_MODEL_ID=bert-base-uncased DECISION_ENCODER_KIND=encoder \
DECISION_DEVICE=cuda \
  .venv/bin/python -m uvicorn api.server.main:app --port 8000
```

### Local multimodality

The local backend accepts `images`/`videos` when the service has a vision encoder. Each encoder advertises its modalities (`VisionEncoder.modalities`), and the service aggregates them into `Capabilities`, so `/v1/systemone` rejects exactly the modalities it does not support.

```bash
# CLIP/SigLIP is enabled by an environment variable: any contrastive vision model
# with get_image_features (for example google/siglip-base-patch16-224).
# Video is decoded by ffmpeg; without it the service advertises images only.
# DECISION_MEDIA_ROOT is required: without an allow-list the service does not read disk paths.
DECISION_VISION_MODEL_ID=openai/clip-vit-base-patch32 \
DECISION_MEDIA_ROOT=/srv/decision-model/media \
  uvicorn api.server.main:app --port 8000
```

Without `DECISION_MEDIA_ROOT`, `images`/`videos` accept only `bytes` and `data:` URIs (base64); disk paths are rejected. With a root, the service rejects symlinks, FIFOs/devices and files larger than `DECISION_MEDIA_MAX_BYTES`, and limits pixels with `DECISION_MEDIA_MAX_PIXELS`.

Video requires `ffmpeg` and `ffprobe` (4.4+): `ffprobe` reads duration and frame size, `ffmpeg` returns `max_frames` PNG frames, which are encoded by the same vision encoder. Without ffmpeg the service starts with images only and logs a warning; `DECISION_VIDEO=on` turns missing ffmpeg into a startup error, `DECISION_VIDEO=off` disables video explicitly. Limits are `DECISION_VIDEO_MAX_SECONDS` and `DECISION_VIDEO_TIMEOUT`; `decision doctor` shows the ffmpeg version and video status.

State features and media are fused: the modality vector is mean-pooled and projected into the text feature dimension, then added to each question's features (weight `media_kwargs.media_weight`, default `0.5`; `max_frames` controls the number of video frames). For offline tests and services where a deterministic signal is enough, there is `HashVisionEncoder`.

```python
from api.server.service import DecisionService
from src.encoder.vision import HashVisionEncoder

svc = DecisionService(seed=0, vision_encoder=HashVisionEncoder(dim=64))
svc.modalities  # frozenset({'text', 'image', 'video'})
svc.decide("state", QUESTIONS, images=["shot.png"], videos=["clip.mp4"])
```

### Backends: local heads or an external model

`/v1/systemone` is served by a backend. The default is local heads (`local`, text only). With `DECISION_BACKEND=http` and `DECISION_BACKEND_URL`, the service becomes a proxy to any external SystemOne-compatible service — Cloudflare Clef / Clef-Flash (Workers AI, SGLang, vLLM), Perplexity Decider, and so on:

```bash
DECISION_BACKEND=http \
DECISION_BACKEND_URL=http://127.0.0.1:30000 \
DECISION_BACKEND_MODEL=clef-flash \
DECISION_BACKEND_MODALITIES=text,image,video \
  uvicorn api.server.main:app --port 8000
```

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

`AsyncDecisionClient` mirrors the same API on `httpx.AsyncClient`, and a dependency-free TypeScript client with `index.d.ts` lives in [`sdk/typescript`](https://github.com/slavabars/decision-cascade/blob/main/sdk/typescript/README.md). It is published on npm as [`decision-cascade-sdk`](https://www.npmjs.com/package/decision-cascade-sdk): `npm install decision-cascade-sdk`.

`state` is an **opaque string**, not JSON: the server never parses it, sorts its keys or normalizes whitespace, and the string goes into the encoder prompt as is. If your state is a JSON object, serialize it canonically on the client (`json.dumps(..., sort_keys=True, separators=(",", ":"))` or `api.sdk.client.canonical_state`): key order and whitespace are part of the prompt, so two semantically identical requests with different key order produce different features. Pass a mapping and `DecisionClient` does this for you; a plain string is sent verbatim. Option order is part of the question contract too: it enters the prompt and `questions_signature`, and a `linear` head binds logits to option positions, so a trained pack must keep its order. `option_scoring` accepts a different option set, but embeddings are still computed in the order you send.

## API reference

| Method and path | What it does |
|---|---|
| `POST /decisions` | One state and many typed questions; the main endpoint |
| `POST /decisions/batch` | Synchronous batch of states |
| `POST /decisions/batch/jobs` | Asynchronous batch job (beta); `GET /decisions/batch/jobs/{id}` |
| `POST /v1/systemone` | SystemOne protocol: `model`, `state`, `questions`, optional `images`/`videos`; response `answers` + `usage` |
| `POST /v1/feedback` | Labelled decision feedback for few-shot risk and `q` updates |
| `DELETE /v1/decisions/{decision_id}` | Delete an audited decision |
| `GET /v1/questions` | Question catalogue from packs: name, type, signature, ECE, gate |
| `GET /v1/stats` | Aggregated counters and calibration; optional bearer token |
| `GET /info` | Applied configuration: backend, modalities, engine, `config`, pricing, media |
| `GET /health`, `GET /ready`, `GET /metrics` | Liveness, readiness and Prometheus metrics |
| `GET /console` | Local HTML console (beta) |

A `/decisions` request:

```json
{
  "state": "Stripe checkout has been failing for 3 days, we are losing revenue",
  "questions": {
    "urgent": {"type": "noul", "instructions": "Is the customer reporting urgency?"},
    "team": {"type": "choice", "instructions": "Which team should take it?",
             "options": ["billing", "integration", "sales", "support"]},
    "severity": {"type": "score", "instructions": "How upset is the customer?",
                 "levels": ["calm", "mild", "angry", "furious"]}
  }
}
```

The response contains `schema_version`, `decisions`, `trained` and optional `usage` (`calls`, `route`, `escalated`, `cost_usd`, `latency_ms`). Noul returns `noul` and `confidence`; Choice returns `choice`, `probabilities` and `confidence`; Score returns `score`, `probabilities`, `confidence` and `legend`. `confidence` is a probability, not a logit.

`state` is an **opaque string**: the server never parses it, sorts keys or normalizes whitespace. If your state is JSON, serialize it canonically on the client (`json.dumps(..., sort_keys=True, separators=(",", ":"))` or `api.sdk.client.canonical_state`). Option order is part of the question contract and `questions_signature`; a trained linear head binds logits to option positions, so keep the order used at training time.

Limits: `DECISION_MAX_BODY_BYTES` (2 MiB by default), `DECISION_MAX_QUESTIONS` (256), `DECISION_MAX_OPTIONS` (255), `DECISION_MAX_OPTION_CHARS` (1024), media `DECISION_MEDIA_MAX_BYTES`/`DECISION_MEDIA_MAX_PIXELS`, video `DECISION_VIDEO_MAX_SECONDS`/`DECISION_VIDEO_TIMEOUT`. Errors are typed and documented in [`docs/en/troubleshooting.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/troubleshooting.md); examples: `UNTRAINED_HEADS`, `MODALITY_NOT_SUPPORTED`, `BACKEND_UNAVAILABLE`, `MEDIA_INVALID`.

`/v1/systemone` is the compatibility surface for Jev-style clients. It accepts `model`, `state`, `questions` and optional `images`/`videos`; the local backend answers directly, while `DECISION_BACKEND=http|cascade` proxies to an external service. The MCP server exposes `capabilities`, `decide`, `feedback` and `calibrate` over stdio, and optional loopback HTTP with `DECISION_MCP_TOKEN`.

### Perimeter and authentication

The server intentionally has **no built-in authentication, CORS or rate limiting**. Run it on `127.0.0.1` and put a reverse proxy with TLS, authentication and limits in front of it. `DECISION_STATS_TOKEN` protects only `GET /v1/stats`; `DECISION_MCP_TOKEN` protects MCP HTTP. Do not publish the port directly to the internet. Details and the threat model are in [`SECURITY.md`](https://github.com/slavabars/decision-cascade/blob/main/SECURITY.md).

## Evaluation

The project measures four things: quality (accuracy/F1), calibration (ECE/Brier), selective risk (coverage vs risk, conformal), and cost/latency (p50/p95 per phase and per correct decision). Every number in this README comes from a run in the repository; raw JSON is attached to releases.

```bash
# public datasets and competitor comparison
.venv/bin/python -m eval.report --specs public --limit 800
.venv/bin/python -m eval.competitors --specs public --limit 200

# calibration and temperature scaling
.venv/bin/python -m eval.calibration --specs public

# latency sweep: CPU/GPU, truncation, batch
.venv/bin/python -m eval.latency.sweep --specs public
```

- **Calibration:** temperature scaling is fitted on a held-out slice and accepted only if ECE and Brier do not get worse (`accept_calibration`). The README reports ECE drops from 0.144 to 0.024 on AG News and from 0.547 to 0.024 on RouterBench without changing accuracy; the Russian sentiment dataset goes from 0.176 to 0.022.
- **Conformal:** the conformal cascade chooses a threshold with fixed-sequence testing over a fixed grid (Learn then Test), so multiplicity does not silently eat the guarantee. Strict `alpha=0.05` requires about twice the calibration data and honestly refuses when it cannot certify. See [`docs/en/conformal.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/conformal.md).
- **Drift:** `DECISION_DRIFT_ECE` and `DECISION_DRIFT_MIN_EXAMPLES` control when `/v1/stats` flags a question; feedback retraining and the do-not-harm gate are documented in [`docs/en/exploration.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/exploration.md).
- **Leaderboard:** a reproducible competitor leaderboard with run artifacts, manifest and hashes is in [`docs/en/leaderboard.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/leaderboard.md).

Synthetic domains (`support`, email, SQL, moderation) check the pipeline, not domain quality: their splits are trivially separable. Public numbers are on AG News and RouterBench; for your domain you need your own labels.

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

### SFT and RLCD

The repository contains the full loop:

- **SFT** (`training/sft/`) fine-tunes heads on labelled state/question/answer examples.
- **RLCD** (`training/rlcd/`) is reinforcement learning for calibrated decisions: a GRPO-like objective that optimises calibration directly, not only accuracy.
- **Recipe** (`training/recipe/`) builds packs: `train_heads`, `calibrate_temperature`, `pack_init`, `export_onnx`, `publish_hf` (the publisher is maintainer tooling).
- **Domains** include `public` (AG News), `ru_sentiment`, `email`, `sql`, `moderation` and `routerbench`; `--specs` selects the generator and questions.

```bash
# SFT on your own JSONL: {"state": ..., "labels": {"question": value}}
.venv/bin/python -m training.sft.train --data data/train.jsonl --out-dir checkpoints/sft

# RLCD calibration after SFT
.venv/bin/python -m training.rlcd.train --checkpoint-dir checkpoints/sft --out-dir checkpoints/rlcd
```

A pack can also be built from feedback without a full training run:

```bash
decision pack init --from feedback.jsonl --question refund --out checkpoints/packs/refund
```

`pack init` uses 10–50 labelled examples, trains only the requested heads, calibrates temperature, and applies the do-not-harm gate: if the new pack is worse than the control on held-out data, the output directory is not created. With 10–20 examples temperature often stays 1.0; that is recorded honestly in `temperature.json` and `metadata.json`.

Feedback retraining uses `POST /v1/feedback`, a JSONL or SQLite journal, a few-shot risk model per question and a control run before accepting a new pack. The exact contract is in [`docs/stability.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/stability.md) and [`docs/en/exploration.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/exploration.md).

### Packs and reproducibility

A pack is a directory `packs/<name>/{heads.pt, metadata.json, temperature.json}`; on Hugging Face it also has `manifest.json` with sha256 and an optional Ed25519 signature. The service verifies the manifest, every file hash and the signature before using a pack; a broken cache is re-downloaded, and a download failure is a startup error, not a silent fallback to random heads. See [`docs/en/huggingface.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/huggingface.md).

## Deploy

```bash
sudo bash deploy/ubuntu/install.sh   # or deploy/centos/install.sh
```

Installs a venv, a hardened systemd template unit (`decision-api@api`: `NoNewPrivileges`, `ProtectSystem=strict`, `ProtectHome`, `ReadWritePaths`, `MemoryMax`; never runs as root) and reads `DECISION_*` from `.env` (`EnvironmentFile=-<project>/.env`; without the file the service runs on defaults). Production variable set with comments: [`.env.example`](https://github.com/slavabars/decision-cascade/blob/main/.env.example). `GET /info` shows what was actually applied (`config`: encoder, device, dtype, truncation, batch, packs). Upgrade, rollback, backup and restore — [`docs/deploy.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/deploy.md).

### Production notes

- The service listens on `127.0.0.1` by default in the examples. For a network deployment, bind to a private interface and put nginx/traefik with TLS and authentication in front.
- The systemd template unit runs as a dedicated user with `NoNewPrivileges`, `ProtectSystem=strict`, `ProtectHome`, `ReadWritePaths` and `MemoryMax`; it never runs as root.
- Configuration is read from `.env` (`EnvironmentFile=-<project>/.env`); without the file the service uses defaults. Restart after changing environment variables.
- Upgrade/rollback: install the new release, run `decision doctor`, restart the unit, and keep the previous release directory for rollback. Backup and restore cover the pack cache, feedback journal and audit journal — see [`docs/en/deploy.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/deploy.md).
- Health: `/health` is liveness, `/ready` is readiness (packs loaded when `DECISION_WARMUP=1`), `/metrics` is Prometheus. Use `/ready` in the proxy health check, not `/health`.

## Observability

- `GET /metrics` exposes low-cardinality Prometheus counters/histograms: requests, latency, decisions, escalations, untrained refusals, readiness, loaded heads.
- `GET /v1/stats` returns aggregates and calibration by question; `DECISION_STATS_TOKEN` can require a bearer token. It never returns `state` or user text.
- Logs are text or JSON (`DECISION_LOG_FORMAT=json`) and include `decision.request_id`; `state`, images and feedback bodies are not logged. This is enforced by `tests/test_logging_privacy.py`.
- OpenTelemetry is opt-in (`DECISION_OTEL=1`): spans cover HTTP, encoder, heads and external calls; attributes exclude `state` and text. OTLP HTTP or console exporter.
- Drift: `/v1/stats` flags a question when ECE exceeds `DECISION_DRIFT_ECE` with at least `DECISION_DRIFT_MIN_EXAMPLES` examples.
- Alerts and the full metric list are in [`docs/en/observability.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/en/observability.md).

## Repository structure

```text
src/            core: encoder/, decision_head/, sampler/, backends/, risk.py,
                conformal.py, schemas.py, packs_hub.py, media/
api/            FastAPI server (server/) and Python SDK (sdk/)
eval/           calibration, latency, datasets, competitor benchmark, leaderboard, drift
training/       SFT, RLCD and the recipe (heads, calibration, pack init, ONNX, publish)
examples/       quickstart, cascade, batch, protocol, integrations, ops, vision, games
deploy/         Ubuntu/CentOS installers, systemd units, shared shell library
docs/           user documentation; docs/en/ is the English mirror
tests/          pytest suite, including security, privacy and contract tests
scripts/        bootstrap, wheel smoke test, llms builder, Kaggle dataset
data/           generated datasets and benchmark reports (gitignored)
checkpoints/    head packs (gitignored)
```

`README.md` is the English default; `README.ru.md` is the full Russian version. Both are maintained as equal, complete descriptions.

## Limitations and plans

- **Default heads are random.** The `hash` quickstart shows the wire format, not quality. Meaningful numbers require a pack from Hugging Face or SFT/RLCD on your labels. This is the most important limitation.
- **No hosted SaaS.** There is no managed endpoint, SLA or UI. The project is a local engine; you own deployment, labels and calibration.
- **Synthetic domains are pipeline checks.** `support`, email, SQL and moderation splits are easy; public AG News/RouterBench numbers are the honest comparison. For your domain, measure again.
- **GPU and media have real costs.** gemma-4-12B needs ~24 GB and CUDA; video needs ffmpeg and bounded CPU; large inputs need `DECISION_MAX_LENGTH`.
- **Beta surfaces exist.** Option-scoring, encoder fine-tuning, media, audit, async jobs and some CLI/SDK surfaces are beta; the exact list is in [`docs/stability.md`](https://github.com/slavabars/decision-cascade/blob/main/docs/stability.md). The `1.x` contract is stable, but beta surfaces may change in minor versions.
- **The project is small.** Jev has a commercial product; Laya, Kev and Nimble have larger communities. The differentiator is the combination of a local runtime, a versioned typed contract, calibration and an explicit escalation policy.

## Security

The server intentionally has **no built-in authentication, CORS or rate limiting** and is designed for a local or trusted perimeter. Run it on `127.0.0.1` and put a reverse proxy with TLS, authentication and limits in front; do not publish the port directly to the internet. `DECISION_STATS_TOKEN` protects `/v1/stats`, `DECISION_MCP_TOKEN` protects MCP HTTP, and the MCP HTTP transport binds to loopback only.

`state` is not written to logs; the audit journal writes it only with an explicit opt-in and AES-256-GCM when `DECISION_DECISION_LOG_KEY_FILE` is set. Media is read only inside `DECISION_MEDIA_ROOT`; symlinks, devices and oversized files are rejected. Report vulnerabilities privately via [`SECURITY.md`](https://github.com/slavabars/decision-cascade/blob/main/SECURITY.md), not a public issue.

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

Game walkthroughs are available in English too: [chess](https://github.com/slavabars/decision-cascade/blob/main/examples/games/chess/README.en.md), [maze](https://github.com/slavabars/decision-cascade/blob/main/examples/games/maze/README.en.md), [snake](https://github.com/slavabars/decision-cascade/blob/main/examples/games/snake/README.en.md) and [dino](https://github.com/slavabars/decision-cascade/blob/main/examples/games/dino/README.en.md).

The Russian originals of the translated pages are in [`docs/`](https://github.com/slavabars/decision-cascade/tree/main/docs); the risk-aware cascade page there also carries the full measurement log.

## Tests, lint, coverage

```bash
.venv/bin/python -m pytest                      # 1685 passed, 10 skipped (no GPU)
.venv/bin/python -m pytest --cov=src --cov=api  # coverage gate 90% (pyproject)
.venv/bin/python -m ruff check src api eval training tests examples scripts
shellcheck -x $(git ls-files '*.sh')
.venv/bin/python -m pytest tests/test_repo_hygiene.py -q
```

GPU tests are expected when a change touches `DECISION_DEVICE`, CUDA/MPS, tensor placement, latency, memory or the GPU path:

```bash
.venv/bin/python -m pytest -m gpu
```

Model tests need a real encoder and weights:

```bash
DECISION_RUN_MODEL_TESTS=1 .venv/bin/python -m pytest -m model
```

CI runs ruff, shellcheck, `uv lock --check`, `pip-audit`, the full test suite with the coverage gate, a wheel smoke test, and a nightly regression on the released packs (quality deltas and a latency budget). Security and privacy tests cover API limits, MCP HTTP, logging, audit and archive safety; there is no property-based fuzzing yet.

## Contributing

Issues and pull requests are welcome. Start with [`CONTRIBUTING.md`](https://github.com/slavabars/decision-cascade/blob/main/CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](https://github.com/slavabars/decision-cascade/blob/main/CODE_OF_CONDUCT.md). For security reports, use the private channel in [`SECURITY.md`](https://github.com/slavabars/decision-cascade/blob/main/SECURITY.md) — do not open a public issue.

## License

Apache-2.0. `SystemOne` is an external protocol (Jev / TypeSafe AI); the names are kept as-is for compatibility.
