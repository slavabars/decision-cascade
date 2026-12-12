# decision-cascade compared with Jev and open decision engines

**English** · [Русский](../comparison.md)

`decision-cascade` is not a decision model. It is a local engine and runtime: you bring an encoder and, for real quality, a trained head pack; the engine turns a state into features and returns typed Noul / Choice / Score probabilities. That distinction matters when comparing it with hosted System One APIs and with open-weight decision models.

The comparison below is intentionally narrow. It covers the choices a team actually makes when it needs a decision layer: where data lives, which protocol the service speaks, how probabilities are calibrated, when an expensive model is called, and what it costs to operate.

## Hosted Jev vs local decision-cascade

| Criterion | Jev (TypeSafe AI, hosted) | decision-cascade (self-hosted) |
|---|---|---|
| Where data lives | Vendor cloud | Your machine or VPC |
| Pricing | Subscription / API credits | Apache-2.0, no per-call fee |
| Model | Closed, fixed by the vendor | You choose the encoder (`hash`, gpt2, gemma, CLIP for media) |
| Output contract | Vendor API | Versioned typed schema (`schema_version = "1"`), checked by the server and SDK |
| Protocol | `/v1/systemone` | `/v1/systemone` and `/decisions` |
| Calibration | Managed by the vendor | Temperature scaling, ECE/Brier, conformal certificates with multiplicity correction |
| Cascade | Not exposed | Risk-aware, benefit-aware and conformal policies; local-first, remote only on escalation |
| Domain training | Not available | SFT and RLCD in the repository; packs on Hugging Face |
| MCP | No | `decision mcp --stdio`, loopback HTTP opt-in |
| Operations | Managed endpoint | `uvicorn`, Docker, systemd; no built-in auth, so run it behind a gateway |
| Maturity | Commercial product | Stable 1.x contract, 1.16.4; small community |

**When Jev is the better choice:** you want a managed endpoint, no model operations, and a vendor SLA. **When decision-cascade is the better choice:** data cannot leave your perimeter, you need to own calibration and escalation policy, or you want to train heads on your own labels.

## Open engines and models

The open ecosystem is broader than "Jev vs one alternative". The table lists the closest peers, not every project in the category.

| Project | What it is | License | `/v1/systemone` | Calibration / uncertainty | Cascade | MCP | Train on your labels |
|---|---|---|---|---|---|---|---|
| **decision-cascade** | Local runtime + typed heads | Apache-2.0 | Yes | Temperature, ECE/Brier, conformal | Risk, benefit, conformal | Yes | SFT + RLCD |
| [Laya](https://github.com/NandhaKishorM/laya) | Open multilingual decision models | Open weights | Yes | Conformal sets and abstention in the Vega engine | Not the focus | No | Model fine-tuning |
| [jevos](https://github.com/feder-cr/jev) | Single-binary 1B decision model | MIT | Yes | Confidence only | No | No | No |
| [Kev](https://github.com/jaredpalmer/kev) | Open Qwen-based decision model family | Apache-2.0 | Yes | Model confidence | No | No | Training code included |
| [Nimble](https://github.com/bespokelabsai/nimble) | Open decision model family | Open weights | Yes | Model confidence | No | No | Model fine-tuning |
| [OpenDecision](https://github.com/deepanwadhwa/OpenDecision) | Local semantic decision engine | Open source | Partial / adapter | Describes its own confidence | No | No | Limited |

The table is a map, not a leaderboard. A model can be stronger on a public benchmark and still be the wrong choice if you need a local cascade, an audit trail, or a typed contract you control.

## What this project does not claim

- **It is not a foundation model.** Out of the box the heads are untrained; meaningful quality comes from a pack or from your own labels. The `hash` quickstart is a wire-format smoke test, not a quality demo.
- **It is not a hosted service.** There is no managed endpoint, no SLA and no vendor support. The server intentionally has no built-in authentication or rate limiting; put it behind a reverse proxy on a trusted network.
- **It is not the most mature option.** Jev has a commercial product; Laya, Kev and Nimble have larger communities. The differentiator here is the combination of a local runtime, a versioned typed contract, calibration tooling and an explicit escalation policy.
- **`verdict-engine` and `cascaded-llms` are not direct peers.** `verdict-engine` is a multi-agent reasoning engine, and `cascaded-llms` is research code for a NeurIPS paper. Neither is a local System One runtime, so comparing feature tables would be misleading.

## Numbers

On public datasets the repository reports AG News accuracy 0.873 for the local gpt2 pack vs 0.855 for Clef-Flash 9.4B and 0.662 for Laya 421M, and RouterBench accuracy 0.542 vs 0.442 and 0.312; p50 latency is 10 ms / 130 ms / 16 ms on AG News. The full tables, caveats and reproduction commands are in [benchmarks](benchmarks.md) and [competitor benchmark](../competitor-benchmark.md).

The synthetic `support` domain is a pipeline check, not evidence of domain quality. On your own data, recalibrate and re-measure; the repository ships the commands for both.

## Choosing

- Choose **Jev** if you want a managed decision API and do not want to operate a model.
- Choose **Laya / Kev / Nimble** if you want an open-weight model and will build the serving and calibration layer yourself.
- Choose **decision-cascade** if you want a local, typed decision layer with calibration and a cheap-to-strong cascade, and you are willing to own the deployment and the labels.
- Choose **a plain classifier** if your problem is single-label classification with a fixed label set and you do not need typed questions, probabilities and escalation in one contract.

The honest summary: this project is strongest when the decision is part of a larger system that must stay local, auditable and cost-aware. It is weakest when you need a turnkey hosted model.
