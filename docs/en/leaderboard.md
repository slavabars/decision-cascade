# Leaderboard

[Русский](../leaderboard.md)

The table is built from real `eval.competitors.run` artifacts; every row is checked against the manifest (`docs/leaderboard.json`): dataset, example count and file sha256. `Brier`/`ECE` are averaged over the dataset questions.

`remote` is a real external service; `baseline` is a self-hosted stand-in (`eval.competitors.serve`), not the vendor; `mock` is a deterministic pipeline stand-in. Do not attribute stand-in numbers to Clef/Laya/Perplexity.

## public (n=200)

| # | Participant | Kind | Accuracy | Brier | ECE | p50, ms | p95, ms | Escalations | Model |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | local-gpt2 | local heads | 0.873 | 0.165 | 0.064 | 9.7 | 13.7 | 0.0% | gpt2 + public-gpt2 |
| 2 | clef-flash | remote service | 0.855 | 0.215 | 0.082 | 130.1 | 155.5 | 0.0% | Clef-Flash Q4_K_M |
| 3 | qwen2.5-0.5b | self-hosted baseline | 0.675 | 0.351 | 0.113 | 106.7 | 142.7 | 0.0% | Qwen2.5-0.5B-Instruct |
| 4 | laya | remote service | 0.662 | 0.401 | 0.231 | 15.7 | 19.5 | 0.0% | Laya (zero-shot) |

## routerbench (n=200)

| # | Participant | Kind | Accuracy | Brier | ECE | p50, ms | p95, ms | Escalations | Model |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | local-gpt2 | local heads | 0.542 | 0.459 | 0.049 | 21.0 | 23.3 | 0.0% | gpt2 + routerbench-gpt2 |
| 2 | clef-flash | remote service | 0.442 | 0.551 | 0.225 | 169.6 | 225.3 | 0.0% | Clef-Flash Q4_K_M |
| 3 | laya | remote service | 0.312 | 0.641 | 0.283 | 27.2 | 39.3 | 0.0% | Laya (zero-shot) |

## support (n=200)

| # | Participant | Kind | Accuracy | Brier | ECE | p50, ms | p95, ms | Escalations | Model |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | local-gpt2 | local heads | 0.915 | 0.092 | 0.042 | 45.4 | 46.7 | 0.0% | gpt2 + reference |
| 2 | clef-flash | remote service | 0.667 | 0.411 | 0.208 | 304.5 | 310.3 | 0.0% | Clef-Flash Q4_K_M |
| 3 | laya | remote service | 0.500 | 0.607 | 0.241 | 13.3 | 14.6 | 0.0% | Laya (zero-shot) |
| 4 | smollm2-135m | self-hosted baseline | 0.216 | 0.653 | 0.216 | 220.5 | 222.7 | 0.0% | SmolLM2-135M-Instruct |
