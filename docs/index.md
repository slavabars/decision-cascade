---
layout: default
title: decision-cascade
description: "Local engine for typed, calibrated decisions: Noul/Choice/Score, cost-aware cascade, MCP tools and the SystemOne protocol."
---

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "SoftwareApplication",
  "name": "decision-cascade",
  "applicationCategory": "DeveloperApplication",
  "operatingSystem": "Linux, macOS, Windows",
  "description": "Local engine for typed, calibrated decisions (Noul/Choice/Score) with a cost-aware cascade, MCP tools and the SystemOne protocol.",
  "url": "https://slavabars.github.io/decision-cascade/",
  "codeRepository": "https://github.com/slavabars/decision-cascade",
  "downloadUrl": "https://pypi.org/project/decision-cascade/",
  "license": "https://github.com/slavabars/decision-cascade/blob/main/LICENSE",
  "softwareVersion": "1.16.4",
  "programmingLanguage": "Python",
  "sameAs": [
    "https://github.com/slavabars/decision-cascade",
    "https://pypi.org/project/decision-cascade/",
    "https://huggingface.co/slavabars/decision-cascade-packs",
    "https://github.com/slavabars/decision-cascade/blob/main/llms.txt"
  ]
}
</script>

# decision-cascade

Local, machine-native decisions instead of generated text. A state becomes features, decision heads return **typed, calibrated probabilities** — Noul (yes/no), Choice, Score — and the expensive LLM is called only when confidence is low.

- **Machine context:** [`llms.txt`](llms.txt) and [`llms-full.txt`](https://github.com/slavabars/decision-cascade/blob/main/llms-full.txt)
- **Install:** `pip install decision-cascade`
- **MCP:** `decision mcp --stdio` (`capabilities`, `decide`, `feedback`, `calibrate`)
- **Source:** [GitHub](https://github.com/slavabars/decision-cascade)
- **Weights:** [Hugging Face packs](https://huggingface.co/slavabars/decision-cascade-packs)
- **Space:** [Hugging Face Space](https://huggingface.co/spaces/slavabars/decision-cascade)
- **PyPI:** [decision-cascade](https://pypi.org/project/decision-cascade/)

## Why

- probabilities you can threshold, log and calibrate, not prose;
- a cheap local step first, a strong model only when the cascade decides to pay;
- ECE/Brier calibration, risk-aware, benefit and conformal policies;
- MCP server and Python/TypeScript SDKs for agents;
- Apache-2.0, runs offline on CPU with a hash encoder.

## Docs

| English | Русский |
| --- | --- |
| [Agent integration](en/agent-integration.md) | [Интеграция для агентов](agent-integration.md) |
| [Comparison with Jev and open peers](en/comparison.md) | [Сравнение с Jev и открытыми соседями](comparison.md) |
| [MCP](en/mcp.md) | [MCP](mcp.md) |
| [Benchmarks](en/benchmarks.md) | [Бенчмарки](benchmarks.md) |
| [Tool routing](en/tool-routing.md) | [Маршрутизация инструментов](tool-routing.md) |
| [Stability](en/stability.md) | [Стабильность](stability.md) |
| [Deploy](en/deploy.md) | [Деплой](deploy.md) |
| [Troubleshooting](en/troubleshooting.md) | [Диагностика](troubleshooting.md) |

## Cite

```text
decision-cascade (1.16.4). Local engine for typed, calibrated decisions.
https://github.com/slavabars/decision-cascade
https://doi.org/10.5281/zenodo.25134118
```

The concept DOI [10.5281/zenodo.24901894](https://doi.org/10.5281/zenodo.24901894) always resolves to the latest release. `CITATION.cff` and `codemeta.json` are in the repository root. The release artifacts are on [GitHub Releases](https://github.com/slavabars/decision-cascade/releases).
