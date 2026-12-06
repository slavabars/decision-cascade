"""Собирает Kaggle-датасет с агрегированными метриками бенчмарков.

Датасет не содержит текстов исходных наборов: только accuracy/Brier/ECE по
вопросам, reliability-диаграммы и латентность. Так его можно публиковать, не
перевыпуская лицензии AG News и RouterBench.

    .venv/bin/python scripts/build_kaggle_dataset.py \
        --gpt2-report data/kaggle/report_ag_news_gpt2 \
        --hash-report data/kaggle/report_ag_news_hash \
        --latency data/kaggle/latency_hash_cpu.json \
        --out dist/kaggle/decision-cascade-benchmarks
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "slavabars/decision-cascade-benchmarks"
TITLE = "decision-cascade: calibrated decisions benchmark"
LICENSE = "CC-BY-4.0"

README = """# decision-cascade benchmarks

Aggregate results of the local decision engine `decision-cascade` {version}: typed
Noul/Choice/Score decisions with calibrated probabilities, a cost-aware cascade and
the SystemOne protocol. The dataset contains metrics only — no source texts.

## Contents

| File | What it is |
| --- | --- |
| `benchmarks.csv` | one row per question: accuracy, Brier and ECE before/after training |
| `metrics_ag_news_gpt2.json` | full report on AG News with the gpt2 encoder (768-d) |
| `metrics_ag_news_hash.json` | the same pipeline with the offline hash encoder |
| `latency_hash_cpu.json` | in-process latency on CPU, 50 runs after 5 warmups |
| `reliability_*.png` | reliability diagrams for the trained heads |

## Method

Train and test splits are fixed by `--seed 0`; the test split is never used for
training or calibration. `accuracy` is exact-match, `brier` is the multiclass Brier
score, `ece` is expected calibration error with 15 equal-width bins. Untrained rows
are the same architecture with zero training steps — they show what calibration
adds, not a tuned baseline. The gpt2 report uses 3600 train / 1000 test examples;
the hash report uses the same split.

Latency is measured in process on CPU with the hash encoder and includes encode,
head lookup and decision phases; it is not an HTTP round-trip.

## Reproduce

```bash
python -m eval.report.run --specs public --encoder openai-community/gpt2 \\
    --dim 768 --train-steps 500 --limit 4000 --out-dir data/kaggle/report_ag_news_gpt2
python -m eval.latency.run --json --n 50 --warmup 5 --dim 768 --device cpu
python scripts/build_kaggle_dataset.py
```

## License

Metrics and diagrams: CC BY 4.0. Code: Apache-2.0. Source datasets keep their own
terms; no rows or texts from them are redistributed here.

- Code: https://github.com/slavabars/decision-cascade
- Docs: https://slavabars.github.io/decision-cascade/
- Site: https://dc.dcns.ru/
- Weights: https://huggingface.co/slavabars/decision-cascade-packs
"""


def _version() -> str:
    text = (ROOT / "src" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'__version__ = "([^"]+)"', text)
    return match.group(1) if match else "unknown"


def _rows(metrics: dict[str, Any], dataset: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, question in metrics.get("questions", {}).items():
        row: dict[str, Any] = {
            "dataset": dataset,
            "encoder": metrics.get("encoder", ""),
            "question": name,
            "type": question.get("type", ""),
        }
        for phase in ("untrained", "trained"):
            for key in ("accuracy", "brier", "ece"):
                row[f"{key}_{phase}"] = question.get(phase, {}).get(key)
        rows.append(row)
    return rows


def build(
    out_dir: Path,
    *,
    gpt2_report: Path | None = None,
    hash_report: Path | None = None,
    latency: Path | None = None,
) -> Path:
    """Собирает каталог датасета и возвращает его путь."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for label, source in (("ag_news_gpt2", gpt2_report), ("ag_news_hash", hash_report)):
        if source is None or not (source / "metrics.json").is_file():
            continue
        metrics = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
        rows.extend(_rows(metrics, label))
        shutil.copy2(source / "metrics.json", out_dir / f"metrics_{label}.json")
        for png in sorted(source.glob("reliability_*.png")):
            shutil.copy2(png, out_dir / f"{label}_{png.name}")

    if latency is not None and latency.is_file():
        shutil.copy2(latency, out_dir / "latency_hash_cpu.json")

    columns = [
        "dataset",
        "encoder",
        "question",
        "type",
        "accuracy_untrained",
        "accuracy_trained",
        "brier_untrained",
        "brier_trained",
        "ece_untrained",
        "ece_trained",
    ]
    with (out_dir / "benchmarks.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    version = _version()
    readme = README.format(version=version)
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    metadata = {
        "title": TITLE,
        "id": DATASET_ID,
        "licenses": [{"name": LICENSE}],
        "subtitle": "Accuracy, Brier, ECE and CPU latency for calibrated decisions",
        "description": readme,
    }
    (out_dir / "dataset-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpt2-report", type=Path, default=None)
    parser.add_argument("--hash-report", type=Path, default=None)
    parser.add_argument("--latency", type=Path, default=None)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "dist" / "kaggle" / "decision-cascade-benchmarks"
    )
    args = parser.parse_args(argv)
    out = build(
        args.out,
        gpt2_report=args.gpt2_report,
        hash_report=args.hash_report,
        latency=args.latency,
    )
    files = sorted(p.name for p in out.iterdir() if p.is_file())
    print(f"dataset {DATASET_ID} -> {out} ({date.today().isoformat()})")
    for name in files:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
