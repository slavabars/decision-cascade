"""Kaggle-датасет: сборка каталога и метаданных без исходных текстов."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_kaggle_dataset as kaggle


def _report(tmp_path: Path, encoder: str) -> Path:
    report = tmp_path / f"report_{encoder}"
    report.mkdir()
    payload = {
        "specs": "public",
        "encoder": encoder,
        "feature_dim": 8,
        "train_steps": 10,
        "n_train": 8,
        "n_test": 4,
        "questions": {
            "urgent": {
                "type": "noul",
                "untrained": {"accuracy": 0.5, "brier": 0.25, "ece": 0.2},
                "trained": {"accuracy": 0.75, "brier": 0.18, "ece": 0.05},
            },
            "team": {
                "type": "choice",
                "untrained": {"accuracy": 0.25, "brier": 1.5, "ece": 0.7},
                "trained": {"accuracy": 0.75, "brier": 0.4, "ece": 0.1},
            },
        },
    }
    (report / "metrics.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    (report / "reliability_urgent.png").write_bytes(b"png")
    return report


def test_build_writes_metrics_csv_and_metadata(tmp_path):
    out = tmp_path / "dataset"
    kaggle.build(
        out,
        gpt2_report=_report(tmp_path, "gpt2"),
        hash_report=_report(tmp_path, "hash"),
        latency=None,
    )

    with (out / "benchmarks.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert {row["dataset"] for row in rows} == {"ag_news_gpt2", "ag_news_hash"}
    assert {row["question"] for row in rows} == {"urgent", "team"}

    metadata = json.loads((out / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert metadata["id"] == kaggle.DATASET_ID
    assert metadata["licenses"] == [{"name": "CC-BY-4.0"}]

    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "no source texts" in readme
    assert (out / "metrics_ag_news_gpt2.json").is_file()
    assert (out / "ag_news_gpt2_reliability_urgent.png").is_file()


def test_build_without_reports_keeps_header_only(tmp_path):
    out = tmp_path / "empty"
    kaggle.build(out, gpt2_report=None, hash_report=None, latency=None)
    lines = (out / "benchmarks.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("dataset,encoder,question,type")
