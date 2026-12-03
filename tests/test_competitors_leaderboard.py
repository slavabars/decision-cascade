"""Leaderboard: манифест, проверка артефактов, рендер и CI-сверка."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from eval.competitors.leaderboard import (
    LeaderboardError,
    collect_rows,
    load_manifest,
    main,
    render,
)

ROOT = Path(__file__).resolve().parents[1]


def _report(name: str, accuracy: float) -> dict:
    return {
        "name": name,
        "overall_accuracy": accuracy,
        "questions": {
            "q1": {"brier": 0.1, "ece": 0.05},
            "q2": {"brier": 0.3, "ece": 0.15},
        },
        "latency_ms": {"p50": 10.0, "p95": 20.0},
        "escalation_rate": 0.0,
    }


def _run(path: Path, *, spec: str = "support", n: int = 2, accuracy: float = 0.75) -> str:
    payload = {
        "specs": spec,
        "n": n,
        "reports": [
            _report("local", accuracy),
            _report("remote", accuracy - 0.1),
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(tmp_path: Path, **overrides) -> Path:
    run = tmp_path / "run.json"
    digest = _run(run)
    entry = {
        "participant": "local",
        "kind": "local",
        "spec": "support",
        "n": 2,
        "run": "run.json",
        "report": "local",
        "sha256": digest,
        "model": "gpt2",
        "created_at": "2026-12-03",
        "command": "python -m eval.competitors.run --specs support",
        "notes": "",
    }
    entry.update(overrides)
    path = tmp_path / "leaderboard.json"
    path.write_text(
        json.dumps({"v": 1, "submissions": [entry]}), encoding="utf-8"
    )
    return path


def test_manifest_roundtrip_and_render(tmp_path):
    manifest = _manifest(tmp_path)
    rows = collect_rows(load_manifest(manifest), manifest)
    assert len(rows) == 1
    assert rows[0].accuracy == 0.75
    assert rows[0].brier == pytest.approx(0.2)
    text = render(rows)
    assert "## support (n=2)" in text
    assert "| 1 | local | локальные головы | 0.750 |" in text
    assert "0.0%" in text


def test_baseline_kind_is_labelled_not_a_vendor(tmp_path):
    manifest = _manifest(tmp_path, kind="baseline", participant="smollm")
    rows = collect_rows(load_manifest(manifest), manifest)
    assert "self-hosted базлайн" in render(rows)


def test_english_render_switches_language(tmp_path):
    manifest = _manifest(tmp_path)
    rows = collect_rows(load_manifest(manifest), manifest)
    text = render(rows, lang="en")
    assert "[Русский](../leaderboard.md)" in text
    assert "local heads" in text


def test_rejects_hash_mismatch(tmp_path):
    manifest = _manifest(tmp_path, sha256="0" * 64)
    with pytest.raises(LeaderboardError, match="sha256"):
        load_manifest(manifest)


def test_rejects_path_traversal(tmp_path):
    manifest = _manifest(tmp_path, run="../run.json")
    with pytest.raises(LeaderboardError, match="inside|escapes"):
        load_manifest(manifest)


def test_rejects_unknown_report(tmp_path):
    manifest = _manifest(tmp_path, report="missing")
    submissions = load_manifest(manifest)
    with pytest.raises(LeaderboardError, match="no report"):
        collect_rows(submissions, manifest)


def test_rejects_spec_mismatch(tmp_path):
    manifest = _manifest(tmp_path, spec="public")
    submissions = load_manifest(manifest)
    with pytest.raises(LeaderboardError, match="specs"):
        collect_rows(submissions, manifest)


def test_rejects_n_mismatch(tmp_path):
    manifest = _manifest(tmp_path, n=99)
    submissions = load_manifest(manifest)
    with pytest.raises(LeaderboardError, match="run n"):
        collect_rows(submissions, manifest)


def test_rejects_duplicate_participant(tmp_path):
    run = tmp_path / "run.json"
    digest = _run(run)
    entry = {
        "participant": "local",
        "kind": "local",
        "spec": "support",
        "n": 2,
        "run": "run.json",
        "report": "local",
        "sha256": digest,
        "model": "gpt2",
        "created_at": "2026-12-03",
        "command": "cmd",
    }
    path = tmp_path / "leaderboard.json"
    path.write_text(
        json.dumps({"v": 1, "submissions": [entry, entry]}), encoding="utf-8"
    )
    with pytest.raises(LeaderboardError, match="duplicate"):
        load_manifest(path)


def test_cli_check_detects_stale_output(tmp_path):
    manifest = _manifest(tmp_path)
    out = tmp_path / "leaderboard.md"
    assert main(["--manifest", str(manifest), "--out", str(out)]) == 0
    assert main(["--manifest", str(manifest), "--out", str(out), "--check"]) == 0
    out.write_text("stale\n", encoding="utf-8")
    assert main(["--manifest", str(manifest), "--out", str(out), "--check"]) == 1


def test_cli_json_output(tmp_path, capsys):
    manifest = _manifest(tmp_path)
    assert main(["--manifest", str(manifest), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"][0]["participant"] == "local"


def test_repo_leaderboard_is_valid_and_docs_are_current():
    manifest = ROOT / "docs" / "leaderboard.json"
    submissions = load_manifest(manifest)
    rows = collect_rows(submissions, manifest)
    assert rows
    assert main(
        [
            "--manifest",
            str(manifest),
            "--out",
            str(ROOT / "docs" / "leaderboard.md"),
            "--lang",
            "ru",
            "--check",
        ]
    ) == 0
    assert main(
        [
            "--manifest",
            str(manifest),
            "--out",
            str(ROOT / "docs" / "en" / "leaderboard.md"),
            "--lang",
            "en",
            "--check",
        ]
    ) == 0
