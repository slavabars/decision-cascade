"""SQLite-журнал обратной связи: WAL, дедуп, ретенция, два процесса и CLI."""
from __future__ import annotations

import json
import multiprocessing
import os
import sqlite3

import pytest

from api.cli import EXIT_OK, EXIT_USAGE, main
from src.feedback_store import (
    FeedbackStore,
    SQLiteFeedbackStore,
    create_feedback_store,
)


def _record(index: int) -> dict:
    return {"kind": "benefit", "question": f"q{index}", "correct": True}


def test_factory_defaults_to_jsonl_and_honours_env(clean_env, tmp_path):
    path = tmp_path / "feedback.jsonl"
    assert isinstance(create_feedback_store(path), FeedbackStore)

    clean_env.setenv("DECISION_FEEDBACK_BACKEND", "sqlite")
    assert isinstance(create_feedback_store(path), SQLiteFeedbackStore)

    clean_env.setenv("DECISION_FEEDBACK_BACKEND", "magic")
    with pytest.raises(ValueError, match="DECISION_FEEDBACK_BACKEND"):
        create_feedback_store(path)


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv("DECISION_FEEDBACK_BACKEND", raising=False)
    return monkeypatch


def test_append_load_and_deduplicate(tmp_path):
    store = SQLiteFeedbackStore(tmp_path / "feedback.sqlite")
    store.append([_record(0), _record(1)])
    store.append([_record(0)])  # повторный POST — дубликат
    records = store.load()
    assert [record["question"] for record in records] == ["q0", "q1"]
    assert store.records_written == 2


def test_wal_and_private_permissions(tmp_path):
    path = tmp_path / "feedback.sqlite"
    SQLiteFeedbackStore(path).append([_record(0)])

    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert os.stat(path).st_mode & 0o777 == 0o600


def test_retention_keeps_newest(tmp_path):
    store = SQLiteFeedbackStore(tmp_path / "feedback.sqlite", limit=3)
    store.append([_record(index) for index in range(5)])
    records = store.load()
    assert [record["question"] for record in records] == ["q2", "q3", "q4"]
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 3


def test_other_process_rows_are_visible(tmp_path):
    path = tmp_path / "feedback.sqlite"
    first = SQLiteFeedbackStore(path)
    second = SQLiteFeedbackStore(path)

    first.append([_record(0)])
    assert [record["question"] for record in second.load()] == ["q0"]

    second.append([_record(1)])
    assert [record["question"] for record in first.load()] == ["q0", "q1"]


def _append_worker(path: str, index: int) -> None:
    SQLiteFeedbackStore(path).append([_record(index)])


def test_two_processes_write_without_loss(tmp_path):
    path = tmp_path / "feedback.sqlite"
    SQLiteFeedbackStore(path)  # схема и WAL до форка/спавна
    context = multiprocessing.get_context("spawn")
    workers = [
        context.Process(target=_append_worker, args=(str(path), index))
        for index in (10, 11)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(30)
        assert worker.exitcode == 0

    questions = {
        record["question"] for record in SQLiteFeedbackStore(path).load()
    }
    assert {"q10", "q11"} <= questions


def test_unknown_schema_version_is_skipped(tmp_path, caplog):
    path = tmp_path / "feedback.sqlite"
    store = SQLiteFeedbackStore(path)
    store.append([_record(0)])
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO feedback (v, kind, record, dedup_key, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (999, "benefit", json.dumps(_record(1)), "legacy", 0.0),
        )
        conn.execute(
            "INSERT INTO feedback (v, kind, record, dedup_key, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (1, "benefit", "not json", "broken-json", 0.0),
        )
        conn.execute(
            "INSERT INTO feedback (v, kind, record, dedup_key, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (1, "benefit", "[]", "broken-shape", 0.0),
        )
        conn.execute(
            "INSERT INTO feedback (v, kind, record, dedup_key, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (1, "other", json.dumps({"kind": "other", "question": "q2"}), "broken-kind", 0.0),
        )
    fresh = SQLiteFeedbackStore(path)
    with caplog.at_level("WARNING"):
        assert [record["question"] for record in fresh.load()] == ["q0"]
    assert any("другой версией схемы" in message for message in caplog.messages)


def test_directory_path_is_rejected(tmp_path):
    directory = tmp_path / "journal"
    directory.mkdir()
    with pytest.raises(ValueError, match="directory"):
        SQLiteFeedbackStore(directory)


def test_cli_stats_jsonl(tmp_path, capsys, clean_env):
    path = tmp_path / "feedback.jsonl"
    FeedbackStore(path).append([_record(0), {"kind": "risk", "question": "q"}])

    assert (
        main(
            [
                "feedback",
                "stats",
                "--path",
                str(path),
                "--backend",
                "jsonl",
                "--json",
            ]
        )
        == EXIT_OK
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 2
    assert payload["kinds"] == {"benefit": 1, "risk": 1}
    assert payload["backend"] == "jsonl"


def test_cli_stats_sqlite_human(tmp_path, capsys, clean_env):
    path = tmp_path / "feedback.sqlite"
    SQLiteFeedbackStore(path).append([_record(0)])
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(path))
    clean_env.setenv("DECISION_FEEDBACK_BACKEND", "sqlite")

    assert main(["feedback", "stats"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "1 событие" in out
    assert "benefit=1" in out
    assert "sqlite" in out


def test_cli_stats_requires_path(tmp_path, capsys, clean_env):
    assert main(["feedback", "stats", "--json"]) == EXIT_USAGE
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "DECISION_FEEDBACK_PATH" in payload["error"]



def test_stats_groups_without_loading_records(tmp_path, monkeypatch):
    path = tmp_path / "feedback.sqlite"
    store = SQLiteFeedbackStore(path)
    store.append([_record(0), {"kind": "risk", "question": "q"}])

    def fail() -> list[dict]:
        raise AssertionError("stats must not load records")

    monkeypatch.setattr(store, "load", fail)
    assert store.stats() == {"total": 2, "kinds": {"benefit": 1, "risk": 1}}


def test_stats_skips_corrupt_records_and_respects_limit(tmp_path):
    path = tmp_path / "feedback.sqlite"
    store = SQLiteFeedbackStore(path, limit=2)
    store.append([_record(0), _record(1), _record(2)])
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO feedback (v, kind, record, dedup_key, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (1, "benefit", "not json", "broken", 0),
        )

    assert store.stats() == {"total": 2, "kinds": {"benefit": 2}}


def test_stats_handles_empty_sqlite_file(tmp_path):
    path = tmp_path / "empty.sqlite"
    path.write_bytes(b"")
    assert SQLiteFeedbackStore(path, read_only=True).stats() == {
        "total": 0,
        "kinds": {},
    }


def test_read_only_store_loads_but_never_writes(tmp_path):
    path = tmp_path / "feedback.sqlite"
    SQLiteFeedbackStore(path).append([_record(0)])
    reader = SQLiteFeedbackStore(path, read_only=True)
    assert [record["question"] for record in reader.load()] == ["q0"]
    with pytest.raises(RuntimeError, match="read-only"):
        reader.append([_record(1)])


def test_append_rolls_back_whole_batch_on_error(tmp_path, monkeypatch):
    path = tmp_path / "feedback.sqlite"
    store = SQLiteFeedbackStore(path)
    calls = {"count": 0}
    real_dumps = json.dumps

    def flaky(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise ValueError("boom")
        return real_dumps(*args, **kwargs)

    monkeypatch.setattr("src.feedback_store.json.dumps", flaky)
    with pytest.raises(ValueError, match="boom"):
        store.append([_record(0), _record(1)])

    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 0


def test_newer_sqlite_schema_is_rejected(tmp_path):
    path = tmp_path / "feedback.sqlite"
    SQLiteFeedbackStore(path)
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA user_version=99")
    with pytest.raises(RuntimeError, match="newer"):
        SQLiteFeedbackStore(path)


def test_cli_stats_sqlite_does_not_create_missing_file(tmp_path, capsys):
    path = tmp_path / "missing.sqlite"
    assert (
        main(
            [
                "feedback",
                "stats",
                "--path",
                str(path),
                "--backend",
                "sqlite",
                "--json",
            ]
        )
        == EXIT_USAGE
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "нет" in payload["error"]
    assert not path.exists()


def test_cli_stats_sqlite_rejects_jsonl_file(tmp_path, capsys):
    path = tmp_path / "feedback.jsonl"
    FeedbackStore(path).append([_record(0)])
    assert (
        main(
            [
                "feedback",
                "stats",
                "--path",
                str(path),
                "--backend",
                "sqlite",
                "--json",
            ]
        )
        == EXIT_USAGE
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "SQLite" in payload["error"]


def test_sqlite_journal_restores_in_risk_cascade(tmp_path, monkeypatch):
    import numpy as np

    from api.server.main import _engine_info
    from src.backends.base import BackendResult, Capabilities
    from src.backends.cascade import RiskAwareCascadeBackend
    from src.risk import LEGACY_FEATURE_NAMES, ErrorRiskModel
    from src.schemas import NoulResult

    class _Stub:
        def __init__(self, name, value):
            self.name = name
            self.value = value
            self.capabilities = Capabilities(modalities=frozenset({"text"}))

        def decide(self, state, questions, *, images=None, videos=None, **kwargs):
            return BackendResult(
                decisions={
                    name: NoulResult(noul=self.value, confidence=self.value)
                    for name in questions
                },
                usage={"calls": 1},
            )

        def close(self):
            pass

    model = ErrorRiskModel(
        weights=np.array([-20.0, 0.0, 0.0]),
        bias=14.0,
        feature_names=LEGACY_FEATURE_NAMES,
    )
    path = tmp_path / "feedback.sqlite"
    monkeypatch.setenv("DECISION_FEEDBACK_BACKEND", "sqlite")

    def build():
        return RiskAwareCascadeBackend(
            _Stub("local", 0.55),
            _Stub("remote", 0.99),
            model,
            risk_budget=0.5,
            few_shot_n=3,
            feedback_path=path,
        )

    first = build()
    first.add_examples(
        "b", [NoulResult(noul=0.55, confidence=0.55)], [True]
    )
    assert first.example_counts == {"b": 1}

    restored = build()
    assert restored.restored_examples == 1
    assert restored.example_counts == {"b": 1}
    assert _engine_info(restored)["feedback_restored"] == 1


def test_empty_sqlite_file_is_empty_journal(tmp_path, capsys):
    path = tmp_path / "empty.sqlite"
    path.write_bytes(b"")
    assert (
        main(
            [
                "feedback",
                "stats",
                "--path",
                str(path),
                "--backend",
                "sqlite",
                "--json",
            ]
        )
        == EXIT_OK
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 0
