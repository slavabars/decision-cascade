"""Batch CLI: JSONL -> JSONL, resume, шарды, ошибки строк и прогресс."""
from __future__ import annotations

import json

import httpx
import pytest

from api.batch import parse_shard, read_shared_questions, run_batch
from api.cli import EXIT_OK, EXIT_USAGE, main


def _write(path, count: int, *, with_questions: bool = True) -> None:
    rows = []
    for index in range(count):
        row = {"id": index, "state": f"state {index}"}
        if with_questions:
            row["questions"] = {"q": {"type": "noul", "instructions": "?"}}
        rows.append(json.dumps(row))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _decide(row):
    return {"echo": row["state"]}


def test_run_batch_writes_results_in_order(tmp_path):
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    _write(source, 3)

    stats = run_batch(source, target, _decide)

    assert stats.processed == 3
    assert stats.ok
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert [row["id"] for row in rows] == ["0", "1", "2"]
    assert rows[0]["result"] == {"echo": "state 0"}


def test_resume_skips_finished_ids(tmp_path):
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    _write(source, 3)

    def flaky(row):
        if row["id"] == "1":
            raise RuntimeError("временная ошибка")
        return {"ok": True}

    first = run_batch(source, target, flaky)
    assert first.processed == 2
    assert first.failed == 1
    assert [json.loads(line)["id"] for line in target.read_text().splitlines()] == [
        "0",
        "2",
    ]

    second = run_batch(source, target, _decide, resume=True)
    assert second.skipped == 2
    assert second.processed == 1
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert [row["id"] for row in rows] == ["0", "2", "1"]


def test_resume_repairs_partial_line(tmp_path):
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    _write(source, 2)
    target.write_text('{"id": "0", "result": {}}\n{"id": "1"', encoding="utf-8")

    stats = run_batch(source, target, _decide, resume=True)

    assert stats.skipped == 1
    assert stats.processed == 1
    lines = target.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["id"] == "1"


def test_line_errors_do_not_stop_batch(tmp_path):
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    lines = [
        '{"id": "ok", "state": "s", "questions": {"q": {"type": "noul"}}}',
        "{not json",
        '{"id": "no-state", "questions": {"q": {"type": "noul"}}}',
        '{"id": "ok2", "state": "s", "questions": {"q": {"type": "noul"}}}',
    ]
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")

    stats = run_batch(source, target, _decide)

    assert stats.processed == 2
    assert stats.failed == 2
    assert any("строка 2" in error for error in stats.errors)
    assert any("state" in error for error in stats.errors)
    assert [json.loads(line)["id"] for line in target.read_text().splitlines()] == [
        "ok",
        "ok2",
    ]


def test_shards_partition_rows_without_overlap(tmp_path):
    source = tmp_path / "in.jsonl"
    _write(source, 5)
    seen = []
    for index in range(2):
        target = tmp_path / f"out-{index}.jsonl"
        stats = run_batch(source, target, _decide, shard=(index, 2))
        assert stats.processed == (3 if index == 0 else 2)
        seen.extend(json.loads(line)["id"] for line in target.read_text().splitlines())
    assert sorted(seen) == ["0", "1", "2", "3", "4"]


def test_shared_questions_are_used(tmp_path):
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    _write(source, 1, with_questions=False)
    seen = {}

    def decide(row):
        seen.update(row["questions"])
        return {}

    stats = run_batch(
        source,
        target,
        decide,
        shared_questions={"topic": {"type": "noul"}},
    )
    assert stats.processed == 1
    assert seen == {"topic": {"type": "noul"}}


def test_batch_handles_ten_thousand_rows(tmp_path):
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    _write(source, 10_000)

    progress = []
    stats = run_batch(
        source,
        target,
        _decide,
        progress=progress.append,
        progress_every=5000,
    )

    assert stats.processed == 10_000
    assert stats.ok
    assert len(progress) >= 2
    assert sum(1 for _ in target.open()) == 10_000


def test_read_shared_questions_and_parse_shard(tmp_path):
    path = tmp_path / "questions.json"
    path.write_text('{"q": {"type": "noul"}}', encoding="utf-8")
    assert read_shared_questions(path) == {"q": {"type": "noul"}}
    assert parse_shard("1/4") == (1, 4)
    for bad in ("1", "4/4", "x/2", "0/0"):
        with pytest.raises(ValueError):
            parse_shard(bad)


class _Response:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {"decisions": {}}
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload


class _Client:
    def __init__(
        self,
        *,
        down: bool = False,
        fail_post: bool = False,
        fail_status: int = 500,
        fail_payload=None,
    ):
        self.down = down
        self.fail_post = fail_post
        self.fail_status = fail_status
        self.fail_payload = fail_payload
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get(self, path):
        if self.down:
            raise httpx.ConnectError("down")
        return _Response()

    def post(self, path, json):
        self.calls.append(json)
        if self.fail_post:
            payload = self.fail_payload or {"error": {"code": "BOOM"}}
            return _Response(self.fail_status, payload)
        return _Response()


def _patch_client(monkeypatch, client):
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)


def test_cli_batch_writes_output_and_json_summary(tmp_path, monkeypatch, capsys):
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    _write(source, 2)
    client = _Client()
    _patch_client(monkeypatch, client)

    assert (
        main(
            [
                "batch",
                "--in",
                str(source),
                "--out",
                str(target),
                "--progress-every",
                "1000",
                "--json",
            ]
        )
        == EXIT_OK
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["processed"] == 2
    assert payload["failed"] == 0
    assert len(client.calls) == 2
    assert client.calls[0]["state"] == "state 0"


def test_cli_batch_server_error_is_reported(tmp_path, monkeypatch, capsys):
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    _write(source, 1)
    _patch_client(monkeypatch, _Client(fail_post=True))

    assert (
        main(["batch", "--in", str(source), "--out", str(target), "--json"])
        == EXIT_USAGE
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["failed"] == 1
    assert "HTTP 500" in payload["errors"][0]


def test_cli_batch_unreachable_service_fails_before_writing(
    tmp_path, monkeypatch, capsys
):
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    _write(source, 1)
    _patch_client(monkeypatch, _Client(down=True))

    assert main(["batch", "--in", str(source), "--out", str(target)]) == EXIT_USAGE
    assert "недоступен" in capsys.readouterr().err
    assert not target.exists()


def test_cli_batch_missing_input_is_usage_error(tmp_path, monkeypatch, capsys):
    _patch_client(monkeypatch, _Client())
    assert (
        main(
            [
                "batch",
                "--in",
                str(tmp_path / "missing.jsonl"),
                "--out",
                str(tmp_path / "out.jsonl"),
            ]
        )
        == EXIT_USAGE
    )
    assert "не найден" in capsys.readouterr().err


def test_cli_batch_bad_shard_is_argparse_error(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "batch",
                "--in",
                str(tmp_path / "in.jsonl"),
                "--out",
                str(tmp_path / "out.jsonl"),
                "--shard",
                "4/4",
            ]
        )
    assert excinfo.value.code == EXIT_USAGE


def test_blank_lines_do_not_shift_shards(tmp_path):
    source = tmp_path / "in.jsonl"
    source.write_text(
        '{"id": "a", "state": "s", "questions": {"q": {"type": "noul"}}}\n'
        "\n"
        '{"id": "b", "state": "s", "questions": {"q": {"type": "noul"}}}\n'
        "   \n"
        '{"id": "c", "state": "s", "questions": {"q": {"type": "noul"}}}\n',
        encoding="utf-8",
    )
    seen = {}
    for index in range(2):
        target = tmp_path / f"out-{index}.jsonl"
        run_batch(source, target, _decide, shard=(index, 2))
        seen[index] = [
            json.loads(line)["id"] for line in target.read_text().splitlines()
        ]
    assert seen == {0: ["a", "c"], 1: ["b"]}


def test_same_input_and_output_is_rejected(tmp_path):
    source = tmp_path / "in.jsonl"
    _write(source, 1)
    with pytest.raises(ValueError, match="различаться"):
        run_batch(source, source, _decide)


def test_non_object_and_missing_id_are_row_errors(tmp_path):
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    source.write_text(
        '[1, 2]\n'
        '{"state": "s", "questions": {"q": {"type": "noul"}}}\n'
        '{"id": "ok", "state": "s", "questions": {"q": {"type": "noul"}}}\n',
        encoding="utf-8",
    )
    stats = run_batch(source, target, _decide)
    assert stats.processed == 1
    assert stats.failed == 2
    assert any("JSON-объектом" in error for error in stats.errors)
    assert any("id" in error for error in stats.errors)


def test_progress_callback_called_at_finish(tmp_path):
    source = tmp_path / "in.jsonl"
    target = tmp_path / "out.jsonl"
    _write(source, 1)
    calls = []
    run_batch(source, target, _decide, progress=calls.append, progress_every=100)
    assert calls
    assert calls[-1].processed == 1


def test_repair_trailing_line_keeps_complete_prefix(tmp_path):
    from api.batch import repair_trailing_line

    path = tmp_path / "out.jsonl"
    path.write_bytes(b'{"id": "a"}\n{"id": "b"}\n{"id": "c"}')
    repair_trailing_line(path)
    assert path.read_bytes() == b'{"id": "a"}\n{"id": "b"}\n'
    path.write_bytes(b'{"id": "only"}')
    repair_trailing_line(path)
    assert path.read_bytes() == b""


def test_cli_batch_output_directory_is_usage_error(
    tmp_path, monkeypatch, capsys
):
    source = tmp_path / "in.jsonl"
    _write(source, 1)
    directory = tmp_path / "out"
    directory.mkdir()
    _patch_client(monkeypatch, _Client())

    assert (
        main(["batch", "--in", str(source), "--out", str(directory)])
        == EXIT_USAGE
    )
    err = capsys.readouterr().err
    assert "error:" in err
    assert "Traceback" not in err


def test_cli_batch_bad_questions_file(tmp_path, monkeypatch, capsys):
    source = tmp_path / "in.jsonl"
    _write(source, 1)
    questions = tmp_path / "questions.json"
    questions.write_text("{bad", encoding="utf-8")
    _patch_client(monkeypatch, _Client())

    assert (
        main(
            [
                "batch",
                "--in",
                str(source),
                "--out",
                str(tmp_path / "out.jsonl"),
                "--questions",
                str(questions),
            ]
        )
        == EXIT_USAGE
    )
    assert "questions" in capsys.readouterr().err


def test_cli_batch_http_error_does_not_echo_state(
    tmp_path, monkeypatch, capsys
):
    source = tmp_path / "in.jsonl"
    _write(source, 1)
    client = _Client(
        fail_post=True,
        fail_status=422,
        fail_payload={
            "detail": [
                {
                    "msg": "invalid question",
                    "input": "SECRET-STATE",
                }
            ]
        },
    )
    _patch_client(monkeypatch, client)

    assert (
        main(
            [
                "batch",
                "--in",
                str(source),
                "--out",
                str(tmp_path / "out.jsonl"),
                "--json",
            ]
        )
        == EXIT_USAGE
    )
    captured = capsys.readouterr()
    assert "SECRET-STATE" not in captured.out
    assert "SECRET-STATE" not in captured.err
    assert "invalid question" in captured.out


def test_cli_batch_redacts_base_url_token(tmp_path, monkeypatch, capsys):
    source = tmp_path / "in.jsonl"
    _write(source, 1)
    _patch_client(monkeypatch, _Client(down=True))

    assert (
        main(
            [
                "batch",
                "--in",
                str(source),
                "--out",
                str(tmp_path / "out.jsonl"),
                "--base-url",
                "https://user:super-secret@example.com/api?token=top",
            ]
        )
        == EXIT_USAGE
    )
    captured = capsys.readouterr()
    assert "super-secret" not in captured.out
    assert "super-secret" not in captured.err
    assert "token=top" not in captured.err
