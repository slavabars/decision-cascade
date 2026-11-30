"""``decision pack init``: сборка пака из меток, гейт и запрет записи."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from api.cli import EXIT_OK, EXIT_USAGE, main
from src.sampler.questions import NoulSpec, questions_signature
from training.recipe.pack_init import build_pack, check_output, read_labeled


def _examples(path: Path, count: int = 30) -> Path:
    rows = []
    for index in range(count):
        positive = index % 2 == 0
        state = (
            f"please refund my payment number {index} immediately"
            if positive
            else f"no refund needed for order {index}, keep the item"
        )
        rows.append(json.dumps({"state": state, "labels": {"refund": 1 if positive else 0}}))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_pack_init_writes_accepted_pack(tmp_path):
    source = _examples(tmp_path / "feedback.jsonl")
    packs = tmp_path / "packs"
    packs.mkdir()
    packs.chmod(0o775)
    out = packs / "refund"

    report = build_pack(
        source,
        out,
        question="refund",
        steps=300,
        seed=0,
        min_new_gain=-1.0,  # фокус теста — запись, гейт проверяется отдельно
    )

    assert report["gate"]["accepted"] is True
    assert report["written"] is True
    assert (out / "heads.pt").is_file()
    assert (out / "metadata.json").is_file()
    assert (out / "temperature.json").is_file()
    assert (out / "dataset.jsonl").is_file()
    assert out.stat().st_mode & 0o777 == 0o775
    metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["encoder"] == "hash"
    assert metadata["feature_dim"] == 64
    assert metadata["questions"]["refund"]["type"] == "noul"
    assert metadata["questions_signature"] == questions_signature(
        {"refund": NoulSpec(instructions="Ответьте на вопрос: refund")}
    )
    assert metadata["dataset"]["n"] == 30
    assert metadata["dataset"]["path"] == "feedback.jsonl"
    assert metadata["calibration"]["fitted_on"] == "holdout"
    assert metadata["splits"]["train"] + metadata["splits"]["val"] == 30


def test_pack_init_rejects_when_gate_fails(tmp_path):
    source = _examples(tmp_path / "feedback.jsonl")
    out = tmp_path / "refund"
    report = build_pack(
        source,
        out,
        question="refund",
        steps=20,
        min_new_gain=1.1,
        seed=0,
    )
    assert report["gate"]["accepted"] is False
    assert report["written"] is False
    assert not out.exists()


def test_pack_init_dry_run_does_not_write(tmp_path):
    source = _examples(tmp_path / "feedback.jsonl")
    out = tmp_path / "refund"
    report = build_pack(
        source,
        out,
        question="refund",
        steps=20,
        dry_run=True,
        min_new_gain=-1.0,
    )
    assert report["written"] is False
    assert not out.exists()


def test_pack_init_requires_ten_examples(tmp_path):
    source = _examples(tmp_path / "feedback.jsonl", count=9)
    with pytest.raises(ValueError, match="минимум 10"):
        build_pack(source, tmp_path / "refund", question="refund")


def test_pack_init_validates_labels(tmp_path):
    source = tmp_path / "feedback.jsonl"
    source.write_text(
        "\n".join(
            json.dumps({"state": f"s{index}", "labels": {"refund": 2}})
            for index in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="noul label"):
        read_labeled(source, "refund", NoulSpec(instructions="refund"))


def test_pack_init_rejects_non_empty_out(tmp_path):
    out = tmp_path / "refund"
    out.mkdir()
    (out / "old.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="не пуст"):
        check_output(out)


def test_pack_init_rejects_symlink_out(tmp_path):
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "refund"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        check_output(link)


def test_cli_pack_init_json_and_reject(tmp_path, capsys):
    source = _examples(tmp_path / "feedback.jsonl")
    out = tmp_path / "refund"

    assert (
        main(
            [
                "pack",
                "init",
                "--from",
                str(source),
                "--question",
                "refund",
                "--out",
                str(out),
                "--steps",
                "20",
                "--min-new-gain",
                "-1",
                "--json",
            ]
        )
        == EXIT_OK
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["written"] is True
    assert payload["question"] == "refund"

    rejected = tmp_path / "refund-reject"
    assert (
        main(
            [
                "pack",
                "init",
                "--from",
                str(source),
                "--question",
                "refund",
                "--out",
                str(rejected),
                "--steps",
                "20",
                "--min-new-gain",
                "1.1",
                "--json",
            ]
        )
        == EXIT_USAGE
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert not rejected.exists()


def test_pack_init_requires_positive_steps(tmp_path):
    source = _examples(tmp_path / "feedback.jsonl")
    out = tmp_path / "refund"
    with pytest.raises(ValueError, match="steps must be >= 1"):
        build_pack(source, out, question="refund", steps=0)
    assert not out.exists()


def test_pack_init_caps_examples(tmp_path):
    source = _examples(tmp_path / "feedback.jsonl", count=51)
    with pytest.raises(ValueError, match="не больше 50"):
        build_pack(source, tmp_path / "refund", question="refund")


def test_pack_init_supports_choice_and_score(tmp_path):
    choice_source = tmp_path / "choice.jsonl"
    choice_source.write_text(
        "\n".join(
            json.dumps(
                {
                    "state": f"ticket {index}",
                    "labels": {"route": "billing" if index % 2 else "tech"},
                }
            )
            for index in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    report = build_pack(
        choice_source,
        tmp_path / "route",
        question="route",
        kind="choice",
        options=("billing", "tech"),
        steps=20,
        min_new_gain=-1.0,
    )
    assert report["written"] is True

    score_source = tmp_path / "score.jsonl"
    score_source.write_text(
        "\n".join(
            json.dumps(
                {"state": f"ticket {index}", "labels": {"urgency": index % 3}}
            )
            for index in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    report = build_pack(
        score_source,
        tmp_path / "urgency",
        question="urgency",
        kind="score",
        levels=("low", "mid", "high"),
        steps=20,
        min_new_gain=-1.0,
    )
    assert report["written"] is True


def test_cli_pack_init_json_error(tmp_path, capsys):
    assert (
        main(
            [
                "pack",
                "init",
                "--from",
                str(tmp_path / "missing.jsonl"),
                "--question",
                "refund",
                "--out",
                str(tmp_path / "refund"),
                "--json",
            ]
        )
        == EXIT_USAGE
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "не найден" in payload["error"]


def test_pack_init_rejects_symlink_parent(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        check_output(link / "refund")
