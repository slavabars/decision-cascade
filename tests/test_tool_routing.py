"""Tool-routing: JSONL, обучение option-scoring пака и синтетический замер."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.tool_routing.core import (
    TOOLS,
    generate_examples,
    run_tool_routing,
    tool_specs,
)
from training.recipe.tool_routing import (
    build_tool_routing_pack,
    main,
    read_tool_routing,
)


def _write(path: Path, examples: list[dict]) -> Path:
    rows = []
    for index, example in enumerate(examples):
        rows.append(
            json.dumps(
                {
                    "id": str(index),
                    "state": example["state"],
                    "tools": [
                        {"name": name, "description": description}
                        for name, description in TOOLS.items()
                    ],
                    "correct": example["labels"]["tool"],
                },
                ensure_ascii=False,
            )
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_tool_routing_spec_has_descriptions():
    spec = tool_specs()["tool"]
    assert spec.options == tuple(TOOLS)
    assert spec.criteria["weather"] == TOOLS["weather"]


def test_read_tool_routing_validates_tools(tmp_path):
    path = _write(tmp_path / "tools.jsonl", generate_examples(2, 0))
    examples, tools = read_tool_routing(path)
    assert len(examples) == 10
    assert tools == TOOLS

    broken = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    broken["tools"] = [{"name": "search", "description": "find"}]
    path.write_text(json.dumps(broken) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_tool_routing(path)


def test_build_tool_routing_pack_writes_after_gate(tmp_path):
    source = _write(tmp_path / "tools.jsonl", generate_examples(12, 0))
    out = tmp_path / "pack"

    report = build_tool_routing_pack(
        source, out, encoder_name="hash", dim=64, steps=300, seed=0
    )

    assert report["gate"]["accepted"] is True
    assert report["written"] is True
    assert (out / "heads.pt").is_file()
    assert (out / "metadata.json").is_file()
    assert (out / "dataset.jsonl").is_file()


def test_tool_routing_benchmark_hash(tmp_path):
    from api.server.service import HashStateEncoder

    report = run_tool_routing(
        HashStateEncoder(64),
        train_steps=50,
        seeds=(0,),
        n_per_tool=4,
        repeats=1,
    )

    assert report["tools"] == sorted(TOOLS)
    assert report["summary"]["accuracy"]["mean"] > report["per_seed"][0]["chance"]
    assert report["summary"]["p50_ms"]["mean"] > 0.0
    assert report["per_seed"][0]["cost_units_per_decision"] == 0.0


def test_tool_routing_gate_rejects_and_dry_run_returns_3(tmp_path):
    source = _write(tmp_path / "tools.jsonl", generate_examples(12, 0))
    out = tmp_path / "rejected"

    report = build_tool_routing_pack(
        source, out, encoder_name="hash", dim=64, steps=200, min_gain=1.0
    )
    code = main(
        [
            "--from",
            str(source),
            "--out",
            str(out),
            "--min-gain",
            "1.0",
            "--dry-run",
        ]
    )

    assert report["gate"]["accepted"] is False
    assert report["written"] is False
    assert not (tmp_path / "noise-pack").exists()
    assert not out.exists()
    assert code == 3


def test_tool_routing_cli_rejects_broken_jsonl(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text('["not", "an", "object"]\n', encoding="utf-8")

    assert main(["--from", str(path), "--out", str(tmp_path / "pack")]) == 2


@pytest.mark.parametrize(
    "mutate",
    [
        lambda row: row["tools"].append(dict(row["tools"][0])),
        lambda row: row["tools"][0].pop("description"),
        lambda row: row.__setitem__("correct", "missing"),
        lambda row: row["tools"].pop(),
    ],
)
def test_read_tool_routing_rejects_invalid_rows(tmp_path, mutate):
    path = _write(tmp_path / "tools.jsonl", generate_examples(2, 0))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    mutate(rows[0])
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        read_tool_routing(path)


def test_tool_routing_gate_rejects_noise(tmp_path):
    path = tmp_path / "noise.jsonl"
    names = list(TOOLS)
    rows = [
        json.dumps(
            {
                "state": "noise",
                "tools": [
                    {"name": name, "description": TOOLS[name]} for name in names
                ],
                "correct": names[index % len(names)],
            },
            ensure_ascii=False,
        )
        for index in range(60)
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    report = build_tool_routing_pack(
        path, tmp_path / "noise-pack", encoder_name="hash", dim=64, steps=200
    )

    assert report["gate"]["accepted"] is False
    assert report["written"] is False


def test_tool_routing_gate_rejects_option_scoring_worse_than_linear(tmp_path):
    source = _write(tmp_path / "tools.jsonl", generate_examples(12, 0))
    out = tmp_path / "worse"

    report = build_tool_routing_pack(
        source,
        out,
        encoder_name="hash",
        dim=64,
        steps=200,
        choice_head="option_scoring",
        min_gain=1.0,
    )

    assert report["gate"]["accepted"] is False
    assert report["gate"]["reason"] == "worse_than_linear"
    assert report["written"] is False
    assert not out.exists()
