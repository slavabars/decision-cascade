"""Tool-routing пак: state + инструменты -> выбор инструмента.

Формат входа — JSONL, по строке на пример::

    {"state": "посчитай 12 плюс 30",
     "tools": [{"name": "calculator", "description": "compute arithmetic"},
               {"name": "search", "description": "find documents"}],
     "correct": "calculator"}

Набор инструментов и их описания одинаковы во всём файле: голова учится
выбирать из него, а описания попадают в промпт варианта. Пак принимается,
только если выбранная голова лучше случайного выбора (по нижней границе
Уилсона) и, для ``option_scoring``, не хуже линейной головы на отложенной
части; иначе каталог не создаётся.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from eval.benchmark.core import evaluate_benchmark, train_benchmark
from src.encoder.caching import CachedEncoder
from src.sampler.questions import (
    ChoiceSpec,
    QuestionSpec,
    questions_signature,
    spec_to_dict,
)
from src.schemas import SCHEMA_VERSION
from training.feedback.run import recalibrate
from training.recipe.pack_init import (
    _write_pack,
    check_output,
    split_examples,
)
from training.recipe.train_heads import make_encoder

INSTRUCTIONS = "Какой инструмент нужен для этого запроса?"
MIN_EXAMPLES = 10
MAX_EXAMPLES = 2000
DEFAULT_STEPS = 200
DEFAULT_DIM = 64
DEFAULT_HOLDOUT = 0.3
QUESTION = "tool"


def read_tool_routing(
    path: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Читает JSONL и проверяет единый набор инструментов с описаниями."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"входной файл не найден: {source}")
    examples: list[dict[str, Any]] = []
    tools: dict[str, str] | None = None
    with source.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_no}: не JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise TypeError(f"{source}:{line_no}: строка должна быть объектом")
            state = payload.get("state")
            if not isinstance(state, str) or not state.strip():
                raise ValueError(f"{source}:{line_no}: нет непустого state")
            raw_tools = payload.get("tools")
            if not isinstance(raw_tools, list) or len(raw_tools) < 2:
                raise ValueError(
                    f"{source}:{line_no}: tools должен содержать минимум два инструмента"
                )
            current: dict[str, str] = {}
            for item in raw_tools:
                if not isinstance(item, dict):
                    raise TypeError(f"{source}:{line_no}: инструмент должен быть объектом")
                name = item.get("name")
                description = item.get("description")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"{source}:{line_no}: у инструмента нет name")
                if not isinstance(description, str) or not description.strip():
                    raise ValueError(
                        f"{source}:{line_no}: у инструмента нет description"
                    )
                if name in current:
                    raise ValueError(f"{source}:{line_no}: повтор инструмента {name!r}")
                current[name] = description
            if tools is None:
                tools = current
            elif current != tools:
                raise ValueError(
                    f"{source}:{line_no}: набор инструментов отличается от первого примера"
                )
            correct = payload.get("correct")
            if not isinstance(correct, str) or correct not in current:
                raise ValueError(
                    f"{source}:{line_no}: correct должен быть именем инструмента"
                )
            examples.append(
                {
                    "id": str(payload.get("id", f"{source.stem}-{line_no}")),
                    "state": state,
                    "labels": {QUESTION: correct},
                }
            )
    if len(examples) < MIN_EXAMPLES:
        raise ValueError(
            f"нужно минимум {MIN_EXAMPLES} примеров, а в {source} их {len(examples)}"
        )
    if len(examples) > MAX_EXAMPLES:
        raise ValueError(
            f"нужно не больше {MAX_EXAMPLES} примеров, а в {source} их {len(examples)}"
        )
    assert tools is not None
    return examples, tools


def tool_specs(tools: dict[str, str]) -> dict[str, QuestionSpec]:
    """Спецификация выбора инструмента с описаниями в criteria."""
    return {
        QUESTION: ChoiceSpec(
            INSTRUCTIONS,
            tuple(tools),
            criteria=dict(tools),
        )
    }


def _wilson_lower(successes: float, n: int, z: float = 1.96) -> float:
    """Нижняя граница Уилсона: chance-level пак не проходит на малом holdout."""
    if n <= 0:
        return 0.0
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    margin = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** 0.5
    return max(0.0, (centre - margin) / denominator)


def build_tool_routing_pack(
    source: str | Path,
    out: str | Path,
    *,
    encoder_name: str = "hash",
    dim: int = DEFAULT_DIM,
    steps: int = DEFAULT_STEPS,
    lr: float = 0.1,
    holdout: float = DEFAULT_HOLDOUT,
    min_gain: float = 0.0,
    seed: int = 0,
    choice_head: str = "linear",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Обучить tool-routing пак и записать его только после гейта."""
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    examples, tools = read_tool_routing(source)
    specs = tool_specs(tools)
    target = check_output(out) if not dry_run else Path(out)
    train_examples, holdout_examples = split_examples(examples, holdout, seed)
    encoder = CachedEncoder(make_encoder(encoder_name, dim))

    heads, _ = train_benchmark(
        specs,
        train_examples,
        encoder,
        train_steps=steps,
        lr=lr,
        seed=seed,
        choice_head=choice_head,
    )
    gate_metrics = evaluate_benchmark(specs, holdout_examples, encoder, heads)
    accuracy = float(gate_metrics["questions"][QUESTION]["accuracy"])
    chance = 1.0 / len(tools)
    linear_accuracy: float | None = None
    baseline = chance
    if choice_head == "option_scoring":
        linear, _ = train_benchmark(
            specs,
            train_examples,
            encoder,
            train_steps=steps,
            lr=lr,
            seed=seed,
            choice_head="linear",
        )
        linear_accuracy = float(
            evaluate_benchmark(specs, holdout_examples, encoder, linear)[
                "questions"
            ][QUESTION]["accuracy"]
        )
        baseline = linear_accuracy
    wilson = _wilson_lower(
        accuracy * len(holdout_examples), len(holdout_examples)
    )
    below_baseline = accuracy < baseline + min_gain
    accepted = not below_baseline and wilson > chance
    if accepted:
        reason = "ok"
    elif below_baseline and choice_head == "option_scoring":
        reason = "worse_than_linear"
    else:
        reason = "not_better_than_chance"
    report: dict[str, Any] = {
        "out": str(target),
        "encoder": encoder_name,
        "feature_dim": dim,
        "choice_head": choice_head,
        "n": len(examples),
        "n_train": len(train_examples),
        "n_holdout": len(holdout_examples),
        "tools": sorted(tools),
        "accuracy": accuracy,
        "linear_accuracy": linear_accuracy,
        "chance": chance,
        "wilson_lower": wilson,
        "gate": {
            "accepted": accepted,
            "min_gain": min_gain,
            "reason": reason,
        },
        "written": False,
    }
    if not accepted or dry_run:
        return report
    temperatures, temperature_report = recalibrate(
        heads, specs, encoder, holdout_examples
    )
    heads.set_temperatures(temperatures)
    metrics = evaluate_benchmark(specs, holdout_examples, encoder, heads)

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "encoder": encoder_name,
        "feature_dim": dim,
        "specs": f"tool-routing/{QUESTION}",
        "dataset_name": f"tool-routing/{Path(source).stem}",
        "questions_signature": questions_signature(specs),
        "dataset": {
            "path": Path(source).name,
            "sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            "n": len(examples),
        },
        "splits": {"train": len(train_examples), "val": len(holdout_examples)},
        "metrics": {"val": metrics},
        "questions": {QUESTION: spec_to_dict(specs[QUESTION])},
        "temperature": heads.temperatures(),
        "choice_head": choice_head,
        "calibration": (
            {**temperature_report, "fitted_on": "holdout"}
            if temperature_report
            else {"fitted_on": "none", "applied": heads.temperatures()}
        ),
        "train_steps": steps,
        "lr": lr,
        "seed": seed,
        "gate": {
            **report["gate"],
            "accuracy": accuracy,
            "linear_accuracy": linear_accuracy,
            "wilson_lower": wilson,
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    staging.chmod(target.parent.stat().st_mode & 0o775)
    try:
        _write_pack(staging, heads=heads, metadata=metadata, examples=examples)
        if target.exists():
            target.rmdir()
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    report["written"] = True
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Собрать tool-routing пак из JSONL"
    )
    parser.add_argument("--from", dest="source", required=True, help="JSONL с примерами")
    parser.add_argument("--out", required=True, help="каталог нового пака")
    parser.add_argument("--encoder", default="hash")
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--holdout", type=float, default=DEFAULT_HOLDOUT)
    parser.add_argument(
        "--choice-head", choices=("linear", "option_scoring"), default="linear"
    )
    parser.add_argument("--min-gain", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = build_tool_routing_pack(
            args.source,
            args.out,
            encoder_name=args.encoder,
            dim=args.dim,
            steps=args.steps,
            lr=args.lr,
            holdout=args.holdout,
            min_gain=args.min_gain,
            seed=args.seed,
            choice_head=args.choice_head,
            dry_run=args.dry_run,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print(f"tools: {', '.join(report['tools'])}")
        linear = report.get("linear_accuracy")
        print(
            f"holdout: {report['choice_head']}={report['accuracy']:.3f} "
            + (f"linear={linear:.3f} " if linear is not None else "")
            + f"chance={report['chance']:.3f}"
        )
        print(f"gate: {'ok' if report['gate']['accepted'] else report['gate']['reason']}")
        print(f"written: {report['written']}")
    return 0 if report["gate"]["accepted"] else 3


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
