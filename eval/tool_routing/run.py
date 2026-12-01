"""CLI синтетического tool-routing: accuracy, p50/p95, цена локального решения.

    python -m eval.tool_routing.run --encoder hash --dim 64

Семантический прогон:

    DECISION_DEVICE=cuda python -m eval.tool_routing.run \
        --encoder openai-community/gpt2 --dim 768
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.report.run import _encoder
from eval.tool_routing.core import run_tool_routing


def _cell(summary: dict, key: str) -> str:
    entry = summary[key]
    return f"{entry['mean']:.3f}±{entry['std']:.3f}"


def _print(report: dict) -> None:
    summary = report["summary"]
    print(f"encoder: {report['encoder']}   seeds: {report['seeds']}")
    print(f"tools:   {', '.join(report['tools'])}")
    print()
    print(f"{'metric':<24}{'selected':>18}{'option-scoring':>18}")
    print("-" * 60)
    print(
        f"{'accuracy':<24}{_cell(summary, 'accuracy'):>18}"
        f"{_cell(summary, 'option_scoring_accuracy'):>18}"
    )
    print(f"{'p50, ms':<24}{_cell(summary, 'p50_ms'):>18}")
    print(f"{'p95, ms':<24}{_cell(summary, 'p95_ms'):>18}")
    print(f"{'cost units/decision':<24}{'0.0':>18}")
    print()
    print("Локальные решения не эскалируют: cost_units=0; сравнение с LLM")
    print("не входит в синтетический набор (см. docs/tool-routing.md).")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tool-routing benchmark")
    parser.add_argument("--encoder", default="hash")
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n-per-tool", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument(
        "--choice-head", choices=("linear", "option_scoring"), default="linear"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("data/tool_routing")
    )
    args = parser.parse_args(argv)

    encoder = _encoder(args.encoder, args.dim, args.device, args.dtype)
    report = run_tool_routing(
        encoder,
        train_steps=args.train_steps,
        lr=args.lr,
        seeds=tuple(args.seeds),
        n_per_tool=args.n_per_tool,
        repeats=args.repeats,
        choice_head=args.choice_head,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _print(report)
    print(f"metrics -> {args.out_dir / 'metrics.json'}")


if __name__ == "__main__":  # pragma: no cover
    main()
