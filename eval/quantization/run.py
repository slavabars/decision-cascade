"""CLI замера float vs dynamic-int8 голов."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.quantization.core import run_quantization_benchmark


def _row(name: str, item: dict) -> str:
    return f"{name:<10}{item['p50']:>10.3f}{item['p95']:>10.3f}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="float vs int8 heads")
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("data/quantization"))
    args = parser.parse_args(argv)
    report = run_quantization_benchmark(
        dim=args.dim, batch=args.batch, repeats=args.repeats
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"dim={report['dim']} batch={report['batch']}")
    print(f"{'mode':<10}{'p50, ms':>10}{'p95, ms':>10}")
    print(_row("float", report["float_ms"]))
    print(_row("int8", report["int8_ms"]))
    print("max |float-int8| logits:", report["max_abs_diff"])


if __name__ == "__main__":  # pragma: no cover
    main()
