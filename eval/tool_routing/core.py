"""Синтетический tool-routing: выбор инструмента без LLM-вызова.

Задача намеренно простая и полностью офлайн: состояние содержит слова-подсказки
из описания инструмента, поэтому перенос option-scoring проверяется на
воспроизводимом наборе, а не на приватных данных. Это не замена публичному
tool-routing-бенчмарку: числа показывают работу конвейера и цену локального
решения, а не качество на реальном трафике.
"""
from __future__ import annotations

import random
import statistics
import time
from typing import Any

from eval.benchmark.core import TextEncoder, evaluate_benchmark, train_benchmark
from eval.latency.benchmark import summarize_latencies
from src.sampler.questions import ChoiceSpec, build_prompt

QUESTION = "tool"
INSTRUCTIONS = "Какой инструмент нужен для этого запроса?"

TOOLS: dict[str, str] = {
    "search": "find facts, documents or answers on the web",
    "calculator": "compute arithmetic, sums and numbers",
    "calendar": "schedule meetings and check dates",
    "email": "send messages or email to a person",
    "weather": "forecast temperature, rain and wind",
}

_STATES: dict[str, tuple[str, ...]] = {
    "search": (
        "Find documents about the supplier contract",
        "Look up facts and answers about the market",
        "Search the web for information about the client",
        "I need documents for this project",
    ),
    "calculator": (
        "Compute 12 plus 30",
        "What is the sum of these numbers?",
        "Compute the arithmetic for this invoice",
        "Add up the numbers from the report",
    ),
    "calendar": (
        "Schedule a meeting on Tuesday",
        "Check the date of the review",
        "Put a meeting with the team tomorrow",
        "What date is the next call?",
    ),
    "email": (
        "Send an email to Alice",
        "Write a message to the team about the release",
        "Send a person an email with the results",
        "Write a message to the client",
    ),
    "weather": (
        "What is the temperature and rain forecast?",
        "Will it rain tomorrow? Check the wind",
        "What is the temperature and wind today?",
        "Rain and weather forecast for the week",
    ),
}


def tool_specs() -> dict[str, ChoiceSpec]:
    return {
        QUESTION: ChoiceSpec(
            INSTRUCTIONS,
            tuple(TOOLS),
            criteria=dict(TOOLS),
        )
    }


def generate_examples(
    n_per_tool: int, seed: int, *, split: str = "train"
) -> list[dict[str, Any]]:
    """Train и test берут разные шаблоны: пересечения фраз нет."""
    if split not in {"train", "test"}:
        raise ValueError(f"split must be train or test, got {split!r}")
    offset = 0 if split == "train" else 2
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    for tool, templates in _STATES.items():
        pool = templates[offset : offset + 2]
        for _ in range(n_per_tool):
            examples.append(
                {
                    "state": rng.choice(pool),
                    "labels": {QUESTION: tool},
                }
            )
    rng.shuffle(examples)
    return examples


def run_tool_routing(
    encoder: TextEncoder,
    *,
    train_steps: int = 200,
    lr: float = 0.1,
    seeds: tuple[int, ...] = (0, 1, 2),
    n_per_tool: int = 20,
    repeats: int = 20,
    choice_head: str = "linear",
) -> dict[str, Any]:
    per_seed = [
        _run_seed(
            encoder,
            seed,
            train_steps=train_steps,
            lr=lr,
            n_per_tool=n_per_tool,
            repeats=repeats,
            choice_head=choice_head,
        )
        for seed in seeds
    ]
    return {
        "encoder": type(encoder).__name__,
        "choice_head": choice_head,
        "seeds": list(seeds),
        "tools": sorted(TOOLS),
        "n_per_tool": n_per_tool,
        "summary": _aggregate(per_seed),
        "per_seed": per_seed,
    }


def _run_seed(
    encoder: TextEncoder,
    seed: int,
    *,
    train_steps: int,
    lr: float,
    n_per_tool: int,
    repeats: int,
    choice_head: str,
) -> dict[str, Any]:
    specs = tool_specs()
    train = generate_examples(n_per_tool, seed, split="train")
    test = generate_examples(n_per_tool, seed + 1000, split="test")
    scoring, _ = train_benchmark(
        specs,
        train,
        encoder,
        train_steps=train_steps,
        lr=lr,
        seed=seed,
        choice_head="option_scoring",
    )
    selected, _ = train_benchmark(
        specs,
        train,
        encoder,
        train_steps=train_steps,
        lr=lr,
        seed=seed,
        choice_head=choice_head,
    )
    scoring_report = evaluate_benchmark(specs, test, encoder, scoring)
    selected_report = evaluate_benchmark(specs, test, encoder, selected)
    accuracy = float(selected_report["questions"][QUESTION]["accuracy"])
    scoring_accuracy = float(scoring_report["questions"][QUESTION]["accuracy"])
    latency = _latency(encoder, selected, specs, test, repeats=repeats)
    return {
        "seed": seed,
        "accuracy": accuracy,
        "option_scoring_accuracy": scoring_accuracy,
        "chance": 1.0 / len(TOOLS),
        "latency_ms": latency,
        "cost_units_per_decision": 0.0,
        "cost_per_correct": 0.0 if accuracy > 0 else None,
        "n_test": len(test),
    }


def _latency(
    encoder: TextEncoder,
    heads,
    specs: dict[str, ChoiceSpec],
    examples: list[dict[str, Any]],
    *,
    repeats: int,
) -> dict[str, float]:
    prompts = [
        build_prompt(example["state"], specs[QUESTION]) for example in examples
    ]
    for prompt in prompts[:3]:
        heads.logits(encoder.encode([prompt]))
    samples: list[float] = []
    for _ in range(repeats):
        for prompt in prompts:
            started = time.perf_counter()
            heads.logits(encoder.encode([prompt]))
            samples.append((time.perf_counter() - started) * 1000.0)
    return summarize_latencies(samples)


def _aggregate(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    def stats(key: str) -> dict[str, float]:
        values = [float(item[key]) for item in per_seed]
        return {
            "mean": float(statistics.mean(values)),
            "std": float(statistics.pstdev(values)),
        }

    p50 = [item["latency_ms"]["p50"] for item in per_seed]
    p95 = [item["latency_ms"]["p95"] for item in per_seed]
    return {
        "accuracy": stats("accuracy"),
        "option_scoring_accuracy": stats("option_scoring_accuracy"),
        "p50_ms": {
            "mean": float(statistics.mean(p50)),
            "std": float(statistics.pstdev(p50)),
        },
        "p95_ms": {
            "mean": float(statistics.mean(p95)),
            "std": float(statistics.pstdev(p95)),
        },
        "cost_units_per_decision": 0.0,
    }
