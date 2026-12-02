"""Сравнение float и dynamic-int8 голов по качеству и латентности."""
from __future__ import annotations

import time
from typing import Any

import torch

from eval.latency.benchmark import summarize_latencies
from src.decision_head.heads import DecisionHeads
from src.quantization import quantize_heads
from src.sampler.questions import ChoiceSpec, NoulSpec, QuestionSpec, ScoreSpec

SPECS: dict[str, QuestionSpec] = {
    "urgent": NoulSpec("Срочно?"),
    "team": ChoiceSpec("Куда?", ("billing", "tech", "sales")),
    "severity": ScoreSpec("Насколько?", ("low", "mid", "high")),
}


def run_quantization_benchmark(
    *, dim: int = 768, batch: int = 64, repeats: int = 100, seed: int = 0
) -> dict[str, Any]:
    torch.manual_seed(seed)
    features = torch.randn(batch, dim)
    heads = DecisionHeads(dim, SPECS, seed=seed)
    quantized = quantize_heads(heads)
    with torch.no_grad():
        float_logits = heads.logits(features)
        quant_logits = quantized.logits(features)
    diffs = {
        name: float((tensor - quant_logits[name]).abs().max())
        for name, tensor in float_logits.items()
    }
    return {
        "dim": dim,
        "batch": batch,
        "max_abs_diff": diffs,
        "float_ms": _time(heads, features, repeats),
        "int8_ms": _time(quantized, features, repeats),
    }


def _time(heads: Any, features: torch.Tensor, repeats: int) -> dict[str, float]:
    for _ in range(5):
        heads.logits(features)
    samples: list[float] = []
    with torch.no_grad():
        for _ in range(repeats):
            started = time.perf_counter()
            heads.logits(features)
            samples.append((time.perf_counter() - started) * 1000.0)
    return summarize_latencies(samples)
