"""Dynamic-int8 головы: форма выхода и близость логитов (не скорость)."""
from __future__ import annotations

import pytest

from eval.quantization.core import run_quantization_benchmark


def test_quantized_heads_keep_logits_close():
    pytest.importorskip("torch.ao.quantization")
    report = run_quantization_benchmark(dim=32, batch=8, repeats=2)

    assert set(report["max_abs_diff"]) == {"urgent", "team", "severity"}
    assert max(report["max_abs_diff"].values()) < 1.0
    assert report["float_ms"]["p50"] > 0.0
    assert report["int8_ms"]["p50"] > 0.0
