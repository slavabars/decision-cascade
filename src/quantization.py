"""Экспериментальная динамическая квантизация голов (CPU).

Не включается в сервис автоматически: на маленьких головах выигрыша нет, а
PyTorch помечает ``torch.ao.quantization`` как deprecated. Модуль нужен для
воспроизводимого замера и будущего ONNX/quantized-пути.
"""
from __future__ import annotations

import warnings

import torch
from torch import nn

from src.decision_head.heads import DecisionHeads


def quantize_heads(
    heads: DecisionHeads, dtype: torch.dtype = torch.qint8
) -> DecisionHeads:
    """Dynamic int8-квантизация ``nn.Linear``; только CPU и eval-режим."""
    if dtype not in (torch.qint8, torch.quint8):
        raise ValueError(f"unsupported quantization dtype: {dtype}")
    heads.eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", UserWarning)
        return torch.ao.quantization.quantize_dynamic(
            heads, {nn.Linear}, dtype=dtype
        )
