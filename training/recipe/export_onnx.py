"""Экспорт голов из пака в ONNX (опционально, для внешнего рантайма).

ONNX не входит в обязательные зависимости: без ``onnx`` команда завершается
понятной ошибкой. Экспортируются только linear-паки: option-scoring требует
эмбеддинги вариантов из энкодера, и его перенос в ONNX пока не поддерживается.
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.decision_head.heads import DecisionHeads
from src.sampler.questions import spec_to_dict

_SAFE = re.compile(r"[^0-9A-Za-z._-]+")


def safe_name(name: str) -> str:
    """Имя файла без пути и управляющих символов."""
    value = _SAFE.sub("_", name).strip("._")
    return value or "question"


class _Logits(nn.Module):
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = head

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head.scaled_logits(features)


def export_pack(
    pack: str | Path,
    out_dir: str | Path,
    *,
    opset: int = 17,
) -> dict[str, Any]:
    """Экспортировать каждую голову пака в отдельный ``<name>.onnx``."""
    pack = Path(pack)
    checkpoint = pack / "heads.pt"
    if not checkpoint.is_file():
        raise ValueError(f"нет heads.pt в {pack}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if str(payload.get("choice_head", "linear")) != "linear":
        raise ValueError(
            "ONNX export supports linear packs only; option-scoring embeddings "
            "are encoder-specific"
        )
    seen: set[str] = set()
    for name in payload.get("questions", {}):
        filename = f"{safe_name(str(name))}.onnx"
        if filename in seen:
            raise ValueError(f"ONNX filename collision: {filename!r}")
        seen.add(filename)
    try:
        import onnx  # noqa: F401
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise RuntimeError(
            "ONNX export requires the optional 'onnx' package "
            "(uv pip install onnx)"
        ) from exc
    heads = DecisionHeads.load_checkpoint(checkpoint)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    used: set[str] = set()
    for name, head in heads.heads.items():
        filename = f"{safe_name(name)}.onnx"
        if filename in used:
            raise ValueError(f"ONNX filename collision: {filename!r}")
        used.add(filename)
        path = out / filename
        dummy = torch.zeros(1, heads.dim)
        export_kwargs: dict[str, Any] = {
            "input_names": ["features"],
            "output_names": ["logits"],
            "dynamic_axes": {"features": {0: "batch"}, "logits": {0: "batch"}},
            "opset_version": opset,
        }
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            # Legacy TorchScript exporter: достаточно пакета onnx, без onnxscript.
            export_kwargs["dynamo"] = False
        torch.onnx.export(_Logits(head).eval(), dummy, path, **export_kwargs)
        files[name] = filename
    report = {
        "pack": pack.name,
        "choice_head": "linear",
        "dim": heads.dim,
        "opset": opset,
        "temperature": heads.temperatures(),
        "questions": {
            name: spec_to_dict(spec) for name, spec in heads.questions.items()
        },
        "files": files,
    }
    (out / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export linear heads to ONNX")
    parser.add_argument("--pack", required=True, help="каталог пака с heads.pt")
    parser.add_argument("--out", required=True, help="каталог для .onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args(argv)
    try:
        report = export_pack(args.pack, args.out, opset=args.opset)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
