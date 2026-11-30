"""Сборка нового пака голов из 10–50 размеченных примеров.

``decision pack init`` берёт JSONL с состояниями и метками одного вопроса,
строит спецификацию (Noul/Choice/Score), обучает головы, калибрует температуру
и принимает пак только если гейт «не навреди» не хуже случайной инициализации
на отложенной части. При отказе гейта каталог пака не создаётся.

Формат входа — как у ``training.feedback``::

    {"state": "клиент просит вернуть деньги", "labels": {"refund": 1}}

Запись идёт во временный каталог и переносится в ``--out`` только после
успешного гейта; существующий непустой ``--out`` не перезаписывается.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from random import Random
from typing import Any

from eval.benchmark.core import evaluate_benchmark, train_benchmark
from src.decision_head.heads import DecisionHeads
from src.encoder.caching import CachedEncoder
from src.sampler.questions import (
    ChoiceSpec,
    NoulSpec,
    QuestionSpec,
    ScoreSpec,
    questions_signature,
    spec_to_dict,
)
from src.schemas import SCHEMA_VERSION
from training.feedback.run import (
    gate,
    recalibrate,
    summarize,
    validate_label,
)

MIN_EXAMPLES = 10
MAX_EXAMPLES = 50
DEFAULT_HOLDOUT = 0.3
DEFAULT_STEPS = 200
DEFAULT_DIM = 64
_SAFE_NAME = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


def build_spec(
    question: str,
    *,
    kind: str,
    instructions: str | None = None,
    options: tuple[str, ...] | None = None,
    levels: tuple[str, ...] | None = None,
) -> QuestionSpec:
    """Спецификация вопроса из CLI; неизвестный тип и пустые варианты — ошибка."""
    text = instructions or f"Ответьте на вопрос: {question}"
    if kind == "noul":
        return NoulSpec(instructions=text)
    if kind == "choice":
        if not options or len(options) < 2:
            raise ValueError("--options нужно минимум два варианта для choice")
        return ChoiceSpec(instructions=text, options=tuple(options))
    if kind == "score":
        if not levels or len(levels) < 2:
            raise ValueError("--levels нужно минимум два уровня для score")
        return ScoreSpec(instructions=text, levels=tuple(levels))
    raise ValueError(f"unknown question type: {kind!r}")


def read_labeled(
    path: str | Path, question: str, spec: QuestionSpec
) -> list[dict[str, Any]]:
    """Читает ``state`` + метку одного вопроса, игнорируя чужие метки."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"входной файл не найден: {source}")
    examples: list[dict[str, Any]] = []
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
                raise ValueError(  # noqa: TRY004 - валидация строки
                    f"{source}:{line_no}: строка должна быть объектом"
                )
            state = payload.get("state")
            if not isinstance(state, str) or not state.strip():
                raise ValueError(f"{source}:{line_no}: нет непустого state")
            labels = payload.get("labels")
            if not isinstance(labels, dict) or question not in labels:
                raise ValueError(
                    f"{source}:{line_no}: нет метки {question!r} в labels"
                )
            try:
                label = validate_label(spec, labels[question], question)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{source}:{line_no}: {exc}") from exc
            examples.append(
                {
                    "id": str(payload.get("id", f"{source.stem}-{line_no}")),
                    "state": state,
                    "labels": {question: label},
                }
            )
    if len(examples) < MIN_EXAMPLES:
        raise ValueError(
            f"нужно минимум {MIN_EXAMPLES} размеченных примеров, "
            f"а в {source} их {len(examples)}"
        )
    if len(examples) > MAX_EXAMPLES:
        raise ValueError(
            f"нужно не больше {MAX_EXAMPLES} примеров для pack init, "
            f"а в {source} их {len(examples)}"
        )
    return examples


def split_examples(
    examples: list[dict[str, Any]], holdout: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Делит примеры на train/holdout; holdout не пустой и train не пустой."""
    if not 0.0 < holdout < 1.0:
        raise ValueError(f"holdout must be in (0, 1), got {holdout}")
    shuffled = list(examples)
    Random(seed).shuffle(shuffled)
    cut = max(1, round(len(shuffled) * holdout))
    cut = min(cut, len(shuffled) - 1)
    return shuffled[cut:], shuffled[:cut]


def check_output(path: str | Path) -> Path:
    """Разрешает только новый каталог с безопасным именем и без symlink."""
    target = Path(path).expanduser()
    if target.is_symlink():
        raise ValueError(f"out не должен быть symlink: {target}")
    if target.exists():
        if not target.is_dir():
            raise ValueError(f"out существует и это не каталог: {target}")
        if any(target.iterdir()):
            raise ValueError(f"out уже не пуст: {target}")
    if not target.name or set(target.name) - _SAFE_NAME:
        raise ValueError(
            "имя каталога out может содержать только латиницу, цифры, "
            f"точку, дефис и подчёркивание: {target.name!r}"
        )
    parent = target.parent
    while parent != parent.parent:
        if parent.is_symlink():
            raise ValueError(f"родитель out не должен быть symlink: {parent}")
        parent = parent.parent
    return target


def _write_pack(
    out: Path,
    *,
    heads: DecisionHeads,
    metadata: dict[str, Any],
    examples: list[dict[str, Any]],
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    heads.save_checkpoint(out / "heads.pt")
    signature = str(metadata["questions_signature"])
    heads.save_checkpoint(out / f"{signature}.pt")
    (out / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = metadata.get("calibration") or {
        "applied": heads.temperatures()
    }
    (out / "temperature.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (out / "dataset.jsonl").open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def build_pack(
    source: str | Path,
    out: str | Path,
    *,
    question: str,
    kind: str = "noul",
    instructions: str | None = None,
    options: tuple[str, ...] | None = None,
    levels: tuple[str, ...] | None = None,
    encoder=None,
    encoder_name: str = "hash",
    dim: int = DEFAULT_DIM,
    steps: int = DEFAULT_STEPS,
    lr: float = 0.1,
    holdout: float = DEFAULT_HOLDOUT,
    min_new_gain: float = 0.0,
    seed: int = 0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Обучить и (если гейт принял) записать пак; вернуть отчёт."""
    if not question or set(question) - _SAFE_NAME:
        raise ValueError(f"недопустимое имя вопроса: {question!r}")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    spec = build_spec(
        question,
        kind=kind,
        instructions=instructions,
        options=options,
        levels=levels,
    )
    examples = read_labeled(source, question, spec)
    specs = {question: spec}
    target = check_output(out) if not dry_run else Path(out)
    train_examples, holdout_examples = split_examples(examples, holdout, seed)

    if encoder is None:
        from training.recipe.train_heads import make_encoder

        encoder = make_encoder(encoder_name, dim)
    encoder = CachedEncoder(encoder)

    baseline = DecisionHeads(dim, specs, seed=seed)
    before = summarize(
        evaluate_benchmark(specs, holdout_examples, encoder, baseline)
    )
    heads, train_report = train_benchmark(
        specs,
        train_examples,
        encoder,
        train_steps=steps,
        lr=lr,
        seed=seed,
    )
    after = summarize(
        evaluate_benchmark(specs, holdout_examples, encoder, heads)
    )
    verdict = gate(
        before_new=before,
        after_new=after,
        before_old=None,
        after_old=None,
        min_new_gain=min_new_gain,
    )
    temperature_report = None
    if verdict["accepted"]:
        temperatures, temperature_report = recalibrate(
            heads, specs, encoder, holdout_examples
        )
        heads.set_temperatures(temperatures)
        after = summarize(
            evaluate_benchmark(specs, holdout_examples, encoder, heads)
        )

    report: dict[str, Any] = {
        "question": question,
        "type": kind,
        "out": str(target),
        "encoder": encoder_name,
        "feature_dim": dim,
        "n": len(examples),
        "n_train": len(train_examples),
        "n_holdout": len(holdout_examples),
        "steps": steps,
        "lr": lr,
        "seed": seed,
        "before": before,
        "after": after,
        "temperature": temperature_report,
        "gate": verdict,
        "written": False,
    }
    if not verdict["accepted"] or dry_run:
        return report

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "encoder": encoder_name,
        "feature_dim": dim,
        "specs": f"pack-init/{question}",
        "dataset_name": f"feedback/{question}",
        "questions_signature": questions_signature(specs),
        "dataset": {
            "path": Path(source).name,
            "sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            "n": len(examples),
        },
        "splits": {"train": len(train_examples), "val": len(holdout_examples)},
        "metrics": {
            "train": train_report,
            "val": evaluate_benchmark(specs, holdout_examples, encoder, heads),
        },
        "questions": {question: spec_to_dict(spec)},
        "temperature": heads.temperatures(),
        "calibration": (
            {**temperature_report, "fitted_on": "holdout"}
            if temperature_report
            else {"fitted_on": "holdout", "applied": heads.temperatures()}
        ),
        "train_steps": steps,
        "lr": lr,
        "seed": seed,
        "gate": verdict,
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    # mkdtemp даёт 0700: пак должен читаться сервисом под другим пользователем.
    staging.chmod(target.parent.stat().st_mode & 0o775)
    try:
        _write_pack(
            staging, heads=heads, metadata=metadata, examples=examples
        )
        if target.exists():
            target.rmdir()
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    report["written"] = True
    return report
