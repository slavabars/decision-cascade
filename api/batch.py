"""Пакетные прогоны JSONL -> JSONL с resume, шардами и прогрессом.

Строка входа — объект ``{"id", "state", "questions"}``; ``questions`` можно
вынести в общий файл (``--questions``). Строка выхода — ``{"id", "result"}``.
Ошибка одной строки не останавливает прогон: она попадает в счётчик и
сообщение, а успешные строки дописываются. ``--resume`` читает id из
существующего выхода и пропускает их, не перезаписывая файл; недописанная
последняя строка (падение процесса) отрезается до последнего перевода строки.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Row = dict[str, Any]
Decide = Callable[[Row], Any]

MAX_REPORTED_ERRORS = 20


@dataclass
class BatchStats:
    """Итоги прогона: успешные, пропущенные resume и ошибки строк."""

    processed: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failed == 0

    def add_error(self, message: str) -> None:
        self.failed += 1
        if len(self.errors) < MAX_REPORTED_ERRORS:
            self.errors.append(message)

    def payload(self) -> dict[str, Any]:
        return {
            "processed": self.processed,
            "skipped": self.skipped,
            "failed": self.failed,
            "errors": list(self.errors),
            "errors_truncated": self.failed > len(self.errors),
        }


def repair_trailing_line(path: Path) -> None:
    """Отрезать недописанный хвост: resume должен начинаться с целой строки."""
    if not path.is_file():
        return
    with path.open("r+b") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        if size == 0:
            return
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) == b"\n":
            return
        position = size
        while position > 0:
            step = min(65536, position)
            position -= step
            handle.seek(position)
            index = handle.read(step).rfind(b"\n")
            if index != -1:
                handle.truncate(position + index + 1)
                return
        handle.truncate(0)


def read_done_ids(path: Path) -> set[str]:
    """id уже записанных строк; битые/недописанные строки пропускаются."""
    done: set[str] = set()
    if not path.is_file():
        return done
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and "id" in row:
                done.add(str(row["id"]))
    return done


def _row_questions(
    row: Row, shared_questions: dict[str, Any] | None
) -> dict[str, Any]:
    questions = row.get("questions", shared_questions)
    if not isinstance(questions, dict) or not questions:
        raise ValueError("нужен непустой объект questions")
    return questions


def _iter_rows(
    path: Path,
) -> Iterator[tuple[int, str]]:
    with path.open(encoding="utf-8", errors="replace") as handle:
        yield from enumerate(handle, start=1)


def run_batch(
    input_path: str | Path,
    output_path: str | Path,
    decide: Decide,
    *,
    shared_questions: dict[str, Any] | None = None,
    shard: tuple[int, int] | None = None,
    resume: bool = False,
    progress: Callable[[BatchStats], None] | None = None,
    progress_every: int = 100,
) -> BatchStats:
    """Прогнать JSONL через ``decide``; вернуть статистику, не бросая на строках."""
    source = Path(input_path).expanduser()
    target = Path(output_path).expanduser()
    if not source.is_file():
        raise ValueError(f"входной файл не найден: {source}")
    if target.resolve() == source.resolve():
        raise ValueError("входной и выходной файлы должны различаться")
    if progress_every < 1:
        raise ValueError("progress_every must be >= 1")
    if shard is not None:
        index, total = shard
        if total < 1 or not 0 <= index < total:
            raise ValueError(f"shard must look like I/N, got {index}/{total}")

    target.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if resume:
        repair_trailing_line(target)
        done = read_done_ids(target)

    stats = BatchStats()
    mode = "a" if resume else "w"
    data_index = 0
    with target.open(mode, encoding="utf-8") as out:
        for line_no, line in _iter_rows(source):
            if not line.strip():
                continue
            if (
                shard is not None
                and data_index % shard[1] != shard[0]
            ):
                data_index += 1
                continue
            data_index += 1
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(  # noqa: TRY004 - валидация строки
                        "строка должна быть JSON-объектом"
                    )
                if "id" not in row:
                    raise ValueError("нет поля id")
                row_id = str(row["id"])
                state = row.get("state")
                if not isinstance(state, str) or not state:
                    raise ValueError("нет непустого state")
                questions = _row_questions(row, shared_questions)
            except (json.JSONDecodeError, ValueError) as exc:
                stats.add_error(f"строка {line_no}: {exc}")
                continue
            if row_id in done:
                stats.skipped += 1
                continue
            request = {"id": row_id, "state": state, "questions": questions}
            try:
                result = decide(request)
                payload = json.dumps(
                    {"id": row_id, "result": result},
                    ensure_ascii=False,
                    sort_keys=True,
                )
            except Exception as exc:  # noqa: BLE001 - строка не должна ронять прогон
                stats.add_error(f"строка {line_no}: {type(exc).__name__}: {exc}")
                continue
            out.write(payload + "\n")
            out.flush()
            done.add(row_id)
            stats.processed += 1
            if (
                progress is not None
                and (stats.processed + stats.skipped + stats.failed)
                % progress_every
                == 0
            ):
                progress(stats)
    if progress is not None:
        progress(stats)
    return stats


def read_shared_questions(path: str | Path) -> dict[str, Any]:
    """Общий набор вопросов из JSON-файла (для строк без ``questions``)."""
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError("файл questions должен содержать непустой JSON-объект")
    return payload


def parse_shard(value: str) -> tuple[int, int]:
    """``0/4`` -> ``(0, 4)``; мусор — ошибка с подсказкой."""
    index_text, _, total_text = value.partition("/")
    try:
        index = int(index_text)
        total = int(total_text)
    except ValueError as exc:
        raise ValueError(f"shard must look like I/N, got {value!r}") from exc
    if total < 1 or not 0 <= index < total:
        raise ValueError(f"shard must look like I/N, got {value!r}")
    return index, total
