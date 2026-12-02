"""Долговременное хранение обратной связи: JSONL-журнал на диске.

Без журнала few-shot примеры risk-каскада и счётчики benefit-каскада живут
только в памяти процесса и обнуляются при рестарте: клиент шлёт
``POST /v1/feedback``, получает ``200``, а после перезапуска сервис снова
опирается на срез, снятый при развёртывании.

Формат — JSONL, по строке на событие. Каждая строка несёт ``v`` (версия схемы)
и ``kind``: ``risk`` — размеченное решение (``question``, ``decision``,
``correct``), ``benefit`` — исход ответа внешней модели (``question``,
``correct``). Журнал только дописывается, а когда строк становится больше
предела, переписывается целиком через временный файл и ``os.replace``: читатель
никогда не видит половину файла.

Предел — по числу событий, а не по размеру: старые события вытесняются, потому
что свежая обратная связь важнее давней, а размер памяти и время переобучения
должны быть ограничены. Один файл на процесс: параллельная запись из нескольких
процессов не поддерживается (это свойство развёртывания, а не журнала), внутри
процесса доступ закрывают блокировки бэкендов.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
from collections import Counter, deque
from collections.abc import Iterable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from src.schemas import ChoiceResult, NoulResult, ScoreResult

logger = logging.getLogger(__name__)

#: Версия схемы записи. Строки с другой версией при чтении пропускаются.
SCHEMA_VERSION = 1

#: Тип события: ``risk`` — пример для few-shot риск-модели, ``benefit`` — исход
#: ответа внешней модели для поправки ``q``.
KIND_RISK = "risk"
KIND_BENEFIT = "benefit"
KINDS = (KIND_RISK, KIND_BENEFIT)

#: Сколько событий журнал держит на диске по умолчанию. Тысячи событий — это
#: единицы мегабайт; при переполнении старые вытесняются.
RECORDS_LIMIT = 10_000

#: Бэкенды журнала: JSONL остаётся дефолтом, SQLite включается opt-in.
BACKENDS = ("jsonl", "sqlite")

SQLITE_SCHEMA_VERSION = 1

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    v INTEGER NOT NULL,
    kind TEXT NOT NULL,
    record TEXT NOT NULL,
    dedup_key TEXT NOT NULL UNIQUE,
    created_at REAL NOT NULL
);
"""


def _record_kind(record: Any) -> str | None:
    """Тип валидной записи или ``None``: одна проверка для load и stats."""
    if not isinstance(record, dict) or record.get("v") != SCHEMA_VERSION:
        return None
    kind = record.get("kind")
    return kind if kind in KINDS else None


def check_record(record: dict[str, Any]) -> dict[str, Any]:
    """Проверить форму события и проставить текущую версию схемы."""
    if not isinstance(record, dict):
        raise TypeError("feedback record must be an object")
    kind = record.get("kind")
    if kind not in KINDS:
        raise ValueError(f"feedback record kind must be one of {KINDS}, got {kind!r}")
    checked = dict(record)
    checked["v"] = SCHEMA_VERSION
    return checked


def decision_to_record(decision: Any) -> dict[str, Any]:
    """Решение -> JSON-совместимый словарь (форма ``NoulResult``/``ChoiceResult``)."""
    kind = decision.type
    record: dict[str, Any] = {
        "type": kind,
        "confidence": float(decision.confidence),
    }
    if kind == "noul":
        record["noul"] = float(decision.noul)
    elif kind == "choice":
        record["choice"] = str(decision.choice)
        probabilities = getattr(decision, "probabilities", None)
        if probabilities:
            record["probabilities"] = {
                str(name): float(value) for name, value in probabilities.items()
            }
    elif kind == "score":
        record["score"] = float(decision.score)
        probabilities = getattr(decision, "probabilities", None)
        if probabilities:
            record["probabilities"] = {
                str(name): float(value) for name, value in probabilities.items()
            }
        legend = getattr(decision, "legend", ())
        if legend:
            record["legend"] = [str(item) for item in legend]
    else:  # pragma: no cover - тип проверен схемой, ветка на будущее
        raise ValueError(f"unknown decision type: {kind!r}")
    return record


def record_to_decision(payload: Any) -> Any:
    """Словарь из журнала -> типизированное решение.

    Проверяет то, на что опираются признаки риска и отпечаток решения: тип,
    диапазон ``noul``/``score``/``confidence`` и числовые вероятности. Битая
    запись должна падать здесь, а не превращаться в ``nan`` внутри риск-модели.
    """
    if not isinstance(payload, dict):
        raise TypeError("decision must be an object")
    kind = payload.get("type")
    confidence = float(payload.get("confidence", 0.0))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must be in [0, 1], got {confidence}")
    if kind == "noul":
        noul = float(payload["noul"])
        if not 0.0 <= noul <= 1.0:
            raise ValueError(f"noul must be in [0, 1], got {noul}")
        return NoulResult(noul=noul, confidence=confidence)
    if kind == "choice":
        choice = payload["choice"]
        if not isinstance(choice, str) or not choice:
            raise ValueError("choice must be a non-empty string")
        return ChoiceResult(
            choice=choice,
            probabilities=_probabilities(payload.get("probabilities")),
            confidence=confidence,
        )
    if kind == "score":
        score = float(payload["score"])
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {score}")
        legend = payload.get("legend") or ()
        if not isinstance(legend, (list, tuple)):
            raise ValueError("legend must be a list of strings")
        return ScoreResult(
            score=score,
            probabilities=_probabilities(payload.get("probabilities")),
            confidence=confidence,
            legend=tuple(str(item) for item in legend),
        )
    raise ValueError(f"unknown decision type: {kind!r}")


def predicted_probability(decision: Any) -> float:
    """Вероятность предсказанного класса (для ECE дрейф-монитора).

    Для ``noul`` — вероятность выбранной стороны (``p`` при ``p >= 0.5``),
    для ``choice``/``score`` — максимум распределения. Значение всегда в
    ``[0, 1]``: агрегат не должен падать из-за шума округления.
    """
    if decision.type == "noul":
        value = float(decision.noul)
        return min(1.0, max(0.0, value if value >= 0.5 else 1.0 - value))
    probabilities = getattr(decision, "probabilities", None) or {}
    if probabilities:
        highest = max(float(value) for value in probabilities.values())
        return min(1.0, max(0.0, highest))
    return min(1.0, max(0.0, float(getattr(decision, "confidence", 0.0))))


def _probabilities(value: Any) -> dict[str, float] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError("probabilities must be a non-empty object or null")
    result = {}
    for name, raw in value.items():
        probability = float(raw)
        if probability < 0.0:
            raise ValueError(f"probability must be non-negative, got {probability}")
        result[str(name)] = probability
    return result


class FeedbackStore:
    """Журнал событий обратной связи: дописывание, чтение, компакция.

    ``limit`` ограничивает число хранимых событий: при переполнении старые
    вытесняются, а файл переписывается атомарно (``tmp`` + ``os.replace``).
    Каталог журнала создаётся при инициализации — недоступный путь должен
    ломать старт, а не первый же запрос фидбэка.
    """

    def __init__(self, path: str | Path, *, limit: int = RECORDS_LIMIT):
        self.path = Path(path).expanduser()
        self.limit = int(limit)
        if self.limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[dict[str, Any]] = []
        self._loaded = False
        self._written = 0

    @property
    def records_written(self) -> int:
        """Сколько событий сервис записал за свою жизнь (для диагностики)."""
        return self._written

    def load(self) -> list[dict[str, Any]]:
        """Прочитать журнал (один раз за жизнь объекта) и вернуть копию событий."""
        if not self._loaded:
            self._records = self._read()
            self._loaded = True
            self._written = len(self._records)
        return list(self._records)

    def stats(self) -> dict[str, Any]:
        """Посчитать события в пределах ретенции, не загружая их целиком."""
        recent: deque[str] = deque(maxlen=self.limit)
        skipped = 0
        try:
            handle = self.path.open("r", encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return {"total": 0, "kinds": {}}
        with handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                kind = _record_kind(record)
                if kind is None:
                    skipped += 1
                    continue
                recent.append(kind)
        if skipped:
            logger.warning(
                "feedback: пропущено %d битых строк в %s", skipped, self.path
            )
        counts = Counter(recent)
        return {
            "total": len(recent),
            "kinds": dict(sorted(counts.items())),
        }

    def append(self, records: Iterable[dict[str, Any]]) -> None:
        """Дописать пачку событий и сбросить её на диск (``fsync``)."""
        batch = [self._checked(record) for record in records]
        if not batch:
            return
        self.load()
        payload = "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            for record in batch
        )
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        self._records.extend(batch)
        self._written += len(batch)
        if len(self._records) > self.limit:
            del self._records[: len(self._records) - self.limit]
            self._rewrite()

    def _checked(self, record: dict[str, Any]) -> dict[str, Any]:
        return check_record(record)

    def _read(self) -> list[dict[str, Any]]:
        try:
            text = self.path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return []
        records: list[dict[str, Any]] = []
        skipped = 0
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if _record_kind(record) is None:
                skipped += 1
                continue
            records.append(record)
        if skipped:
            # Содержимое строк не логируем: это тела фидбэка (решения и метки).
            logger.warning(
                "feedback: пропущено %d битых строк в %s", skipped, self.path
            )
        if len(records) > self.limit:
            records = records[-self.limit :]
        return records

    def _rewrite(self) -> None:
        """Атомарно переписать журнал текущим содержимым ``_records``."""
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        try:
            with tmp.open("w", encoding="utf-8") as handle:
                for record in self._records:
                    handle.write(
                        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                    )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        finally:
            if tmp.exists():
                tmp.unlink()
        self._written = len(self._records)


def group_records(
    records: Sequence[dict[str, Any]], kind: str
) -> list[dict[str, Any]]:
    """Отобрать события одного типа, не падая на записях другого бэкенда."""
    return [record for record in records if record.get("kind") == kind]


class SQLiteFeedbackStore:
    """Тот же журнал, но в SQLite: WAL, дедуп по содержимому и ретенция.

    Включается ``DECISION_FEEDBACK_BACKEND=sqlite``. Один файл может писать
    несколько процессов: WAL допускает параллельных читателей и одного
    писателя, а ``busy_timeout`` ждёт освобождения блокировки. Дубликаты
    (тот же ``kind`` и то же содержимое) игнорируются, поэтому повторный POST
    после сетевого сбоя не раздувает выборку.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        limit: int = RECORDS_LIMIT,
        read_only: bool = False,
    ):
        self.path = Path(path).expanduser()
        self.limit = int(limit)
        self.read_only = read_only
        if self.limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        if self.path.exists() and self.path.is_dir():
            raise ValueError(f"feedback sqlite path is a directory: {self.path}")
        self._records: list[dict[str, Any]] = []
        self._last_id = 0
        self._loaded = False
        self._written = 0
        if read_only:
            if not self.path.is_file():
                raise RuntimeError(f"журнала обратной связи нет: {self.path}")
            self._load_schema(read_only=True)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Создаём файл заранее с правами 600: sqlite3.connect сделал бы 644.
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        self._load_schema(read_only=False)
        self._secure_permissions()

    def _load_schema(self, *, read_only: bool) -> None:
        try:
            with closing(self._connect()) as conn:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version > SQLITE_SCHEMA_VERSION:
                    raise RuntimeError(
                        "feedback sqlite schema is newer than the code: "
                        f"{version} > {SQLITE_SCHEMA_VERSION}"
                    )
                if not read_only:
                    conn.execute(SQLITE_SCHEMA)
                    if version < SQLITE_SCHEMA_VERSION:
                        conn.execute(
                            f"PRAGMA user_version={SQLITE_SCHEMA_VERSION}"
                        )
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower():
                raise RuntimeError(
                    f"журнал обратной связи занят другой записью: {self.path}"
                ) from exc
            raise RuntimeError(
                f"DECISION_FEEDBACK_PATH={self.path} не является базой "
                "SQLite: возможно, путь занят старым JSONL-журналом; "
                "укажите новый файл для DECISION_FEEDBACK_BACKEND=sqlite"
            ) from exc
        except sqlite3.DatabaseError as exc:
            raise RuntimeError(
                f"DECISION_FEEDBACK_PATH={self.path} не является базой "
                "SQLite: возможно, путь занят старым JSONL-журналом; "
                "укажите новый файл для DECISION_FEEDBACK_BACKEND=sqlite"
            ) from exc

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            conn = sqlite3.connect(
                f"{self.path.resolve().as_uri()}?mode=ro",
                uri=True,
                timeout=5.0,
                isolation_level=None,
            )
            conn.execute("PRAGMA busy_timeout=5000")
            return conn
        conn = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
        mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        if str(mode).lower() != "wal":
            raise RuntimeError(
                f"SQLite не включил WAL для {self.path} (режим {mode!r}); "
                "журнал на сетевой ФС не поддерживается"
            )
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _secure_permissions(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            try:
                os.chmod(Path(str(self.path) + suffix), 0o600)
            except OSError:
                pass

    @property
    def records_written(self) -> int:
        """Сколько событий сервис записал за свою жизнь (для диагностики)."""
        return self._written

    def _decode_rows(
        self, rows: Sequence[tuple[int, str]]
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        skipped = 0
        for row_id, payload in rows:
            # id двигаем и для пропущенной строки, иначе _refresh читает её снова.
            self._last_id = row_id
            try:
                record = json.loads(payload)
            except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
                skipped += 1
                continue
            if _record_kind(record) is None:
                skipped += 1
                continue
            records.append(record)
        if skipped:
            # Содержимое строк не логируем: это тела фидбэка.
            logger.warning(
                "feedback: пропущено %d битых записей в %s", skipped, self.path
            )
        return records

    @staticmethod
    def _has_table(conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='feedback'"
        ).fetchone()
        return row is not None

    def load(self) -> list[dict[str, Any]]:
        """Прочитать журнал и подтянуть строки, добавленные другими процессами."""
        if not self._loaded:
            with closing(self._connect()) as conn:
                try:
                    rows = conn.execute(
                        "SELECT id, record FROM feedback WHERE v = ? ORDER BY id",
                        (SCHEMA_VERSION,),
                    ).fetchall()
                except sqlite3.OperationalError as exc:
                    if "no such table" not in str(exc).lower():
                        raise
                    rows = []
                stale = conn.execute(
                    "SELECT COUNT(*) FROM feedback WHERE v != ?",
                    (SCHEMA_VERSION,),
                ).fetchone()[0] if rows or self._has_table(conn) else 0
            if stale:
                logger.warning(
                    "feedback: пропущено %d записей с другой версией схемы в %s",
                    stale,
                    self.path,
                )
            self._records = self._decode_rows(rows)
            self._loaded = True
            self._written = len(self._records)
            self._trim_memory()
        else:
            self._refresh()
        return list(self._records)

    def stats(self) -> dict[str, Any]:
        """Посчитать события в пределах ретенции, не загружая их целиком."""
        recent: deque[str] = deque(maxlen=self.limit)
        skipped = 0
        stale = 0
        with closing(self._connect()) as conn:
            try:
                rows = conn.execute(
                    "SELECT record FROM feedback WHERE v = ? ORDER BY id",
                    (SCHEMA_VERSION,),
                )
            except sqlite3.OperationalError as exc:
                if "no such table" not in str(exc).lower():
                    raise
                rows = []
            else:
                if self._has_table(conn):
                    stale = conn.execute(
                        "SELECT COUNT(*) FROM feedback WHERE v != ?",
                        (SCHEMA_VERSION,),
                    ).fetchone()[0]
            for (payload,) in rows:
                try:
                    record = json.loads(payload)
                except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
                    skipped += 1
                    continue
                kind = _record_kind(record)
                if kind is None:
                    skipped += 1
                    continue
                recent.append(kind)
        if skipped:
            logger.warning(
                "feedback: пропущено %d битых записей в %s", skipped, self.path
            )
        if stale:
            logger.warning(
                "feedback: пропущено %d записей с другой версией схемы в %s",
                stale,
                self.path,
            )
        counts = Counter(recent)
        return {
            "total": len(recent),
            "kinds": dict(sorted(counts.items())),
        }

    def _refresh(self) -> None:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, record FROM feedback "
                "WHERE id > ? AND v = ? ORDER BY id",
                (self._last_id, SCHEMA_VERSION),
            ).fetchall()
        if not rows:
            return
        self._records.extend(self._decode_rows(rows))
        self._trim_memory()

    def append(self, records: Iterable[dict[str, Any]]) -> None:
        """Дописать пачку событий, отбросить дубликаты и применить ретенцию."""
        if self.read_only:
            raise RuntimeError("feedback sqlite store is read-only")
        batch = [check_record(record) for record in records]
        if not batch:
            return
        self.load()
        inserted = 0
        with closing(self._connect()) as conn:
            self._secure_permissions()
            # Одна транзакция на пачку: дедуп, ретенция и вставки атомарны,
            # а fsync при synchronous=FULL случается один раз, не на строку.
            conn.execute("BEGIN IMMEDIATE")
            try:
                for record in batch:
                    payload = json.dumps(
                        record, ensure_ascii=False, sort_keys=True
                    )
                    key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
                    cursor = conn.execute(
                        "INSERT OR IGNORE INTO feedback "
                        "(v, kind, record, dedup_key, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (SCHEMA_VERSION, record["kind"], payload, key, time.time()),
                    )
                    inserted += cursor.rowcount
                conn.execute(
                    "DELETE FROM feedback WHERE id NOT IN "
                    "(SELECT id FROM feedback ORDER BY id DESC LIMIT ?)",
                    (self.limit,),
                )
            except Exception:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        self._written += inserted
        self._refresh()
        self._trim_memory()
        self._secure_permissions()

    def _trim_memory(self) -> None:
        if len(self._records) > self.limit:
            del self._records[: len(self._records) - self.limit]


def create_feedback_store(
    path: str | Path, *, limit: int = RECORDS_LIMIT
) -> FeedbackStore | SQLiteFeedbackStore:
    """Журнал по ``DECISION_FEEDBACK_BACKEND``: JSONL по умолчанию, SQLite opt-in."""
    raw = os.environ.get("DECISION_FEEDBACK_BACKEND")
    backend = "jsonl" if raw is None else raw.strip().lower()
    if backend not in BACKENDS:
        raise ValueError(
            f"DECISION_FEEDBACK_BACKEND must be one of {BACKENDS}, got {backend!r}"
        )
    if backend == "sqlite":
        return SQLiteFeedbackStore(path, limit=limit)
    return FeedbackStore(path, limit=limit)
