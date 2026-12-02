"""Общий индекс выбора чекпоинта для multi-worker.

Каждый worker uvicorn держит собственный LRU загруженных голов, но поиск пака
(обход ``checkpoints/*/metadata.json`` и разбор JSON) при первом запросе подписи
дублируется во всех процессах. Индекс хранит на диске, какой чекпоинт выбран
для пары «подпись + размерность + режим голов + энкодер», и признак свежести
файла (``mtime_ns``/``size``/``sha256``). Первый worker платит за поиск, остальные
читают готовый ответ.

Тензоры между процессами не разделяются: PyTorch-модули нельзя безопасно
отобразить в общую память без внешнего store, поэтому ``heads.pt`` каждый
worker загружает сам. Экономия — обход каталогов и разбор метаданных, а не RAM.
Индекс включается только явно (``DECISION_HEADS_INDEX_DIR``); файл пишется
атомарно под ``flock``, каталог — ``0700``, сам файл — ``0600``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

try:  # pragma: no cover - Linux/CentOS имеют fcntl
    import fcntl
except ImportError:  # pragma: no cover - запасной путь без межпроцессной блокировки
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger("decision.heads_index")

INDEX_VERSION = 1
INDEX_FILENAME = "heads-index.json"
LOCK_FILENAME = "heads-index.lock"
DEFAULT_MAX_ENTRIES = 512
SHA_LIMIT_BYTES = 256 * 1024 * 1024
#: Сколько ждать межпроцессную блокировку: индекс — оптимизация, не отказ.
LOCK_TIMEOUT_SECONDS = 1.0


def _file_sha256(path: Path) -> str | None:
    """SHA256 файла; у очень больших чекпоинтов хэш не считаем."""
    try:
        if path.stat().st_size > SHA_LIMIT_BYTES:
            return None
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


class SharedHeadsIndex:
    """Файловый индекс выбранных чекпоинтов; потокобезопасен и межпроцессен."""

    def __init__(
        self,
        directory: str | Path,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        verify_sha: bool = False,
    ):
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self.directory = Path(directory)
        self.max_entries = int(max_entries)
        #: Сверять sha256 файла на каждом попадании (дорого для больших паков).
        self.verify_sha = bool(verify_sha)
        self.path = self.directory / INDEX_FILENAME
        self.lock_path = self.directory / LOCK_FILENAME
        self._stats_lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._stale = 0
        self._writes = 0
        self._errors = 0
        self._ensure_directory()

    def _ensure_directory(self) -> None:
        if self.directory.exists() and not self.directory.is_dir():
            raise ValueError(
                f"DECISION_HEADS_INDEX_DIR is not a directory: {self.directory}"
            )
        if not self.directory.exists():
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        mode = stat.S_IMODE(self.directory.stat().st_mode)
        if mode & 0o077:
            logger.warning(
                "heads index directory %s has permissions %o; expected 0700",
                self.directory,
                mode,
            )

    @contextmanager
    def _flock(self) -> Iterator[None]:
        """Эксклюзивная блокировка записи индекса (межпроцессная)."""
        if fcntl is None:  # pragma: no cover - нецелевые платформы
            yield
            return
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"heads index lock is busy: {self.lock_path}"
                        ) from None
                    time.sleep(0.01)
            yield
        finally:
            os.close(fd)

    def _read(self, *, count_errors: bool = True) -> dict[str, Any]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            if count_errors:
                self._bump("errors")
            logger.warning("cannot read heads index %s; ignoring", self.path)
            return {}
        if not isinstance(payload, dict) or payload.get("version") != INDEX_VERSION:
            if count_errors:
                self._bump("errors")
            return {}
        entries = payload.get("entries")
        return entries if isinstance(entries, dict) else {}

    def _bump(self, name: str) -> None:
        with self._stats_lock:
            setattr(self, f"_{name}", getattr(self, f"_{name}") + 1)

    @staticmethod
    def make_key(
        checkpoint_dir: str | Path,
        signature: str,
        dim: int | None,
        choice_head: str,
        encoder: str | None,
    ) -> str:
        """Ключ записи: каталог, подпись, размерность, режим голов и энкодер."""
        root = str(Path(checkpoint_dir).resolve())
        return "|".join(
            [root, str(dim), str(choice_head), str(encoder or ""), str(signature)]
        )

    @staticmethod
    def _safe_path(root: Path, relative: Any) -> Path | None:
        """Путь внутри ``root`` или ``None`` (защита от traversal/абсолюта)."""
        if not isinstance(relative, str) or not relative:
            return None
        candidate = Path(relative)
        if candidate.is_absolute():
            return None
        resolved = (root / candidate).resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            return None
        return resolved

    @staticmethod
    def _updated_at(entry: Any) -> float:
        if not isinstance(entry, dict):
            return 0.0
        try:
            return float(entry.get("updated_at", 0.0))
        except (TypeError, ValueError):
            return 0.0

    def lookup(self, key: str, checkpoint_dir: str | Path) -> Path | None:
        """Вернуть закэшированный чекпоинт, если файл и метаданные не изменились."""
        root = Path(checkpoint_dir).resolve()
        entry = self._read().get(key)
        if not isinstance(entry, dict):
            self._bump("misses")
            return None
        if entry.get("checkpoint_dir") != str(root):
            self._bump("stale")
            return None
        try:
            root_stat = root.stat()
        except OSError:
            self._bump("stale")
            return None
        if root_stat.st_mtime_ns != entry.get("dir_mtime_ns"):
            # В корне появился/исчез пак: прежний выбор мог устареть.
            self._bump("stale")
            return None
        candidate = self._safe_path(root, entry.get("path"))
        if candidate is None or not candidate.is_file():
            self._bump("stale")
            return None
        try:
            stat = candidate.stat()
        except OSError:
            self._bump("stale")
            return None
        if stat.st_mtime_ns != entry.get("mtime_ns") or stat.st_size != entry.get(
            "size"
        ):
            self._bump("stale")
            return None
        if self.verify_sha and entry.get("sha256"):
            # mtime/size можно подделать; sha закрывает подмену содержимого.
            actual = _file_sha256(candidate)
            if actual is not None and actual != entry["sha256"]:
                self._bump("stale")
                return None
        metadata = self._safe_path(root, entry.get("metadata"))
        if entry.get("metadata") is not None:
            if metadata is None or not metadata.is_file():
                self._bump("stale")
                return None
            try:
                meta_stat = metadata.stat()
            except OSError:
                self._bump("stale")
                return None
            if (
                meta_stat.st_mtime_ns != entry.get("metadata_mtime_ns")
                or meta_stat.st_size != entry.get("metadata_size")
            ):
                self._bump("stale")
                return None
        self._bump("hits")
        return candidate

    def store(
        self,
        key: str,
        checkpoint_dir: str | Path,
        chosen: str | Path,
        *,
        dir_mtime_ns: int | None = None,
    ) -> None:
        """Записать выбор чекпоинта атомарно; ошибки не ломают решение."""
        root = Path(checkpoint_dir).resolve()
        path = Path(chosen).resolve()
        try:
            relative = path.relative_to(root)
        except ValueError:
            logger.warning("checkpoint %s is outside %s; not indexed", path, root)
            return
        try:
            stat = path.stat()
            root_stat = root.stat()
        except OSError:
            return
        metadata_path = path.parent / "metadata.json"
        metadata: str | None = None
        metadata_stat: os.stat_result | None = None
        if metadata_path.is_file():
            try:
                metadata_stat = metadata_path.stat()
            except OSError:
                metadata_stat = None
            if metadata_stat is not None:
                metadata = str(metadata_path.relative_to(root))
        entry = {
            "checkpoint_dir": str(root),
            "path": str(relative),
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
            "dir_mtime_ns": (
                int(dir_mtime_ns)
                if dir_mtime_ns is not None
                else root_stat.st_mtime_ns
            ),
            "metadata": metadata,
            "metadata_mtime_ns": (
                metadata_stat.st_mtime_ns if metadata_stat is not None else None
            ),
            "metadata_size": (
                metadata_stat.st_size if metadata_stat is not None else None
            ),
            "sha256": _file_sha256(path),
            "updated_at": time.time(),
        }
        try:
            self._write_entry(key, entry)
        except (OSError, ValueError, TypeError):
            self._bump("errors")
            logger.warning("cannot update heads index %s", self.path, exc_info=True)
            return
        self._bump("writes")

    def _write_entry(self, key: str, entry: dict[str, Any]) -> None:
        """Прочитать актуальный индекс под flock, добавить запись и заменить файл."""
        with self._flock():
            entries = self._read(count_errors=False)
            entries[key] = entry
            if len(entries) > self.max_entries:
                ordered = sorted(
                    entries.items(),
                    key=lambda item: self._updated_at(item[1]),
                )
                entries = dict(ordered[-self.max_entries :])
            payload = {"version": INDEX_VERSION, "entries": entries}
            fd, tmp = tempfile.mkstemp(
                dir=self.directory, prefix=".heads-index-", suffix=".json"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
                    handle.write("\n")
                os.chmod(tmp, 0o600)
                os.replace(tmp, self.path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

    def entries(self) -> int:
        """Сколько записей лежит в индексе (для ``/info``)."""
        return len(self._read(count_errors=False))

    def clear(self) -> None:
        """Удалить индекс и обнулить счётчики (тесты и ручная инвалидация)."""
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        with self._stats_lock:
            self._hits = 0
            self._misses = 0
            self._stale = 0
            self._writes = 0
            self._errors = 0

    def stats(self) -> dict[str, Any]:
        """Счётчики попаданий/промахов для ``GET /info``."""
        with self._stats_lock:
            return {
                "enabled": True,
                "path": str(self.path),
                "entries": self.entries(),
                "hits": self._hits,
                "misses": self._misses,
                "stale": self._stale,
                "writes": self._writes,
                "errors": self._errors,
                "max_entries": self.max_entries,
                "verify_sha": self.verify_sha,
            }
