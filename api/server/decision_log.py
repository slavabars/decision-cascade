"""Аудит-журнал решений: decision_id -> решение, без state по умолчанию.

JSONL, по строке на решение. Журнал нужен для аудита и будущего фидбэка по
``decision_id``. ``state`` не пишется, если явно не включить
``DECISION_DECISION_LOG_STATE=1``; изображения и тела фидбэка не пишутся всегда.

Если задан ``DECISION_DECISION_LOG_KEY_FILE``, ``state`` пишется только
зашифрованным (AES-256-GCM, ключ из файла), а остальные поля остаются
читаемыми: журнал нужен людям, а PII — только ``state``. Старые записи с
открытым ``state`` продолжают читаться, поэтому включение шифрования не
требует переписывать журнал.
"""
from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import logging
import os
import stat
import threading
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

logger = logging.getLogger("decision.audit")

DEFAULT_TTL_HOURS = 168
DEFAULT_MAX_EVENTS = 100_000
DEFAULT_MAX_BYTES = 50_000_000

KEY_BYTES = 32
NONCE_BYTES = 12
STATE_AAD = b"decision-cascade:audit:state:v1:"


def _env_int(name: str, default: int, *, lo: int, hi: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an int in [{lo}, {hi}]") from exc
    if not lo <= value <= hi:
        raise RuntimeError(f"{name} must be in [{lo}, {hi}]")
    return value


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_ts(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _unb64(value: object) -> bytes:
    if not isinstance(value, str):
        raise TypeError("expected base64 string")
    return base64.b64decode(value.encode("ascii"), validate=True)


def _state_aad(decision_id: str) -> bytes:
    return STATE_AAD + decision_id.encode("utf-8")


def _decode_key(line: str, source: str) -> bytes:
    """32-байтный ключ в hex или base64; ничего больше не принимаем."""
    text = line.strip()
    if len(text) == KEY_BYTES * 2:
        try:
            key = bytes.fromhex(text)
        except ValueError:
            key = b""
        if len(key) == KEY_BYTES:
            return key
    try:
        key = base64.b64decode(text.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError):
        key = b""
    if len(key) == KEY_BYTES:
        return key
    raise RuntimeError(
        f"{source}: each key line must be 32 bytes in hex or base64"
    )


class AuditCipher:
    """AES-256-GCM для поля ``state``; первая строка ключевого файла — текущая.

    Дополнительные строки — прежние ключи: так ротация не делает старые записи
    нечитаемыми. ``key_id`` — первые 8 hex от SHA-256 ключа, чтобы при чтении
    выбрать нужный ключ и не перебирать все.
    """

    def __init__(self, keys: list[bytes]):
        if not keys:
            raise RuntimeError("decision log key file has no keys")
        self._keys = [
            (hashlib.sha256(key).hexdigest()[:8], AESGCM(key)) for key in keys
        ]

    @classmethod
    def from_file(cls, path: Path) -> AuditCipher:
        path = Path(path).expanduser()
        try:
            info = path.stat()
        except OSError as exc:
            raise RuntimeError(
                f"decision log key file is unreadable: {path}"
            ) from exc
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError(
                f"decision log key file is not a regular file: {path}"
            )
        if stat.S_IMODE(info.st_mode) & 0o077:
            raise RuntimeError(
                "decision log key file must not be group/world accessible: "
                f"{path}"
            )
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise RuntimeError(
                f"decision log key file is unreadable: {path}"
            ) from exc
        keys = [
            _decode_key(line, str(path))
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        return cls(keys)

    def encrypt_state(self, decision_id: str, state: str) -> dict[str, Any]:
        key_id, aead = self._keys[0]
        nonce = os.urandom(NONCE_BYTES)
        ciphertext = aead.encrypt(nonce, state.encode("utf-8"), _state_aad(decision_id))
        return {
            "v": 1,
            "alg": "AES-256-GCM",
            "key_id": key_id,
            "nonce": _b64(nonce),
            "ct": _b64(ciphertext),
        }

    def decrypt_state(self, decision_id: str, envelope: object) -> str | None:
        if not isinstance(envelope, dict):
            return None
        try:
            nonce = _unb64(envelope["nonce"])
            ciphertext = _unb64(envelope["ct"])
        except (KeyError, TypeError, ValueError):
            return None
        key_id = envelope.get("key_id")
        for candidate, aead in self._keys:
            if key_id is not None and candidate != key_id:
                continue
            try:
                return aead.decrypt(
                    nonce, ciphertext, _state_aad(decision_id)
                ).decode("utf-8")
            except (InvalidTag, UnicodeDecodeError, ValueError):
                continue
        return None


class DecisionLog:
    """Потокобезопасный JSONL-журнал; ``path=None`` — журнал выключен."""

    def __init__(
        self,
        path: Path | None,
        *,
        store_state: bool = False,
        ttl_hours: int = DEFAULT_TTL_HOURS,
        max_events: int = DEFAULT_MAX_EVENTS,
        max_bytes: int = DEFAULT_MAX_BYTES,
        key_file: Path | None = None,
    ):
        self.path = Path(path).expanduser() if path is not None else None
        self.store_state = store_state
        self.ttl_hours = max(1, int(ttl_hours))
        self.max_events = max(1, int(max_events))
        self.max_bytes = max(1, int(max_bytes))
        self._cipher = (
            AuditCipher.from_file(Path(key_file)) if key_file is not None else None
        )
        self._lock = threading.Lock()
        self._appends = 0

    @classmethod
    def from_env(cls) -> DecisionLog:
        raw = os.environ.get("DECISION_DECISION_LOG", "").strip()
        if not raw:
            return cls(None)
        store_state = os.environ.get("DECISION_DECISION_LOG_STATE", "0").lower() in {
            "1",
            "true",
            "yes",
        }
        key_raw = os.environ.get("DECISION_DECISION_LOG_KEY_FILE", "").strip()
        key_file = Path(key_raw).expanduser() if key_raw else None
        log = cls(
            Path(raw),
            store_state=store_state,
            ttl_hours=_env_int(
                "DECISION_DECISION_LOG_TTL_HOURS",
                DEFAULT_TTL_HOURS,
                lo=1,
                hi=24 * 365 * 10,
            ),
            max_events=_env_int(
                "DECISION_DECISION_LOG_MAX_EVENTS",
                DEFAULT_MAX_EVENTS,
                lo=1,
                hi=10_000_000,
            ),
            max_bytes=_env_int(
                "DECISION_DECISION_LOG_MAX_BYTES",
                DEFAULT_MAX_BYTES,
                lo=1,
                hi=10_000_000_000,
            ),
            key_file=key_file,
        )
        if log.store_state and log._cipher is None:
            logger.warning(
                "decision log stores state in plaintext; set "
                "DECISION_DECISION_LOG_KEY_FILE to encrypt it"
            )
        try:
            log.prune()
        except OSError as exc:
            logger.warning("decision log prune failed: %s", exc)
        return log

    @property
    def enabled(self) -> bool:
        return self.path is not None

    @property
    def encrypts_state(self) -> bool:
        return self._cipher is not None

    def record(
        self,
        *,
        decision_id: str,
        questions: dict[str, str],
        decisions: dict[str, Any],
        usage: dict[str, Any],
        trained: bool | None,
        backend: str,
        state: str | None = None,
        policy: dict[str, Any] | None = None,
    ) -> bool:
        if self.path is None:
            return False
        entry: dict[str, Any] = {
            "v": 1,
            "decision_id": decision_id,
            "ts": _iso(_now()),
            "questions": dict(questions),
            "decisions": {
                name: dataclasses.asdict(result) for name, result in decisions.items()
            },
            "usage": dict(usage),
            "trained": trained,
            "backend": backend,
        }
        if self.store_state and state is not None:
            if self._cipher is not None:
                entry["state_enc"] = self._cipher.encrypt_state(decision_id, state)
            else:
                entry["state"] = state
        if policy:
            entry["policy"] = policy
        line = json.dumps(entry, ensure_ascii=False, default=str)
        try:
            with self._lock:
                self._ensure_path_locked()
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                self._appends += 1
                too_big = False
                try:
                    too_big = self.path.stat().st_size > self.max_bytes
                except OSError:
                    pass
                if self._appends % 1000 == 0 or too_big:
                    self._compact_locked()
        except OSError as exc:
            logger.warning("decision log append failed: %s", exc)
            return False
        return True

    def is_expired(self, entry: dict[str, Any]) -> bool:
        """Истёк ли срок хранения записи (для 410 на фидбэк)."""
        ts = _parse_ts(entry.get("ts"))
        if ts is None:
            return True
        return ts < _now() - timedelta(hours=self.ttl_hours)

    def get(self, decision_id: str) -> dict[str, Any] | None:
        if self.path is None:
            return None
        with self._lock:
            for entry in self._read_locked():
                if entry.get("decision_id") == decision_id:
                    return self._decrypted(entry)
        return None

    def get_many(self, decision_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        """Один проход по журналу для набора id (фидбэк-пакет)."""
        if self.path is None:
            return {}
        wanted = set(decision_ids)
        with self._lock:
            return {
                entry["decision_id"]: self._decrypted(entry)
                for entry in self._read_locked()
                if entry.get("decision_id") in wanted
            }

    def _decrypted(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Вернуть запись с открытым ``state``; ошибка ключа не ломает чтение."""
        envelope = entry.pop("state_enc", None)
        if envelope is None:
            return entry
        if self._cipher is None:
            logger.warning(
                "decision log state is encrypted but no key file is configured"
            )
            return entry
        state = self._cipher.decrypt_state(
            str(entry.get("decision_id", "")), envelope
        )
        if state is None:
            logger.warning(
                "decision log state failed to decrypt for %s",
                entry.get("decision_id"),
            )
        else:
            entry["state"] = state
        return entry

    def delete(self, decision_id: str) -> bool:
        if self.path is None:
            return False
        with self._lock:
            entries = self._read_locked()
            kept = [entry for entry in entries if entry.get("decision_id") != decision_id]
            if len(kept) == len(entries):
                return False
            self._rewrite_locked(kept)
        return True

    def prune(self) -> int:
        """Удаляет записи старше TTL; возвращает число удалённых."""
        if self.path is None:
            return 0
        with self._lock:
            entries = self._read_locked()
            cutoff = _now() - timedelta(hours=self.ttl_hours)
            kept = self._bounded_locked(
                [
                    entry
                    for entry in entries
                    if (ts := _parse_ts(entry.get("ts"))) is not None
                    and ts >= cutoff
                ]
            )
            if len(kept) != len(entries):
                self._rewrite_locked(kept)
            return len(entries) - len(kept)

    def _ensure_path_locked(self) -> None:
        assert self.path is not None
        parent = self.path.parent
        if not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(parent, 0o700)
            except OSError:
                pass
        if not self.path.exists():
            self.path.touch(mode=0o600, exist_ok=True)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def _read_locked(self) -> list[dict[str, Any]]:
        assert self.path is not None
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        try:
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        logger.warning("skip broken decision log line")
                        continue
                    if isinstance(entry, dict):
                        entries.append(entry)
        except OSError as exc:
            logger.warning("decision log read failed: %s", exc)
            return []
        return entries

    def _compact_locked(self) -> None:
        entries = self._read_locked()
        cutoff = _now() - timedelta(hours=self.ttl_hours)
        kept = self._bounded_locked(
            [
                entry
                for entry in entries
                if (ts := _parse_ts(entry.get("ts"))) is not None
                and ts >= cutoff
            ],
            # Гистерезис: после компакции остаётся половина лимита, иначе
            # следующий append снова превышает потолок и запускает перезапись.
            limit=max(1, self.max_bytes // 2),
        )
        self._rewrite_locked(kept)

    def _bounded_locked(
        self,
        entries: list[dict[str, Any]],
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Оставляет последние записи в пределах max_events и ``limit`` байт."""
        entries = entries[-self.max_events :]
        cap = self.max_bytes if limit is None else max(1, limit)
        kept: list[dict[str, Any]] = []
        total = 0
        for entry in reversed(entries):
            size = len(
                json.dumps(entry, ensure_ascii=False, default=str).encode("utf-8")
            ) + 1
            if total + size > cap:
                break
            kept.append(entry)
            total += size
        kept.reverse()
        return kept

    def _rewrite_locked(self, entries: Iterable[dict[str, Any]]) -> None:
        assert self.path is not None
        tmp = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        fd = os.open(
            tmp,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_NOFOLLOW,
            0o600,
        )
        try:
            os.fchmod(fd, 0o600)
        except Exception:
            os.close(fd)
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                for entry in entries:
                    handle.write(
                        json.dumps(entry, ensure_ascii=False, default=str) + "\n"
                    )
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        os.replace(tmp, self.path)


__all__ = ["DEFAULT_MAX_EVENTS", "DEFAULT_TTL_HOURS", "DecisionLog"]
