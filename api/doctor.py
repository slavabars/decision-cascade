"""``decision doctor``: диагностика окружения без загрузки весов.

Проверки намеренно дешёвые и офлайновые: версии пакетов, устройство,
конфигурация ``DECISION_*``, паки в каталоге чекпоинтов, кэш паков с Хаба,
права на журнал обратной связи, медиа-корень, занятость порта и прокси.
Модель и веса не загружаются, в сеть doctor не ходит.

Статусы:

* ``PASS`` — всё в порядке;
* ``WARN`` — сервис запустится, но поведение может отличаться от ожидаемого;
* ``FAIL`` — с текущей конфигурацией ``decision serve`` упадёт.

Секреты не печатаются: URL показываются в отредактированном виде (их готовит
``_check_serve``), ``DECISION_STATS_TOKEN`` в отчёт не попадает.
"""
from __future__ import annotations

import errno
import importlib.metadata
import json
import os
import socket
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from api.terminal import terminal_safe

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"

MIN_PYTHON = (3, 11)
DEFAULT_CHECKPOINT_DIR = "checkpoints"
LOOPBACK = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
FEEDBACK_BACKENDS = ("jsonl", "sqlite")


@dataclass
class Check:
    """Одна проверка: имя, статус, подробность и подсказка."""

    name: str
    status: str
    detail: str
    hint: str = ""


@dataclass
class DoctorReport:
    """Результат диагностики; ``ok`` — нет ни одного FAIL."""

    checks: list[Check] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(check.status != FAIL for check in self.checks)

    def count(self, status: str) -> int:
        return sum(1 for check in self.checks if check.status == status)

    def payload(self) -> dict[str, Any]:
        return {
            "command": "doctor",
            "ok": self.ok,
            "checks": [
                {
                    "name": check.name,
                    "status": check.status,
                    "detail": check.detail,
                    "hint": check.hint,
                }
                for check in self.checks
            ],
            "summary": {
                "pass": self.count(PASS),
                "warn": self.count(WARN),
                "fail": self.count(FAIL),
            },
            "config": self.config,
        }


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def _raw(name: str) -> str | None:
    return os.environ.get(name)


def _version(name: str) -> str | None:
    """Версия установленного пакета без его импорта."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _normalize_encoder(value: str) -> str:
    """``openai-community/gpt2`` и ``gpt2`` — один энкодер (как в сервисе)."""
    return str(value).strip().lower().rstrip("/").rsplit("/", 1)[-1]


def _check_python() -> Check:
    current = sys.version_info[:2]
    text = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if current < MIN_PYTHON:
        return Check(
            "python",
            FAIL,
            f"{text} < {MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
            "поставьте Python 3.11+ и пересоздайте .venv",
        )
    return Check("python", PASS, text)


def _check_torch() -> Check:
    version = _version("torch")
    if version is None:
        return Check(
            "torch",
            FAIL,
            "пакет не установлен",
            "uv pip install --python .venv/bin/python -r requirements.txt",
        )
    return Check("torch", PASS, version)


def _check_transformers(*, needed: bool) -> Check:
    version = _version("transformers")
    if version is None:
        if needed:
            return Check(
                "transformers",
                FAIL,
                "нужен для DECISION_MODEL_ID, но пакет не установлен",
                "uv pip install --python .venv/bin/python -r requirements.txt",
            )
        return Check("transformers", PASS, "не требуется")
    return Check("transformers", PASS, version)


def _check_device(*, active: bool, reason: str = "") -> Check:
    if not active:
        detail = f"не используется ({reason})" if reason else "не используется"
        return Check("device", PASS, detail)
    try:
        from src.device import check_dtype_device, resolve_device, resolve_dtype
    except ImportError as exc:  # torch не установлен — это уже FAIL у torch
        return Check(
            "device",
            FAIL,
            f"не удалось загрузить src.device: {exc}",
            "установите зависимости из requirements.txt",
        )

    raw_device = _raw("DECISION_DEVICE")
    raw_dtype = _raw("DECISION_DTYPE")
    try:
        device = resolve_device(raw_device)
        dtype = resolve_dtype(raw_dtype)
        check_dtype_device(dtype, device)
    except (RuntimeError, ValueError) as exc:
        return Check(
            "device",
            FAIL,
            str(exc),
            "DECISION_DEVICE=auto или cpu; DECISION_DTYPE=float32",
        )
    dtype_name = str(dtype).removeprefix("torch.")
    return Check(
        "device",
        PASS,
        f"{device} {dtype_name}",
        "явно задайте DECISION_DEVICE, если auto выбрал не то устройство",
    )


def _check_port(host: str, port: int) -> Check:
    """Проверяет занятость порта; чужая ошибка bind — WARN, а не FAIL."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock: socket.socket | None = None
    try:
        sock = socket.socket(family)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except OSError as exc:
        hint = (
            "проверьте адрес: IPv6 может быть отключён"
            if exc.errno in {errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT}
            else "остановите другой процесс или выберите --port"
        )
        return Check("port", WARN, f"{host}:{port} недоступен: {exc}", hint)
    finally:
        if sock is not None:
            sock.close()
    return Check("port", PASS, f"{host}:{port} свободен")


def _check_feedback(*, active: bool) -> Check:
    if not active:
        return Check("feedback", PASS, "не используется (обратная связь только у cascade)")
    raw_backend = _raw("DECISION_FEEDBACK_BACKEND")
    backend = "jsonl" if raw_backend is None else raw_backend.strip().lower()
    if backend not in FEEDBACK_BACKENDS:
        return Check(
            "feedback",
            FAIL,
            f"DECISION_FEEDBACK_BACKEND must be one of {FEEDBACK_BACKENDS}, "
            f"got {backend!r}",
            "оставьте jsonl или включите sqlite",
        )
    raw = _env("DECISION_FEEDBACK_PATH")
    if not raw:
        return Check("feedback", PASS, "журнал не задан (память процесса)")
    path = Path(raw).expanduser()
    if path.exists() and path.is_dir():
        return Check(
            "feedback",
            FAIL,
            f"{path} — каталог, а нужен файл журнала",
            "укажите DECISION_FEEDBACK_PATH на файл, а не на каталог",
        )
    if path.exists() and not os.access(path, os.R_OK):
        return Check(
            "feedback",
            FAIL,
            f"нет права чтения {path}",
            "выдайте права на файл журнала обратной связи",
        )
    if backend == "sqlite" and path.is_file():
        try:
            size = path.stat().st_size
        except OSError as exc:
            return Check(
                "feedback",
                FAIL,
                f"{path} не читается: {exc}",
                "проверьте права на файл журнала",
            )
        if size == 0:
            return Check(
                "feedback",
                PASS,
                f"{path}: пустой журнал, будет инициализирован",
            )
        try:
            with path.open("rb") as handle:
                header = handle.read(16)
        except OSError as exc:
            return Check(
                "feedback",
                FAIL,
                f"{path} не читается: {exc}",
                "проверьте права на файл журнала",
            )
        if header != b"SQLite format 3\x00":
            return Check(
                "feedback",
                FAIL,
                f"{path} — не база SQLite",
                "старый JSONL не мигрирует: укажите новый файл для "
                "DECISION_FEEDBACK_BACKEND=sqlite",
            )
    parent = path.parent
    if parent.exists() and not parent.is_dir():
        return Check(
            "feedback",
            FAIL,
            f"родитель {parent} — не каталог",
            "укажите DECISION_FEEDBACK_PATH внутри существующего каталога",
        )
    probe = parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not probe.is_dir():
        return Check(
            "feedback",
            FAIL,
            f"{probe} — не каталог",
            "укажите DECISION_FEEDBACK_PATH внутри существующего каталога",
        )
    if not os.access(probe, os.W_OK):
        return Check(
            "feedback",
            FAIL,
            f"нет права записи в {probe}",
            "выдайте права на каталог журнала обратной связи",
        )
    return Check("feedback", PASS, str(path))


def _check_media(*, active: bool) -> Check:
    if not active:
        return Check("media", PASS, "не используется (vision выключен)")
    raw = _env("DECISION_MEDIA_ROOT")
    if not raw:
        return Check(
            "media",
            WARN,
            "DECISION_MEDIA_ROOT не задан; изображения по путям недоступны",
            "задайте DECISION_MEDIA_ROOT или уберите DECISION_VISION_MODEL_ID",
        )
    path = Path(raw).expanduser()
    if not path.exists():
        return Check(
            "media",
            WARN,
            f"{path} не существует",
            "создайте каталог или уберите DECISION_MEDIA_ROOT",
        )
    if not path.is_dir():
        return Check(
            "media",
            FAIL,
            f"{path} — не каталог",
            "DECISION_MEDIA_ROOT должен указывать на каталог",
        )
    return Check("media", PASS, str(path))


def _check_ffmpeg(*, active: bool) -> Check:
    """Видео требует ffmpeg; при `DECISION_VIDEO=on` отсутствие — FAIL."""
    if not active:
        return Check("ffmpeg", PASS, "не требуется (видео выключено)")
    mode = (_env("DECISION_VIDEO") or "auto").strip().lower()
    if mode in {"off", "0", "false", "no"}:
        return Check("ffmpeg", PASS, "видео выключено (DECISION_VIDEO=off)")
    from src.media.video import ffmpeg_status

    status = ffmpeg_status()
    if status is None:
        if mode in {"on", "1", "true", "yes", "require"}:
            return Check(
                "ffmpeg",
                FAIL,
                "DECISION_VIDEO=on, но ffmpeg/ffprobe не найдены",
                "apt install ffmpeg / dnf install ffmpeg (RPM Fusion)",
            )
        return Check(
            "ffmpeg",
            WARN,
            "ffmpeg/ffprobe не найдены: видео отключено",
            "apt install ffmpeg или DECISION_VIDEO=off",
        )
    return Check("ffmpeg", PASS, status)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value) if float(value).is_integer() else None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _check_packs(
    *, active: bool, expected_dim: int | None, reason: str = ""
) -> list[Check]:
    """Проверяет паки ровно в той раскладке, в которой их читает сервис."""
    if not active:
        detail = f"не используется ({reason})" if reason else "не используется"
        return [Check("packs", PASS, detail)]
    root_raw = _env("DECISION_CHECKPOINT_DIR")
    root = Path(root_raw or DEFAULT_CHECKPOINT_DIR).expanduser()
    if not root.is_dir():
        return []

    pack_dirs: list[Path] = []
    try:
        if (root / "metadata.json").is_file():
            pack_dirs.append(root)
        pack_dirs.extend(
            metadata.parent
            for metadata in sorted(root.glob("*/metadata.json"))
        )
    except OSError as exc:
        return [Check("packs", FAIL, f"{root} не читается: {exc}", "проверьте права")]
    if not pack_dirs:
        flat = sorted(root.glob("*.pt")) + [
            path
            for path in sorted(root.glob("*/*.pt"))
            if path.name != "heads.pt"
        ]
        if flat:
            return [
                Check(
                    "packs",
                    PASS,
                    f"найдено {len(flat)} чекпоинтов без metadata.json",
                )
            ]
        return [
            Check(
                "packs",
                WARN,
                f"в {root} нет паков с metadata.json",
                "сервис стартует без обученных голов; положите пак или задайте DECISION_PACK_REPO",
            )
        ]

    model_id = _env("DECISION_MODEL_ID")
    checks: list[Check] = []
    for pack in pack_dirs:
        name = f"pack:{pack.name}"
        try:
            payload = json.loads(
                (pack / "metadata.json").read_text(encoding="utf-8")
            )
        except OSError as exc:
            checks.append(
                Check(
                    name,
                    FAIL,
                    f"metadata.json не читается: {exc}",
                    "перезагрузите пак",
                )
            )
            continue
        except ValueError as exc:
            checks.append(
                Check(
                    name,
                    FAIL,
                    f"metadata.json — не JSON: {exc}",
                    "перезагрузите пак или удалите каталог",
                )
            )
            continue
        if not isinstance(payload, dict):
            checks.append(
                Check(
                    name,
                    FAIL,
                    "metadata.json должен быть объектом",
                    "перезагрузите пак",
                )
            )
            continue
        if not (pack / "heads.pt").is_file():
            checks.append(
                Check(
                    name,
                    FAIL,
                    "нет heads.pt",
                    "пак неполный: перезагрузите его целиком",
                )
            )
            continue

        pack_encoder = payload.get("encoder")
        if model_id and pack_encoder and (
            _normalize_encoder(pack_encoder) != _normalize_encoder(model_id)
        ):
            checks.append(
                Check(
                    name,
                    WARN,
                    f"энкодер пака {pack_encoder!r} != DECISION_MODEL_ID {model_id!r}",
                    "пак будет пропущен; задайте совпадающий DECISION_MODEL_ID",
                )
            )
            continue
        pack_dim = payload.get("feature_dim")
        if pack_dim is not None:
            pack_dim_int = _as_int(pack_dim)
            if pack_dim_int is None:
                checks.append(
                    Check(
                        name,
                        WARN,
                        f"feature_dim пака не число: {pack_dim!r}",
                        "перезагрузите пак",
                    )
                )
                continue
            if expected_dim is not None and pack_dim_int != expected_dim:
                checks.append(
                    Check(
                        name,
                        WARN,
                        f"feature_dim пака {pack_dim_int} != feature_dim сервиса {expected_dim}",
                        "пак обучен под другую размерность; переобучите под dim "
                        "сервиса или задайте энкодер/DECISION_FEATURE_DIM под пак",
                    )
                )
                continue
        checks.append(Check(name, PASS, f"heads.pt, encoder={pack_encoder or '?'}"))
    return checks


def _check_pack_repo(*, active: bool) -> Check:
    value = _env("DECISION_PACK_REPO")
    if not value:
        return Check("pack_repo", PASS, "не задан")
    if not active:
        return Check("pack_repo", PASS, "не используется (внешний backend)")
    from src.packs_hub import cache_dir, parse_source, verify_manifest

    try:
        source = parse_source(value)
    except ValueError as exc:
        return Check(
            "pack_repo",
            FAIL,
            str(exc),
            "формат: owner/name[@revision]",
        )
    try:
        target = cache_dir() / source.repo.replace("/", "--") / source.revision
        has_manifest = (target / "manifest.json").is_file()
    except OSError as exc:
        return Check("pack_repo", WARN, f"кэш не читается: {exc}")
    if not has_manifest:
        return Check(
            "pack_repo",
            WARN,
            f"{source.repo}@{source.revision} нет в кэше",
            "при старте сервис скачает пак; заранее: decision pack install",
        )
    try:
        manifest = verify_manifest(target)
    except (RuntimeError, OSError, TypeError, ValueError) as exc:
        return Check(
            "pack_repo",
            WARN,
            f"кэш не прошёл проверку: {exc}",
            "сервис перекачает кэш при старте; проверьте сеть",
        )
    packs = len(manifest.get("packs", []))
    return Check("pack_repo", PASS, f"{source.repo}@{source.revision}: {packs} паков")


def _check_proxy(config: dict[str, Any]) -> Check:
    proxies = {
        name: os.environ.get(name)
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
        if os.environ.get(name)
    }
    if not proxies:
        return Check("proxy", PASS, "переменные прокси не заданы")
    urls = [config.get("backend_url"), config.get("fallback_url")]
    local = any(
        isinstance(url, str) and any(host in url for host in LOOPBACK)
        for url in urls
    )
    no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    if local and not _no_proxy_covers_loopback(no_proxy):
        return Check(
            "proxy",
            WARN,
            f"прокси задан ({', '.join(proxies)}), backend на loopback",
            "добавьте NO_PROXY=127.0.0.1,localhost",
        )
    return Check("proxy", PASS, f"задан {', '.join(proxies)}")


def _no_proxy_covers_loopback(value: str) -> bool:
    """Понимает ``*``, ``.localhost``, ``127.0.0.1:8000`` и ``127.0.0.0/8``."""
    for entry in value.split(","):
        item = entry.strip().lower()
        if not item:
            continue
        if item == "*":
            return True
        if item.startswith("["):
            end = item.find("]")
            item = item[1:end] if end != -1 else item[1:]
        elif item.count(":") == 1:
            item = item.split(":", 1)[0]
        item = item.lstrip(".")
        if item in {"127.0.0.1", "localhost", "::1", "0.0.0.0", "127.0.0.0/8"}:
            return True
        if item.startswith("127."):
            return True
    return False


def _config_checks(
    errors: Sequence[str], warnings: Sequence[str]
) -> list[Check]:
    checks: list[Check] = []
    for error in errors:
        checks.append(
            Check(
                "config",
                FAIL,
                error,
                "исправьте DECISION_* и повторите decision doctor",
            )
        )
    for warning in warnings:
        checks.append(Check("config", WARN, warning))
    if not checks:
        checks.append(Check("config", PASS, "DECISION_* согласованы"))
    return checks


def run_doctor(
    *,
    host: str,
    port: int,
    config_errors: Sequence[str] = (),
    config_warnings: Sequence[str] = (),
    config: dict[str, Any] | None = None,
) -> DoctorReport:
    """Собирает все проверки; модель и сеть не трогает."""
    snapshot = dict(config or {})
    flags = _active_checks(snapshot)
    remote = snapshot.get("model_source") == "remote"
    device_reason = "внешний backend" if remote else "hash-энкодер"
    packs_reason = (
        "внешний backend" if remote else "паки берутся из кэша Хаба"
    )
    report = DoctorReport(config=snapshot)
    report.checks.extend(
        [
            _check_python(),
            _check_torch(),
            _check_transformers(needed=flags["transforms"]),
            _check_device(active=flags["device"], reason=device_reason),
            _check_port(host, port),
            _check_feedback(active=flags["feedback"]),
            _check_media(active=flags["media"]),
            _check_ffmpeg(active=flags["media"]),
            *_check_packs(
                active=flags["packs"],
                expected_dim=_as_int(snapshot.get("feature_dim")),
                reason=packs_reason,
            ),
            _check_pack_repo(active=flags["pack_repo"]),
            _check_proxy(snapshot),
            *_config_checks(config_errors, config_warnings),
        ]
    )
    # Один и тот же дефект пути журнала уже показан как FAIL config — не
    # дублируем его отдельной строкой feedback.
    if any(
        check.name == "config"
        and check.status == FAIL
        and "feedback" in check.detail.lower()
        for check in report.checks
    ):
        report.checks = [
            check for check in report.checks if check.name != "feedback"
        ]
    return report


def _active_checks(config: dict[str, Any]) -> dict[str, bool]:
    """Какие проверки имеют смысл в этой конфигурации.

    Рантайм создаёт локальный сервис только без ``DECISION_BACKEND=http``;
    vision, паки и журнал обратной связи включаются своими переменными.
    """
    remote = config.get("model_source") == "remote"
    local = not remote
    backend = config.get("backend", "local")
    vision = bool(config.get("vision_model_id"))
    encoder = config.get("model_source") in {"encoder", "vision-only"}
    return {
        "transforms": local and encoder,
        "device": local and encoder,
        "feedback": backend == "cascade",
        "media": local and vision,
        "packs": local and not config.get("pack_repo"),
        "pack_repo": local,
    }


def format_report(report: DoctorReport) -> str:
    """Человекочитаемый отчёт: статус, имя, подробность и подсказка."""
    names = [terminal_safe(check.name) for check in report.checks]
    width = max((len(name) for name in names), default=0)
    lines = ["decision doctor"]
    for check, name in zip(report.checks, names):
        lines.append(
            f"  {check.status:<4} {name:<{width}}  {terminal_safe(check.detail)}"
        )
        if check.hint and check.status != PASS:
            lines.append(f"         hint: {terminal_safe(check.hint)}")
    summary = (
        f"PASS {report.count(PASS)} · WARN {report.count(WARN)} · "
        f"FAIL {report.count(FAIL)}"
    )
    lines.append(summary)
    return "\n".join(lines)
