"""CLI ``decision``: сервис, диагностика, паки, оценка и обучение.

Одна точка входа вместо запоминания модулей: `decision serve` поднимает API,
`decision doctor` проверяет окружение, `decision pack` управляет кэшем весов,
`decision eval` и `decision train` запускают существующие прогоны из `eval.*`
и `training.recipe.*`, `decision feedback` и `decision batch` работают с
журналом и пакетными запросами. Ошибка аргументов — код 2 без traceback.

Коды выхода:

* ``0`` — успех;
* ``2`` — ошибка аргументов или конфигурации ``DECISION_*``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from api.terminal import json_dumps as _json_dumps
from api.terminal import terminal_safe as _terminal_safe
from api.terminal import terminal_safe_multiline as _terminal_safe_multiline
from src import __version__

EXIT_OK = 0
EXIT_USAGE = 2
EVAL_SUITES = {
    "report": "eval.report.run",
    "calibration": "eval.calibration.run",
    "latency": "eval.latency.run",
    "competitors": "eval.competitors.run",
}
TRAIN_SUITES = {
    "heads": "training.recipe.train_heads",
    "calibrate": "training.recipe.calibrate_temperature",
}

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_CHECKPOINT_DIR = "checkpoints"

BACKENDS = ("local", "http", "cascade")
ENCODER_KINDS = ("causal", "encoder")
# Значения совпадают с api.server.main.create_cascade_backend: threshold и
# confidence — это обычный порог, benefit-aware — синоним benefit.
CASCADE_POLICIES = (
    "",
    "threshold",
    "confidence",
    "benefit",
    "benefit-aware",
    "conformal",
)
_CASCADE_CANONICAL = {"threshold": "", "confidence": "", "benefit-aware": "benefit"}
UNTRAINED_POLICIES = ("auto", "allow", "refuse", "fallback")
# Значения совпадают с src.decision_head.heads.CHOICE_HEADS.
CHOICE_HEADS = ("linear", "option_scoring")
FEEDBACK_BACKENDS = ("jsonl", "sqlite")
ROUTER_MODES = ("off", "exact", "embedding")
LOG_LEVELS = ("critical", "error", "warning", "info", "debug", "trace")


@dataclass
class ServeReport:
    """Результат проверки конфигурации без загрузки модели и без сети."""

    config: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _raw(name: str) -> str | None:
    return os.environ.get(name)


def _redact_url(url: str) -> str:
    """Прячет userinfo и query; неразбираемый URL не печатает ни фрагмента."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return "<unparseable url>"
    if not host or not parts.netloc:
        return "<unparseable url>"
    netloc = host
    if port is not None:
        netloc = f"{netloc}:{port}"
    if parts.username is not None or parts.password is not None:
        netloc = f"***@{netloc}"
    query = "?<redacted>" if parts.query else ""
    return urlunsplit((parts.scheme, netloc, parts.path, "", "")) + query


def _url_problem(url: str) -> str | None:
    """Возвращает причину, почему URL не годится для HTTP, или ``None``."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port
    except ValueError:
        return "is not a valid URL"
    if parts.scheme.lower() not in {"http", "https"}:
        return "must use http or https"
    if not parts.netloc or not host:
        return "must include a host"
    return None


def _number(name: str, raw: str) -> float:
    """Число из окружения; пустая строка — ошибка, как в рантайме."""
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {raw!r}")
    return value


def _positive_int(name: str, raw: str | None, default: int, *, hi: int) -> int:
    # Пустая строка — ошибка: рантайм подставляет default только при None.
    value = default if raw is None else raw.strip()
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if not 1 <= parsed <= hi:
        raise ValueError(f"{name} must be between 1 and {hi}, got {parsed}")
    return parsed


def _non_negative_int(name: str, raw: str | None, default: int) -> int:
    value = default if raw is None else raw.strip()
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0, got {parsed}")
    return parsed


def _positive_float(name: str, raw: str | None) -> float | None:
    if raw is None:
        return None
    value = _number(name, raw)
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def _check_backend_options(report: ServeReport) -> None:
    """Таймаут и retry внешнего бэкенда читаются на старте, как в main."""
    try:
        timeout = _positive_float(
            "DECISION_BACKEND_TIMEOUT", _raw("DECISION_BACKEND_TIMEOUT")
        )
        retries = _non_negative_int(
            "DECISION_BACKEND_RETRIES",
            _raw("DECISION_BACKEND_RETRIES"),
            1,
        )
    except ValueError as exc:
        report.errors.append(str(exc))
        return
    report.config["backend_timeout"] = 60.0 if timeout is None else timeout
    report.config["backend_retries"] = retries


def _check_serve(host: str, port: int) -> ServeReport:
    """Лёгкая проверка ``DECISION_*``; ничего не скачивает и не импортирует API."""
    report = ServeReport(config={"host": host, "port": port})

    backend = _env("DECISION_BACKEND").lower() or "local"
    report.config["backend"] = backend
    if backend not in BACKENDS:
        report.errors.append(
            f"DECISION_BACKEND must be one of {BACKENDS} or empty, got {backend!r}"
        )

    if backend in {"http", "cascade"}:
        _check_backend_options(report)

    if backend == "http":
        url = _env("DECISION_BACKEND_URL")
        if not url:
            report.errors.append("DECISION_BACKEND=http requires DECISION_BACKEND_URL")
        else:
            report.config["backend_url"] = _redact_url(url)
            problem = _url_problem(url)
            if problem:
                report.errors.append(f"DECISION_BACKEND_URL {problem}")
    elif backend == "cascade":
        url = _env("DECISION_CASCADE_FALLBACK_URL")
        if not url:
            report.errors.append(
                "DECISION_BACKEND=cascade requires DECISION_CASCADE_FALLBACK_URL"
            )
        else:
            report.config["fallback_url"] = _redact_url(url)
            problem = _url_problem(url)
            if problem:
                report.errors.append(f"DECISION_CASCADE_FALLBACK_URL {problem}")
        policy = _check_cascade_settings(report)
        _check_cascade_artifacts(report, policy)
        _check_feedback_path(report)

    model_id = _env("DECISION_MODEL_ID")
    vision_id = _env("DECISION_VISION_MODEL_ID")
    report.config["model_id"] = model_id or None
    report.config["vision_model_id"] = vision_id or None
    report.config["encoder_kind"] = None
    report.config["feature_dim"] = None
    report.config["max_length"] = None
    report.config["encode_batch"] = None

    if backend == "http":
        # Внешний бэкенд не создаёт локальный сервис: модель, паки и vision
        # в этом режиме не используются.
        report.config["model_source"] = "remote"
        _check_logging(report)
        return report

    if model_id:
        report.config["model_source"] = "encoder"
    elif vision_id:
        report.config["model_source"] = "vision-only"
    else:
        report.config["model_source"] = "hash"

    kind = _env("DECISION_ENCODER_KIND").lower() or "causal"
    report.config["encoder_kind"] = kind
    if kind not in ENCODER_KINDS:
        report.errors.append(
            f"DECISION_ENCODER_KIND must be one of {ENCODER_KINDS}, got {kind!r}"
        )

    _check_local_service_settings(report)

    if model_id:
        try:
            report.config["feature_dim"] = _positive_int(
                "DECISION_FEATURE_DIM",
                _raw("DECISION_FEATURE_DIM"),
                768,
                hi=8192,
            )
            report.config["max_length"] = _max_length()
            report.config["encode_batch"] = _positive_int(
                "DECISION_ENCODE_BATCH",
                _raw("DECISION_ENCODE_BATCH"),
                16,
                hi=4096,
            )
        except ValueError as exc:
            report.errors.append(str(exc))
    else:
        report.config["feature_dim"] = 64

    if model_id or vision_id:
        _check_device(report)

    _check_checkpoints(report)
    _check_vision(report, vision_id)
    _check_logging(report)
    return report


def _check_local_service_settings(report: ServeReport) -> None:
    raw_untrained = _raw("DECISION_UNTRAINED")
    untrained = "auto" if raw_untrained is None else raw_untrained.strip().lower()
    if untrained not in UNTRAINED_POLICIES:
        report.errors.append(
            f"DECISION_UNTRAINED must be one of {UNTRAINED_POLICIES}, "
            f"got {untrained!r}"
        )
    report.config["untrained"] = untrained

    try:
        cache_size = _positive_int(
            "DECISION_HEADS_CACHE_SIZE",
            _raw("DECISION_HEADS_CACHE_SIZE"),
            64,
            hi=1024,
        )
    except ValueError as exc:
        report.errors.append(str(exc))
    else:
        report.config["heads_cache_size"] = cache_size

    raw_choice = _raw("DECISION_CHOICE_HEAD")
    choice_head = "linear" if raw_choice is None else raw_choice.strip().lower()
    if choice_head not in CHOICE_HEADS:
        report.errors.append(
            f"DECISION_CHOICE_HEAD must be one of {CHOICE_HEADS}, "
            f"got {choice_head!r}"
        )
    report.config["choice_head"] = choice_head

    raw_router = _raw("DECISION_QUESTION_ROUTER")
    router = "off" if raw_router is None else raw_router.strip().lower()
    if router not in ROUTER_MODES:
        report.errors.append(
            f"DECISION_QUESTION_ROUTER must be one of {ROUTER_MODES}, "
            f"got {router!r}"
        )
    report.config["question_router"] = router

    raw_router_threshold = _raw("DECISION_QUESTION_ROUTER_THRESHOLD")
    if raw_router_threshold is not None and raw_router_threshold.strip():
        try:
            threshold = _number(
                "DECISION_QUESTION_ROUTER_THRESHOLD", raw_router_threshold
            )
        except ValueError as exc:
            report.errors.append(str(exc))
        else:
            if not 0.0 <= threshold <= 1.0:
                report.errors.append(
                    "DECISION_QUESTION_ROUTER_THRESHOLD must be in [0, 1], "
                    f"got {threshold}"
                )
            report.config["question_router_threshold"] = threshold


def _check_cascade_settings(report: ServeReport) -> str:
    raw = _env("DECISION_CASCADE_POLICY").lower()
    if raw not in CASCADE_POLICIES:
        report.errors.append(
            "DECISION_CASCADE_POLICY must be one of "
            f"{[p for p in CASCADE_POLICIES if p]}, got {raw!r}"
        )
        return ""
    policy = _CASCADE_CANONICAL.get(raw, raw)
    if policy:
        report.config["cascade_policy"] = policy

    raw_threshold = _raw("DECISION_CASCADE_THRESHOLD")
    if raw_threshold is not None:
        try:
            value = _number("DECISION_CASCADE_THRESHOLD", raw_threshold)
        except ValueError as exc:
            report.errors.append(str(exc))
        else:
            # Benefit-политика порог не использует; остальные ветки передают
            # его в каскад, который держит [0, 1].
            if policy != "benefit" and not 0.0 <= value <= 1.0:
                report.errors.append(
                    "DECISION_CASCADE_THRESHOLD must be between 0 and 1, "
                    f"got {value}"
                )
            report.config["cascade_threshold"] = value

    if policy == "benefit":
        accuracy = _env("DECISION_CASCADE_REMOTE_ACCURACY")
        if not accuracy:
            report.errors.append(
                "DECISION_CASCADE_POLICY=benefit requires "
                "DECISION_CASCADE_REMOTE_ACCURACY (см. "
                "python -m eval.competitors.fit_remote_accuracy)"
            )
        else:
            _check_remote_accuracy(report, accuracy)
        bound = _env("DECISION_CASCADE_REMOTE_ACCURACY_BOUND").lower() or "point"
        if bound not in {"point", "lower"}:
            report.errors.append(
                "DECISION_CASCADE_REMOTE_ACCURACY_BOUND must be 'point' or "
                f"'lower', got {bound!r}"
            )
        report.config["benefit_bound"] = bound
        _check_benefit_costs(report)
    return policy


def _validate_accuracy(value: Any, name: str = "remote_accuracy") -> None:
    accuracy = float(value)
    if not 0.0 <= accuracy <= 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {accuracy}")


def _validate_accuracy_payload(parsed: Any) -> None:
    """Повторяет контракт ``load_remote_accuracy``: число или JSON с ключами."""
    if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
        _validate_accuracy(parsed)
        return
    if not isinstance(parsed, dict):
        raise TypeError(f"cannot parse remote accuracy from {parsed!r}")
    per_question_key = (
        "per_question_lower" if "per_question_lower" in parsed else "per_question"
    )
    accuracy_key = "accuracy_lower" if "accuracy_lower" in parsed else "accuracy"
    if per_question_key in parsed:
        for name, value in parsed[per_question_key].items():
            _validate_accuracy(value, f"remote_accuracy[{name}]")
        return
    if accuracy_key not in parsed:
        raise ValueError("remote accuracy json needs 'accuracy' or 'per_question'")
    _validate_accuracy(parsed[accuracy_key])


def _check_remote_accuracy(report: ServeReport, value: str) -> None:
    """Повторяет контракт load_remote_accuracy: число, JSON или файл."""
    text = value.strip()
    try:
        parsed: Any = float(text)
    except ValueError:
        path = Path(text).expanduser()
        try:
            raw = path.read_text(encoding="utf-8") if path.is_file() else text
            parsed = json.loads(raw)
        except (OSError, ValueError) as exc:
            report.errors.append(
                "DECISION_CASCADE_REMOTE_ACCURACY must be a number, JSON or "
                f"an existing file with JSON: {exc}"
            )
            return
    try:
        _validate_accuracy_payload(parsed)
    except (TypeError, ValueError) as exc:
        report.errors.append(f"DECISION_CASCADE_REMOTE_ACCURACY: {exc}")
        return
    report.config["remote_accuracy"] = "<configured>"


def _check_benefit_costs(report: ServeReport) -> None:
    """Числа benefit-каскада падают на старте, если это не числа/вне диапазона."""
    checks = (
        ("DECISION_CASCADE_ESCALATION_COST", 0.05, 0.0, True, None),
        ("DECISION_CASCADE_ERROR_COST", 1.0, 0.0, True, None),
        ("DECISION_CASCADE_FEEDBACK_SHRINKAGE", 50.0, 0.0, False, None),
        ("DECISION_CASCADE_EXPLORE", 0.0, 0.0, True, 1.0),
    )
    values: dict[str, float] = {}
    for name, default, minimum, inclusive, maximum in checks:
        raw = _raw(name)
        try:
            value = default if raw is None else _number(name, raw)
        except ValueError as exc:
            report.errors.append(str(exc))
            continue
        values[name] = value
        if minimum is not None:
            if inclusive and value < minimum:
                report.errors.append(f"{name} must be >= {minimum}, got {value}")
            elif not inclusive and value <= minimum:
                report.errors.append(f"{name} must be > {minimum}, got {value}")
        if maximum is not None and value > maximum:
            report.errors.append(f"{name} must be <= {maximum}, got {value}")

    explore = values.get("DECISION_CASCADE_EXPLORE")
    if explore is not None and explore > 0.0:
        from src.backends.benefit import MIN_UNBIASED_EXPLORE

        if explore < MIN_UNBIASED_EXPLORE:
            report.warnings.append(
                f"DECISION_CASCADE_EXPLORE={explore:g} is below "
                f"{MIN_UNBIASED_EXPLORE:g}: the IPS weight cap biases q "
                f"systematically; recommended >= {MIN_UNBIASED_EXPLORE:g}"
            )

    raw_seed = _raw("DECISION_CASCADE_EXPLORE_SEED")
    if raw_seed not in (None, ""):
        try:
            int(raw_seed)
        except ValueError:
            report.errors.append(
                f"DECISION_CASCADE_EXPLORE_SEED must be an integer, got {raw_seed!r}"
            )


def _max_length() -> int | None:
    raw = _raw("DECISION_MAX_LENGTH")
    if raw is None:
        return 256
    value = raw.strip().lower()
    if value in {"", "none", "0"}:
        return None
    try:
        length = int(value)
    except ValueError as exc:
        raise ValueError(
            f"DECISION_MAX_LENGTH must be an integer or none, got {raw!r}"
        ) from exc
    if length < 1:
        raise ValueError(
            f"DECISION_MAX_LENGTH must be positive or none, got {raw!r}"
        )
    return length


def _check_device(report: ServeReport) -> None:
    """Проверяет устройство и dtype, не загружая веса."""
    from src.device import check_dtype_device, resolve_device, resolve_dtype

    spec = _raw("DECISION_DEVICE")
    dtype_spec = _raw("DECISION_DTYPE")
    try:
        device = resolve_device(spec)
        dtype = resolve_dtype(dtype_spec)
        check_dtype_device(dtype, device)
    except (RuntimeError, ValueError) as exc:
        report.errors.append(str(exc))
        return
    report.config["device"] = device
    report.config["dtype"] = str(dtype).removeprefix("torch.")


def _check_checkpoints(report: ServeReport) -> None:
    pack_repo = _env("DECISION_PACK_REPO")
    checkpoint = _env("DECISION_CHECKPOINT_DIR")
    if pack_repo and checkpoint:
        report.errors.append(
            "set either DECISION_PACK_REPO or DECISION_CHECKPOINT_DIR, not both"
        )
        return
    if pack_repo:
        report.config["pack_repo"] = pack_repo
        report.config["packs"] = None
        report.warnings.append(
            f"DECISION_PACK_REPO={pack_repo!r} is not resolved by the preflight; "
            "startup will download or verify the cache"
        )
        return

    path = Path(checkpoint or DEFAULT_CHECKPOINT_DIR)
    report.config["checkpoint_dir"] = str(path)
    if not path.exists():
        report.warnings.append(
            f"checkpoint dir {path} does not exist; the service starts untrained"
        )
        report.config["packs"] = []
        return
    if not path.is_dir():
        report.errors.append(f"checkpoint dir {path} is not a directory")
        return
    try:
        children = list(path.iterdir())
    except OSError as exc:
        report.errors.append(f"checkpoint dir {path} is not readable: {exc}")
        return
    packs = sorted(
        child.name
        for child in children
        if child.is_dir() and (child / "metadata.json").exists()
    )
    report.config["packs"] = packs
    if not packs:
        report.warnings.append(
            f"no packs with metadata.json in {path}; the service starts untrained"
        )


def _check_vision(report: ServeReport, vision_id: str) -> None:
    if not vision_id:
        return
    from src.media.video import FfmpegUnavailableError, ffmpeg_status, require_ffmpeg

    media_root = _env("DECISION_MEDIA_ROOT")
    if not media_root:
        report.errors.append(
            "DECISION_MEDIA_ROOT is required when DECISION_VISION_MODEL_ID is set"
        )
        return
    path = Path(media_root)
    report.config["media_root"] = str(path)
    if not path.exists():
        report.warnings.append(f"media root {path} does not exist")
    elif not path.is_dir():
        report.errors.append(f"media root {path} is not a directory")

    dims = (
        ("DECISION_VISION_DIM", 512, 8192),
        ("DECISION_MEDIA_MAX_BYTES", 10_000_000, 100_000_000),
        ("DECISION_MEDIA_MAX_PIXELS", 40_000_000, 1_000_000_000),
    )
    for name, default, hi in dims:
        try:
            report.config[name.lower()] = _positive_int(
                name, _raw(name), default, hi=hi
            )
        except ValueError as exc:
            report.errors.append(str(exc))

    mode = (_env("DECISION_VIDEO") or "auto").strip().lower()
    if mode in {"off", "0", "false", "no"}:
        report.config["video"] = False
        return
    if mode in {"on", "1", "true", "yes", "require"}:
        try:
            report.config["ffmpeg"] = require_ffmpeg()
            report.config["video"] = True
        except FfmpegUnavailableError as exc:
            report.errors.append(str(exc))
        return
    if mode not in {"auto", ""}:
        report.errors.append(
            "DECISION_VIDEO must be one of auto, on, off"
        )
        return
    status = ffmpeg_status()
    report.config["ffmpeg"] = status
    report.config["video"] = status is not None
    if status is None:
        report.warnings.append(
            "video disabled: ffmpeg/ffprobe not found; install ffmpeg or set "
            "DECISION_VIDEO=off explicitly"
        )


def _check_cascade_artifacts(report: ServeReport, policy: str) -> None:
    checkpoint = Path(_env("DECISION_CHECKPOINT_DIR") or DEFAULT_CHECKPOINT_DIR)
    risk_path = Path(
        _env("DECISION_RISK_MODEL_PATH") or checkpoint / "risk.json"
    )
    raw_risk_budget = _raw("DECISION_CASCADE_RISK_BUDGET")
    # Приоритет как в create_cascade_backend: benefit > conformal > risk.
    risk_policy = policy not in {"benefit", "conformal"}
    if risk_policy and raw_risk_budget is not None:
        try:
            risk_budget = _number(
                "DECISION_CASCADE_RISK_BUDGET", raw_risk_budget
            )
        except ValueError as exc:
            report.errors.append(str(exc))
        else:
            if not 0.0 <= risk_budget <= 1.0:
                report.errors.append(
                    "DECISION_CASCADE_RISK_BUDGET must be between 0 and 1, "
                    f"got {risk_budget}"
                )
    needs_risk = policy == "conformal" or (
        risk_policy and raw_risk_budget is not None
    )
    if needs_risk and not risk_path.exists():
        reason = (
            "DECISION_CASCADE_POLICY=conformal"
            if policy == "conformal"
            else "DECISION_CASCADE_RISK_BUDGET"
        )
        report.errors.append(
            f"{reason} requires a fitted risk model at {risk_path} "
            "(set DECISION_RISK_MODEL_PATH or train it via python -m eval.risk.run)"
        )
    if risk_policy and raw_risk_budget is not None:
        _check_risk_options(report)
    if policy == "conformal":
        certificate = Path(
            _env("DECISION_CONFORMAL_PATH") or checkpoint / "conformal.json"
        )
        if not certificate.exists():
            report.errors.append(
                "DECISION_CASCADE_POLICY=conformal requires a certificate at "
                f"{certificate} (set DECISION_CONFORMAL_PATH or fit it via "
                "python -m eval.conformal.run)"
            )


def _check_risk_options(report: ServeReport) -> None:
    raw_delta = _raw("DECISION_RISK_GATE_DELTA")
    if raw_delta is not None:
        try:
            _number("DECISION_RISK_GATE_DELTA", raw_delta)
        except ValueError as exc:
            report.errors.append(str(exc))
    raw_few_shot = _raw("DECISION_RISK_FEW_SHOT_N")
    if raw_few_shot not in (None, ""):
        try:
            int(raw_few_shot)
        except ValueError:
            report.errors.append(
                "DECISION_RISK_FEW_SHOT_N must be an integer, "
                f"got {raw_few_shot!r}"
            )


def _check_logging(report: ServeReport) -> None:
    from api.server.observability import log_format, log_level

    try:
        fmt = log_format()
        log_level()
    except (RuntimeError, ValueError) as exc:
        report.errors.append(str(exc))
        return
    report.config["log_format"] = fmt
    report.config["log_level"] = os.environ.get(
        "DECISION_LOG_LEVEL", "INFO"
    ).strip().upper() or "INFO"


def _check_feedback_path(report: ServeReport) -> None:
    raw_backend = _raw("DECISION_FEEDBACK_BACKEND")
    backend = "jsonl" if raw_backend is None else raw_backend.strip().lower()
    if backend not in FEEDBACK_BACKENDS:
        report.errors.append(
            f"DECISION_FEEDBACK_BACKEND must be one of {FEEDBACK_BACKENDS}, "
            f"got {backend!r}"
        )
    report.config["feedback_backend"] = backend
    value = _env("DECISION_FEEDBACK_PATH")
    if not value:
        report.config["feedback_path"] = None
        return
    report.config["feedback_path"] = value
    path = Path(value).expanduser()
    if path.exists() and path.is_dir():
        report.errors.append(f"feedback path {path} is a directory, expected a file")
        return
    parent = path.parent
    if parent.exists() and not parent.is_dir():
        report.errors.append(f"feedback path parent {parent} is not a directory")


def _format_serve_report(report: ServeReport) -> str:
    cfg = report.config
    lines = [
        "decision serve (dry-run)",
        f"  listen: {cfg['host']}:{cfg['port']}",
        f"  backend: {cfg['backend']}",
    ]
    source = cfg["model_source"]
    if source == "hash":
        lines.append(f"  model: hash (dim={cfg['feature_dim']})")
    elif source == "vision-only":
        lines.append(f"  model: vision-only {cfg['vision_model_id']}")
    elif source == "remote":
        lines.append(f"  model: external {cfg.get('backend_url', '?')}")
    else:
        lines.extend(
            [
                f"  model: {cfg['model_id']}",
                (
                    f"  encoder: {cfg['encoder_kind']} "
                    f"dim={cfg.get('feature_dim', '?')} "
                    f"device={cfg.get('device', '?')} "
                    f"dtype={cfg.get('dtype', '?')} "
                    f"max_length={cfg.get('max_length', '?')} "
                    f"batch={cfg.get('encode_batch', '?')}"
                ),
            ]
        )
    if cfg.get("vision_model_id") and source != "vision-only":
        lines.append(f"  vision: {cfg['vision_model_id']}")
    if cfg.get("fallback_url"):
        lines.append(f"  fallback: {cfg['fallback_url']}")
    if cfg.get("cascade_threshold") is not None:
        lines.append(f"  cascade threshold: {cfg['cascade_threshold']}")
    if "pack_repo" in cfg:
        lines.append(f"  packs: {cfg['pack_repo']} (not resolved in dry-run)")
    elif "checkpoint_dir" in cfg:
        state = "missing" if not Path(cfg["checkpoint_dir"]).exists() else "ok"
        lines.append(f"  checkpoint: {cfg['checkpoint_dir']} ({state})")
    lines.append(
        f"  logs: {cfg.get('log_format', 'invalid')} "
        f"{cfg.get('log_level', '?')}"
    )
    if cfg.get("cascade_policy"):
        lines.append(f"  cascade policy: {cfg['cascade_policy']}")
    return "\n".join(lines)


def _serve_payload(report: ServeReport) -> dict[str, Any]:
    return {
        "command": "serve",
        "dry_run": True,
        "ok": report.ok,
        "config": report.config,
        "warnings": report.warnings,
        "errors": report.errors,
    }


def _cmd_serve(args: argparse.Namespace) -> int:
    report = _check_serve(args.host, args.port)
    if args.dry_run:
        if args.json:
            print(_json_dumps(_serve_payload(report)))
        else:
            print(_terminal_safe_multiline(_format_serve_report(report)))
            for warning in report.warnings:
                print(f"warning: {_terminal_safe(warning)}", file=sys.stderr)
            for error in report.errors:
                print(f"error: {_terminal_safe(error)}", file=sys.stderr)
        return EXIT_OK if report.ok else EXIT_USAGE

    for warning in report.warnings:
        print(f"warning: {_terminal_safe(warning)}", file=sys.stderr)
    if report.errors:
        for error in report.errors:
            print(f"error: {_terminal_safe(error)}", file=sys.stderr)
        return EXIT_USAGE

    import uvicorn

    options: dict[str, Any] = {
        "host": args.host,
        "port": args.port,
        "reload": args.reload,
    }
    if args.log_level:
        options["log_level"] = args.log_level
    uvicorn.run("api.server.main:app", **options)
    return EXIT_OK


def _cmd_mcp(args: argparse.Namespace) -> int:
    from api.mcp_server import main as mcp_main

    argv: list[str] = []
    if args.stdio:
        argv.append("--stdio")
    if args.http:
        argv.append("--http")
    if args.host:
        argv.extend(["--host", args.host])
    if args.port:
        argv.extend(["--port", str(args.port)])
    return mcp_main(argv)


def _cmd_doctor(args: argparse.Namespace) -> int:
    from api.doctor import format_report, run_doctor

    report = _check_serve(args.host, args.port)
    doctor = run_doctor(
        host=args.host,
        port=args.port,
        config_errors=report.errors,
        config_warnings=report.warnings,
        config=report.config,
    )
    if args.json:
        print(_json_dumps(doctor.payload()))
    else:
        print(format_report(doctor))
    return EXIT_OK if doctor.ok else EXIT_USAGE


def _pack_entry_payload(entry: Any) -> dict[str, Any]:
    return {
        "repo": entry.repo,
        "revision": entry.revision,
        "packs": list(entry.packs),
        "path": str(entry.path),
        "current": entry.current,
        "signed": getattr(entry, "signed", False),
        "signing_key": getattr(entry, "signing_key", None),
    }


def _cmd_pack_init(args: argparse.Namespace) -> int:
    from training.recipe.pack_init import build_pack

    command = "pack init"

    def fail(message: str) -> int:
        if args.json:
            print(
                _json_dumps(
                    {"command": command, "ok": False, "error": message},
                )
            )
        else:
            print(f"error: {_terminal_safe(message)}", file=sys.stderr)
        return EXIT_USAGE

    options = (
        tuple(part.strip() for part in args.options.split(",") if part.strip())
        if args.options
        else None
    )
    levels = (
        tuple(part.strip() for part in args.levels.split(",") if part.strip())
        if args.levels
        else None
    )
    try:
        report = build_pack(
            args.source,
            args.out,
            question=args.question,
            kind=args.type,
            instructions=args.instructions,
            options=options,
            levels=levels,
            encoder_name=args.encoder,
            dim=args.dim,
            steps=args.steps,
            lr=args.lr,
            holdout=args.holdout,
            min_new_gain=args.min_new_gain,
            seed=args.seed,
            dry_run=args.dry_run,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        return fail(str(exc))

    payload = {"command": command, "ok": report["gate"]["accepted"], **report}
    if args.json:
        print(_json_dumps(payload))
    else:
        status = "accepted" if report["gate"]["accepted"] else "rejected"
        print(
            f"pack init {status}: {_terminal_safe(report['question'])} "
            f"acc {report['before']['accuracy']:.4f} -> "
            f"{report['after']['accuracy']:.4f}"
        )
        applied = (report["temperature"] or {}).get("applied") or {}
        if any(value != 1.0 for value in applied.values()):
            print(
                "  temperature: "
                + ", ".join(
                    f"{_terminal_safe(name)}={value:.3f}"
                    for name, value in applied.items()
                )
            )
        elif applied:
            print("  temperature: 1.0 (калибровка не изменила вероятности)")
        for reason in report["gate"]["reasons"]:
            print(f"  reject: {reason}", file=sys.stderr)
        if report["written"]:
            print(f"  out: {_terminal_safe(report['out'])}")
        elif args.dry_run:
            print("  dry-run: пак не записан")
    return EXIT_OK if report["gate"]["accepted"] else EXIT_USAGE


def _cmd_pack(args: argparse.Namespace) -> int:
    from src import packs_hub

    action = args.pack_action
    command = f"pack {action}"
    root = Path(args.cache).expanduser() if args.cache else None
    try:
        if action == "list":
            entries = packs_hub.list_cached(root=root)
            payload: dict[str, Any] = {
                "command": command,
                "ok": True,
                "packs": [_pack_entry_payload(entry) for entry in entries],
            }
        else:
            value = args.source
            if action == "install":
                entry = packs_hub.install(value, root=root)
            elif action == "verify":
                entry = packs_hub.verify(value, root=root)
            elif action == "update":
                entry = packs_hub.update(value, root=root)
            elif action == "rollback":
                entry = packs_hub.rollback(value, root=root)
            else:  # pragma: no cover - argparse не пропустит другое действие
                raise ValueError(f"неизвестное действие pack: {action}")
            payload = {
                "command": command,
                "ok": True,
                "pack": _pack_entry_payload(entry),
            }
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        if args.json:
            print(
                _json_dumps(
                    {"command": command, "ok": False, "error": str(exc)},
                )
            )
        else:
            print(f"error: {_terminal_safe(exc)}", file=sys.stderr)
        return EXIT_USAGE

    if args.json:
        print(_json_dumps(payload))
        return EXIT_OK

    if action == "list":
        if not payload["packs"]:
            print(
                "паков в кэше нет; установите: "
                "decision pack install owner/name@v1"
            )
        for entry in payload["packs"]:
            mark = "*" if entry["current"] else " "
            names = ", ".join(
                _terminal_safe(name) for name in entry["packs"]
            ) or "?"
            print(
                f"{mark} {_terminal_safe(entry['repo'])}@"
                f"{_terminal_safe(entry['revision'])}  "
                f"[{names}]  {_terminal_safe(entry['path'])}"
            )
        return EXIT_OK

    pack = payload["pack"]
    name = _terminal_safe(f"{pack['repo']}@{pack['revision']}")
    if action == "verify":
        if pack["signed"]:
            signature = f"подпись ok ({pack['signing_key']})"
        else:
            signature = "без подписи"
        print(
            f"ok {name}: sha256 сходятся, паков {len(pack['packs'])}, {signature}"
        )
    elif action == "update":
        print(f"updated {name}: {_terminal_safe(pack['path'])}")
    elif action == "rollback":
        print(f"rollback → {name}")
        print(f"DECISION_PACK_REPO={name}")
    else:
        print(f"installed {name}: {_terminal_safe(pack['path'])}")
    return EXIT_OK


def _cmd_feedback(args: argparse.Namespace) -> int:
    from src import feedback_store

    command = f"feedback {args.feedback_action}"
    path = args.path or os.environ.get("DECISION_FEEDBACK_PATH")
    if not path:
        message = (
            "DECISION_FEEDBACK_PATH не задан и --path не указан; "
            "журнал обратной связи отключён"
        )
        if args.json:
            print(
                _json_dumps(
                    {"command": command, "ok": False, "error": message},
                )
            )
        else:
            print(f"error: {_terminal_safe(message)}", file=sys.stderr)
        return EXIT_USAGE

    backend = args.backend
    if backend is None:
        raw = os.environ.get("DECISION_FEEDBACK_BACKEND")
        backend = "jsonl" if raw is None else raw.strip().lower()
    if backend not in feedback_store.BACKENDS:
        message = (
            f"DECISION_FEEDBACK_BACKEND must be one of "
            f"{feedback_store.BACKENDS}, got {backend!r}"
        )
        if args.json:
            print(
                _json_dumps(
                    {"command": command, "ok": False, "error": message},
                )
            )
        else:
            print(f"error: {_terminal_safe(message)}", file=sys.stderr)
        return EXIT_USAGE

    store_class = (
        feedback_store.SQLiteFeedbackStore
        if backend == "sqlite"
        else feedback_store.FeedbackStore
    )
    path_obj = Path(path).expanduser()
    try:
        if backend == "sqlite":
            if not path_obj.is_file():
                raise RuntimeError(f"журнала обратной связи нет: {path_obj}")
            summary = store_class(path_obj, read_only=True).stats()
        else:
            summary = store_class(path_obj).stats()
    except (RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
        if args.json:
            print(
                _json_dumps(
                    {"command": command, "ok": False, "error": str(exc)},
                )
            )
        else:
            print(f"error: {_terminal_safe(exc)}", file=sys.stderr)
        return EXIT_USAGE

    payload = {
        "command": command,
        "ok": True,
        "path": str(path),
        "backend": backend,
        "total": summary["total"],
        "kinds": summary["kinds"],
    }
    if args.json:
        print(_json_dumps(payload))
        return EXIT_OK
    kinds = ", ".join(f"{name}={count}" for name, count in payload["kinds"].items())
    suffix = f" ({kinds})" if kinds else ""
    print(
        f"feedback: {summary['total']} {_events_word(summary['total'])}{suffix} "
        f"в {backend} {path}"
    )
    return EXIT_OK


def _events_word(count: int) -> str:
    """Русское согласование для сводки журнала."""
    if count % 10 == 1 and count % 100 != 11:
        return "событие"
    if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
        return "события"
    return "событий"


def _cmd_batch(args: argparse.Namespace) -> int:
    from api import batch as batch_mod

    def fail(message: str) -> int:
        if args.json:
            print(
                _json_dumps(
                    {"command": "batch", "ok": False, "error": message},
                )
            )
        else:
            print(f"error: {_terminal_safe(message)}", file=sys.stderr)
        return EXIT_USAGE

    if args.timeout <= 0:
        return fail("--timeout должен быть > 0")
    try:
        import httpx
    except ImportError as exc:
        return fail(f"для decision batch нужен httpx: {exc}")
    try:
        shared = (
            batch_mod.read_shared_questions(args.questions)
            if args.questions
            else None
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return fail(f"не удалось прочитать --questions: {exc}")

    def _http_error(response: Any) -> str:
        """Только код/сообщение сервера: тело может эхом содержать state."""
        detail = ""
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                detail = str(error.get("code") or error.get("message") or "")
            if not detail and isinstance(body.get("detail"), list) and body["detail"]:
                first = body["detail"][0]
                if isinstance(first, dict):
                    detail = str(first.get("msg") or "")
        return detail or "ошибка сервера"

    def decide(row: dict[str, Any]) -> Any:
        resp = client.post(
            "/decisions",
            json={"state": row["state"], "questions": row["questions"]},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {_http_error(resp)}")
        return resp.json()

    def progress(stats: Any) -> None:
        print(
            f"progress: processed={stats.processed} "
            f"skipped={stats.skipped} failed={stats.failed}",
            file=sys.stderr,
        )

    try:
        client = httpx.Client(base_url=args.base_url, timeout=args.timeout)
    except (ValueError, TypeError):
        return fail(
            f"некорректный --base-url: {_redact_url(args.base_url)}"
        )

    with client:
        try:
            client.get("/health")
        except httpx.HTTPError:
            # URL может содержать userinfo/токен: в сообщение идёт только
            # отредактированный адрес, без текста исключения.
            return fail(
                f"сервис {_redact_url(args.base_url)} недоступен"
            )
        try:
            stats = batch_mod.run_batch(
                args.input,
                args.output,
                decide,
                shared_questions=shared,
                shard=args.shard,
                resume=args.resume,
                progress=progress,
                progress_every=args.progress_every,
            )
        except (OSError, ValueError) as exc:
            return fail(str(exc))

    payload = {
        "command": "batch",
        "ok": stats.ok,
        "input": args.input,
        "output": args.output,
        **stats.payload(),
    }
    if args.json:
        print(_json_dumps(payload))
    else:
        print(
            f"batch: processed={stats.processed} skipped={stats.skipped} "
            f"failed={stats.failed} -> {_terminal_safe(args.output)}"
        )
        for error in stats.errors:
            print(f"error: {_terminal_safe(error)}", file=sys.stderr)
        if stats.failed > len(stats.errors):
            print(
                f"error: ещё {stats.failed - len(stats.errors)} ошибок "
                "не показано",
                file=sys.stderr,
            )
    return EXIT_OK if stats.ok else EXIT_USAGE


def _shard(value: str) -> tuple[int, int]:
    from api.batch import parse_shard

    try:
        return parse_shard(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _run_suite(command: str, module_name: str, argv: list[str]) -> int:
    """Запускает ``main(argv)`` существующего прогона, не дублируя его CLI."""
    import importlib

    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        print(f"error: {command}: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        result = module.main(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else EXIT_USAGE
    except (OSError, ValueError) as exc:
        print(f"error: {command}: {exc}", file=sys.stderr)
        return EXIT_USAGE
    return result if isinstance(result, int) else EXIT_OK


def _cmd_eval(args: argparse.Namespace) -> int:
    return _run_suite(
        f"eval {args.suite}", EVAL_SUITES[args.suite], list(args.args)
    )


def _cmd_train(args: argparse.Namespace) -> int:
    return _run_suite(
        f"train {args.suite}", TRAIN_SUITES[args.suite], list(args.args)
    )


def _port(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"порт должен быть числом: {value!r}") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"порт вне диапазона 1..65535: {port}")
    return port


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="decision",
        description="decision-cascade: сервис решений, диагностика и паки.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="команда")

    serve = subparsers.add_parser("serve", help="запустить HTTP API")
    serve.add_argument("--host", default=DEFAULT_HOST, help="адрес (127.0.0.1)")
    serve.add_argument(
        "--port", type=_port, default=DEFAULT_PORT, help="порт (8000)"
    )
    serve.add_argument(
        "--reload",
        action="store_true",
        help="перезапуск при изменении кода (только для разработки)",
    )
    serve.add_argument(
        "--log-level",
        choices=LOG_LEVELS,
        default=None,
        help="уровень логов uvicorn",
    )
    serve.add_argument(
        "--dry-run",
        action="store_true",
        help="проверить конфигурацию и выйти, не загружая модель",
    )
    serve.add_argument(
        "--json", action="store_true", help="машинный вывод для --dry-run"
    )
    serve.set_defaults(func=_cmd_serve)

    mcp = subparsers.add_parser("mcp", help="MCP-сервер для агентов")
    transport = mcp.add_mutually_exclusive_group()
    transport.add_argument("--stdio", action="store_true", help="stdio-транспорт")
    transport.add_argument("--http", action="store_true", help="HTTP-транспорт")
    mcp.add_argument("--host", default=None, help="HTTP host (loopback)")
    mcp.add_argument("--port", type=_port, default=None, help="HTTP port")
    mcp.set_defaults(func=_cmd_mcp)

    doctor = subparsers.add_parser(
        "doctor", help="проверить Python, device, энкодер, паки и права"
    )
    doctor.add_argument("--host", default=DEFAULT_HOST, help="адрес для проверки порта")
    doctor.add_argument(
        "--port", type=_port, default=DEFAULT_PORT, help="порт для проверки (8000)"
    )
    doctor.add_argument("--json", action="store_true", help="машинный вывод")
    doctor.set_defaults(func=_cmd_doctor)

    evaluation = subparsers.add_parser("eval", help="бенчмарки и калибровка")
    evaluation.add_argument("args", nargs="*", help="аргументы будущих прогонов")
    evaluation.add_argument("--json", action="store_true", help="машинный вывод")
    evaluation.add_argument(
        "suite", choices=sorted(EVAL_SUITES), help="какой прогон запустить"
    )
    evaluation.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="аргументы выбранного прогона (см. --help у suite)",
    )
    evaluation.set_defaults(func=_cmd_eval)

    train = subparsers.add_parser("train", help="обучение голов и калибровка")
    train.add_argument(
        "suite", choices=sorted(TRAIN_SUITES), help="какой рецепт запустить"
    )
    train.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="аргументы выбранного рецепта (см. --help у suite)",
    )
    train.set_defaults(func=_cmd_train)

    pack = subparsers.add_parser(
        "pack", help="паки весов: list/install/verify/update/rollback"
    )
    pack_sub = pack.add_subparsers(
        dest="pack_action", required=True, metavar="действие"
    )
    for action, help_text in (
        ("list", "показать установленные ревизии паков"),
        ("install", "скачать, проверить и сделать текущей"),
        ("verify", "офлайн сверить sha256 и metadata"),
        ("update", "перекачать плавающую ветку main"),
        ("rollback", "переключить current на предыдущую ревизию"),
    ):
        entry = pack_sub.add_parser(action, help=help_text)
        if action != "list":
            entry.add_argument("source", help="owner/name[@revision]")
        entry.add_argument("--cache", default=None, help="каталог кэша паков")
        entry.add_argument("--json", action="store_true", help="машинный вывод")
        entry.set_defaults(func=_cmd_pack)

    init = pack_sub.add_parser(
        "init", help="собрать пак из 10–50 размеченных примеров"
    )
    init.add_argument("--from", dest="source", required=True, help="JSONL с метками")
    init.add_argument("--question", required=True, help="имя вопроса")
    init.add_argument("--out", required=True, help="каталог нового пака")
    init.add_argument(
        "--type", choices=("noul", "choice", "score"), default="noul"
    )
    init.add_argument("--instructions", default=None, help="текст вопроса")
    init.add_argument("--options", default=None, help="choice: варианты через запятую")
    init.add_argument("--levels", default=None, help="score: уровни через запятую")
    init.add_argument("--encoder", default="hash", help="hash или model_id")
    init.add_argument("--dim", type=int, default=64, help="размерность признаков")
    init.add_argument("--steps", type=int, default=200, help="шаги обучения (>=1)")
    init.add_argument("--lr", type=float, default=0.1, help="learning rate")
    init.add_argument(
        "--holdout", type=float, default=0.3, help="доля отложенных примеров"
    )
    init.add_argument(
        "--min-new-gain",
        type=float,
        default=0.0,
        help="минимальный прирост точности на holdout для принятия",
    )
    init.add_argument("--seed", type=int, default=0)
    init.add_argument(
        "--dry-run", action="store_true", help="посчитать, но не писать пак"
    )
    init.add_argument("--json", action="store_true", help="машинный вывод")
    init.set_defaults(func=_cmd_pack_init)

    feedback = subparsers.add_parser("feedback", help="журнал обратной связи")
    feedback_sub = feedback.add_subparsers(
        dest="feedback_action", required=True, metavar="действие"
    )
    stats = feedback_sub.add_parser("stats", help="сводка по фидбэку")
    stats.add_argument("--path", default=None, help="файл журнала")
    stats.add_argument(
        "--backend", choices=FEEDBACK_BACKENDS, default=None, help="jsonl или sqlite"
    )
    stats.add_argument("--json", action="store_true", help="машинный вывод")
    stats.set_defaults(func=_cmd_feedback)

    batch = subparsers.add_parser("batch", help="пакетные прогоны с resume")
    batch.add_argument("--in", dest="input", required=True, help="входной JSONL")
    batch.add_argument("--out", dest="output", required=True, help="выходной JSONL")
    batch.add_argument(
        "--shard",
        type=_shard,
        default=None,
        help="доля I/N (0-based), например 0/4",
    )
    batch.add_argument(
        "--resume", action="store_true", help="пропустить id из готового выхода"
    )
    batch.add_argument(
        "--questions", default=None, help="общий JSON с вопросами"
    )
    batch.add_argument(
        "--base-url", default="http://127.0.0.1:8000", help="адрес сервиса"
    )
    batch.add_argument("--timeout", type=float, default=60.0, help="таймаут, сек")
    batch.add_argument(
        "--progress-every", type=int, default=100, help="прогресс каждые N строк"
    )
    batch.add_argument("--json", action="store_true", help="машинный вывод")
    batch.set_defaults(func=_cmd_batch)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_OK
    try:
        return args.func(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {_terminal_safe(exc)}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover - запуск как модуля
    raise SystemExit(main())
