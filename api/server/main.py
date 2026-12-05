"""decision-cascade API.

Принимает state + вопросы, возвращает типизированные решения
с калиброванными вероятностями и schema_version.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from api.server import metrics
from api.server.decision_log import DecisionLog
from api.server.deprecation import deprecation_for, validate_registry, warn_once
from api.server.jobs import (
    DEFAULT_MAX_PAIRS,
    DEFAULT_MAX_STATES,
    JobManager,
    JobQueueFull,
)
from api.server.limits import (
    ABSTAIN_CONFIDENCE,
    MAX_BODY_BYTES,
    MAX_MEDIA_ITEMS,
    MAX_OPTIONS,
    MAX_QUESTIONS,
    BodySizeLimitMiddleware,
    InstructionText,
    ShortText,
    StateText,
    parse_dim,
)
from api.server.observability import (
    REQUEST_ID_HEADER,
    access_record,
    bind_request_id,
    configure_logging,
    new_request_id,
    reset_request_id,
)
from api.server.policy import Policy, PolicyError, validate_policy
from api.server.service import (
    DEFAULT_CHECKPOINT_DIR,
    UNTRAINED_POLICIES,
    VIDEO_MODALITY,
    DecisionService,
)
from api.server.stats import (
    DEFAULT_DRIFT_ECE,
    DEFAULT_DRIFT_MIN_EXAMPLES,
    Stats,
    drift_report,
)
from api.server.systemone import (
    MediaKwargs,
    SystemOneRequest,
    SystemOneResponse,
    result_to_answer_model,
    systemone_to_specs,
)
from api.server.usage import strip_server_usage
from src import __version__, tracing
from src.backends.base import (
    Backend,
    backend_readiness,
    missing_modalities,
    requested_modalities,
)
from src.backends.cascade import CascadeBackend
from src.backends.http import (
    DEFAULT_RETRIES,
    DEFAULT_TIMEOUT,
    HttpSystemOneBackend,
    parse_modalities,
)
from src.backends.local import LocalHeadsBackend
from src.backends.protocol import answer_to_result
from src.device import check_dtype_device, resolve_device, resolve_dtype
from src.encoder.vision import VisionEncoder
from src.errors import (
    FeedbackLimitError,
    MediaValidationError,
    RemoteBackendError,
    UntrainedDecisionError,
)
from src.heads_index import SharedHeadsIndex
from src.pricing import PriceTable, load_price_table
from src.sampler.questions import ChoiceSpec, NoulSpec, QuestionSpec, ScoreSpec
from src.schemas import SCHEMA_VERSION, DecisionResult

logger = logging.getLogger("decision.cascade")
access_logger = logging.getLogger("decision.access")

# JSON-логи включаются окружением; по умолчанию поведение не меняется.
configure_logging()


VIDEO_MODES = ("auto", "on", "off")


def _ffmpeg_status() -> str | None:
    """Версия локального ffmpeg для ``/info``; None — не найден."""
    from src.media.video import ffmpeg_status

    return ffmpeg_status()


def resolve_video_mode() -> bool:
    """Разбирает ``DECISION_VIDEO``: ``auto`` (по ffmpeg), ``on`` (требовать), ``off``.

    ``auto`` объявляет видео только при найденном ffmpeg, но предупреждает в лог.
    ``on`` требует ffmpeg на старте; ``off`` оставляет только изображения.
    """
    from src.media.video import ffmpeg_status, require_ffmpeg

    raw = os.environ.get("DECISION_VIDEO", "auto").strip().lower()
    if raw in {"off", "0", "false", "no"}:
        return False
    if raw in {"on", "1", "true", "yes", "require"}:
        require_ffmpeg()
        return True
    if raw not in {"auto", ""}:
        raise RuntimeError(
            f"DECISION_VIDEO must be one of {VIDEO_MODES}, got {raw!r}"
        )
    status = ffmpeg_status()
    if status is None:
        logger.warning(
            "video disabled: ffmpeg/ffprobe not found; "
            "install ffmpeg or set DECISION_VIDEO=off explicitly"
        )
        return False
    return True


def create_vision_encoder() -> VisionEncoder | None:
    """Vision-энкодер по окружению: DECISION_VISION_MODEL_ID включает CLIP."""
    model_id = os.environ.get("DECISION_VISION_MODEL_ID")
    if not model_id:
        return None
    from src.encoder.vision import ClipVisionEncoder
    from src.media.video import FfmpegFrameDecoder

    media_root = os.environ.get("DECISION_MEDIA_ROOT")
    if not media_root:
        raise RuntimeError(
            "DECISION_MEDIA_ROOT is required when DECISION_VISION_MODEL_ID is set"
        )
    max_bytes = parse_dim(
        "DECISION_MEDIA_MAX_BYTES",
        os.environ.get("DECISION_MEDIA_MAX_BYTES"),
        default=10_000_000,
        lo=1,
        hi=100_000_000,
    )
    max_pixels = parse_dim(
        "DECISION_MEDIA_MAX_PIXELS",
        os.environ.get("DECISION_MEDIA_MAX_PIXELS"),
        default=40_000_000,
        lo=1,
        hi=1_000_000_000,
    )
    video = resolve_video_mode()
    encoder = ClipVisionEncoder(
        model_id=model_id,
        dim=parse_dim(
            "DECISION_VISION_DIM",
            os.environ.get("DECISION_VISION_DIM"),
            default=512,
            lo=1,
            hi=8192,
        ),
        device=resolve_device(os.environ.get("DECISION_DEVICE")),
        media_root=Path(media_root),
        max_bytes=max_bytes,
        max_pixels=max_pixels,
        video=video,
        video_decoder=FfmpegFrameDecoder(
            max_seconds=parse_positive_float(
                "DECISION_VIDEO_MAX_SECONDS",
                os.environ.get("DECISION_VIDEO_MAX_SECONDS"),
                default=120.0,
            ),
            timeout=parse_positive_float(
                "DECISION_VIDEO_TIMEOUT",
                os.environ.get("DECISION_VIDEO_TIMEOUT"),
                default=10.0,
            ),
            max_bytes=max_bytes,
            max_pixels=max_pixels,
        ),
    )
    encoder.load()
    return encoder


def parse_max_length(raw: str) -> int | None:
    """Разбирает DECISION_MAX_LENGTH: положительный int или None (без обрезки)."""
    value = raw.strip().lower()
    if value in {"", "none", "0"}:
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise RuntimeError(
            f"DECISION_MAX_LENGTH must be a positive int or 'none', got {raw!r}"
        ) from exc
    return parsed if parsed >= 1 else None


def parse_positive_float(name: str, raw: str | None, *, default: float) -> float:
    """Разбирает положительное число из окружения (таймаут внешнего бэкенда)."""
    value = default if raw is None else raw
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{name} must be a positive number, got {value!r}") from exc
    if parsed <= 0:
        raise RuntimeError(f"{name} must be > 0, got {parsed}")
    return parsed


def parse_retries(raw: str | None, *, default: int) -> int:
    """Разбирает число retry внешнего бэкенда (0 — без повторов)."""
    value = default if raw is None else raw
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"DECISION_BACKEND_RETRIES must be a non-negative int, got {value!r}"
        ) from exc
    if parsed < 0:
        raise RuntimeError(
            f"DECISION_BACKEND_RETRIES must be >= 0, got {parsed}"
        )
    return parsed


def http_backend_options() -> dict[str, float | int]:
    """Таймаут и retry внешних вызовов из окружения (общие для http и cascade)."""
    return {
        "timeout": parse_positive_float(
            "DECISION_BACKEND_TIMEOUT",
            os.environ.get("DECISION_BACKEND_TIMEOUT"),
            default=DEFAULT_TIMEOUT,
        ),
        "retries": parse_retries(
            os.environ.get("DECISION_BACKEND_RETRIES"), default=DEFAULT_RETRIES
        ),
    }


def warmup_enabled() -> bool:
    """Прогрев чекпоинтов при старте; ``DECISION_WARMUP=0`` отключает его."""
    return os.environ.get("DECISION_WARMUP", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def warmup_service(service: DecisionService) -> DecisionService:
    """Прогревает головы, чтобы ``/ready`` отражал реальную готовность."""
    if not warmup_enabled():
        return service
    loaded = service.warmup()
    metrics.set_known_questions(service.known_questions)
    if loaded:
        logger.info(
            "warmup: loaded %d checkpoint(s) from %s",
            loaded,
            service.checkpoint_dir,
        )
    return service


def resolve_untrained_policy() -> str:
    """Разбирает ``DECISION_UNTRAINED``: ``allow``/``refuse``/``fallback``/``auto``.

    ``auto`` (по умолчанию) — строгий режим, если каталог чекпоинтов задан явно
    (``DECISION_CHECKPOINT_DIR``): тогда обученные головы ожидаются, и отдавать
    случайные нельзя. Без этой переменной это осознанный демо-режим — ``allow``.
    Решение не зависит от файловой системы, поэтому поведение воспроизводимо.
    """
    value = os.environ.get("DECISION_UNTRAINED", "auto").strip().lower()
    if value == "auto":
        return "refuse" if "DECISION_CHECKPOINT_DIR" in os.environ else "allow"
    if value not in UNTRAINED_POLICIES:
        raise RuntimeError(
            f"DECISION_UNTRAINED must be one of {(*UNTRAINED_POLICIES, 'auto')}, "
            f"got {value!r}"
        )
    return value


def _resolve_checkpoint_dir() -> str:
    """Каталог голов: локальный ``DECISION_CHECKPOINT_DIR`` или паки с Хабa.

    ``DECISION_PACK_REPO=owner/name[@revision]`` скачивает паки (или берёт их из
    кэша ``DECISION_PACK_CACHE``) и проверяет манифест. Ошибка загрузки — ошибка
    старта: тихий откат на случайные головы здесь был бы худшим исходом.
    """
    pack_repo = os.environ.get("DECISION_PACK_REPO", "").strip()
    if not pack_repo:
        return os.environ.get("DECISION_CHECKPOINT_DIR", DEFAULT_CHECKPOINT_DIR)
    if os.environ.get("DECISION_CHECKPOINT_DIR"):
        raise RuntimeError(
            "set either DECISION_PACK_REPO or DECISION_CHECKPOINT_DIR, not both"
        )
    from src.packs_hub import resolve

    try:
        return str(resolve(pack_repo))
    except Exception as exc:
        raise RuntimeError(
            f"DECISION_PACK_REPO={pack_repo!r} cannot be resolved: {exc}"
        ) from exc


def _heads_index() -> SharedHeadsIndex | None:
    """Общий индекс голов из ``DECISION_HEADS_INDEX_DIR``; пусто — выключен."""
    raw = os.environ.get("DECISION_HEADS_INDEX_DIR", "").strip()
    if not raw:
        return None
    verify = os.environ.get("DECISION_HEADS_INDEX_VERIFY_SHA", "").strip().lower()
    try:
        return SharedHeadsIndex(
            raw,
            verify_sha=verify in {"1", "true", "yes", "on"},
        )
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"DECISION_HEADS_INDEX_DIR={raw!r} cannot be used: {exc}"
        ) from exc


def _question_router_options() -> tuple[str, float]:
    """Режим и порог роутера из окружения; ошибка — на старте, не на запросе."""
    from src.question_router import DEFAULT_THRESHOLD, ROUTER_MODES

    raw_mode = os.environ.get("DECISION_QUESTION_ROUTER", "off")
    mode = raw_mode.strip().lower()
    if mode not in ROUTER_MODES:
        raise RuntimeError(
            f"DECISION_QUESTION_ROUTER must be one of {ROUTER_MODES}, "
            f"got {mode!r}"
        )
    raw_threshold = os.environ.get("DECISION_QUESTION_ROUTER_THRESHOLD")
    if raw_threshold is None or not raw_threshold.strip():
        return mode, DEFAULT_THRESHOLD
    try:
        threshold = float(raw_threshold)
    except ValueError as exc:
        raise RuntimeError(
            "DECISION_QUESTION_ROUTER_THRESHOLD must be a number, "
            f"got {raw_threshold!r}"
        ) from exc
    if not 0.0 <= threshold <= 1.0:
        raise RuntimeError(
            "DECISION_QUESTION_ROUTER_THRESHOLD must be in [0, 1], "
            f"got {threshold}"
        )
    return mode, threshold


def _decision_threshold() -> float | None:
    """Порог уверенности каскада для справки в explain; ``None`` — не задан."""
    raw = os.environ.get("DECISION_CASCADE_THRESHOLD")
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        logger.warning("DECISION_CASCADE_THRESHOLD is not a number; ignored")
        return None
    if not 0.0 <= value <= 1.0:
        logger.warning("DECISION_CASCADE_THRESHOLD is outside [0, 1]; ignored")
        return None
    return value


def create_service() -> DecisionService:
    """Сервис по окружению: DECISION_MODEL_ID включает реальный state-энкодер."""
    checkpoint_dir = _resolve_checkpoint_dir()
    untrained_policy = resolve_untrained_policy()
    choice_head = os.environ.get("DECISION_CHOICE_HEAD", "linear")
    question_router, router_threshold = _question_router_options()
    decision_threshold = _decision_threshold()
    heads_cache_size = parse_dim(
        "DECISION_HEADS_CACHE_SIZE",
        os.environ.get("DECISION_HEADS_CACHE_SIZE"),
        default=64,
        lo=1,
        hi=1024,
    )
    heads_index = _heads_index()
    if heads_index is not None and checkpoint_dir:
        root = Path(checkpoint_dir).resolve()
        index_dir = heads_index.directory.resolve()
        if index_dir == root:
            # Запись файла индекса в корне меняла бы его mtime на каждом store.
            raise RuntimeError(
                "DECISION_HEADS_INDEX_DIR must not be the "
                "DECISION_CHECKPOINT_DIR itself"
            )
        if index_dir.is_relative_to(root):
            logger.warning(
                "heads index %s is inside checkpoint dir %s; "
                "a one-time mtime change may invalidate warm entries",
                index_dir,
                root,
            )
    vision_encoder = create_vision_encoder()
    model_id = os.environ.get("DECISION_MODEL_ID")
    if not model_id:
        return warmup_service(
            DecisionService(
                checkpoint_dir=checkpoint_dir,
                heads_cache_size=heads_cache_size,
                vision_encoder=vision_encoder,
                untrained_policy=untrained_policy,
                choice_head=choice_head,
                question_router=question_router,
                question_router_threshold=router_threshold,
                decision_threshold=decision_threshold,
                heads_index=heads_index,
            )
        )
    from src.encoder.factory import create_state_encoder

    feature_dim = parse_dim(
        "DECISION_FEATURE_DIM",
        os.environ.get("DECISION_FEATURE_DIM"),
        default=768,
        lo=1,
        hi=8192,
    )
    max_length = parse_max_length(os.environ.get("DECISION_MAX_LENGTH", "256"))
    batch_size = parse_dim(
        "DECISION_ENCODE_BATCH",
        os.environ.get("DECISION_ENCODE_BATCH"),
        default=16,
        lo=1,
        hi=4096,
    )
    device = resolve_device(os.environ.get("DECISION_DEVICE"))
    dtype = resolve_dtype(os.environ.get("DECISION_DTYPE"))
    check_dtype_device(dtype, device)
    encoder = create_state_encoder(
        model_id,
        feature_dim,
        dtype=dtype,
        device=device,
        max_length=max_length,
        batch_size=batch_size,
    )
    encoder.load()
    return warmup_service(
        DecisionService(
            encoder=encoder,
            dim=feature_dim,
            checkpoint_dir=checkpoint_dir,
            heads_cache_size=heads_cache_size,
            vision_encoder=vision_encoder,
            untrained_policy=untrained_policy,
            choice_head=choice_head,
            question_router=question_router,
            question_router_threshold=router_threshold,
            decision_threshold=decision_threshold,
            heads_index=heads_index,
        )
    )


def _require_price(price_table: PriceTable | None, model: str) -> float | None:
    """Цена настроенной внешней модели; неизвестная модель — ошибка старта."""
    if price_table is None:
        return None
    price = price_table.price(model)
    if price is None:
        raise RuntimeError(
            "DECISION_PRICE_TABLE has no per-call price for model "
            f"{model!r} (add it to 'models' or set 'default_per_call_usd')"
        )
    return price


def create_backend(
    service: DecisionService | None = None,
    *,
    price_table: PriceTable | None = None,
) -> Backend:
    """Выбирает бэкенд по окружению: локальные головы или внешний SystemOne-сервис."""
    kind = os.environ.get("DECISION_BACKEND", "local").strip().lower()
    if kind == "http":
        url = os.environ.get("DECISION_BACKEND_URL")
        if not url:
            raise RuntimeError("DECISION_BACKEND=http requires DECISION_BACKEND_URL")
        model = os.environ.get("DECISION_BACKEND_MODEL", "remote")
        _require_price(price_table, model)
        modalities = parse_modalities(
            os.environ.get("DECISION_BACKEND_MODALITIES", "text")
        )
        return HttpSystemOneBackend(
            url, model=model, modalities=modalities, **http_backend_options()
        )
    if kind == "cascade":
        return create_cascade_backend(service, price_table=price_table)
    return LocalHeadsBackend(service or create_service())


def _optional_int(name: str) -> int | None:
    """Целое из окружения или ``None``, если переменная не задана/пуста."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return int(raw)


def _load_risk_model(reason: str):
    """Прочитать оценщик ``P(ошибка)``; отсутствие файла — ошибка старта."""
    from src.risk import ErrorRiskModel

    model_path = os.environ.get("DECISION_RISK_MODEL_PATH") or str(
        Path(os.environ.get("DECISION_CHECKPOINT_DIR", DEFAULT_CHECKPOINT_DIR))
        / "risk.json"
    )
    if not Path(model_path).exists():
        raise RuntimeError(
            f"{reason} requires a fitted risk model at {model_path} "
            "(set DECISION_RISK_MODEL_PATH or train it via python -m eval.risk.run)"
        )
    return ErrorRiskModel.load(model_path)


def create_cascade_backend(
    service: DecisionService | None = None,
    *,
    price_table: PriceTable | None = None,
) -> CascadeBackend:
    """Локальные головы как primary, внешний SystemOne как fallback.

    По умолчанию эскалация — по порогу уверенности (``DECISION_CASCADE_THRESHOLD``).
    Если задан ``DECISION_CASCADE_RISK_BUDGET``, используется risk-aware каскад:
    обученный оценщик ``P(ошибка)`` (файл ``DECISION_RISK_MODEL_PATH``, по
    умолчанию ``<DECISION_CHECKPOINT_DIR>/risk.json``) и бюджет ошибок вместо
    порога на сыром confidence. Вердикт сертификата пересчитывается с допуском
    ``DECISION_RISK_GATE_DELTA`` (> 0 ослабляет гейт, < 0 ужесточает), а
    ``DECISION_RISK_FEW_SHOT_N`` (по умолчанию ``RISK_FEW_SHOT_MIN_N``, значение
    < 2 отключает) задаёт порог few-shot переобучения под новый вопрос.

    ``DECISION_CASCADE_POLICY=benefit`` включает benefit-aware каскад: вопрос
    эскалируется, только если ожидаемая выгода внешней модели превышает цену
    вызова. Точность внешней модели ``q`` берётся из
    ``DECISION_CASCADE_REMOTE_ACCURACY`` (число или JSON, снятый
    ``python -m eval.competitors.fit_remote_accuracy``; ``..._BOUND=lower``
    берёт нижнюю границу Уилсона), цена эскалации — из
    ``DECISION_CASCADE_ESCALATION_COST``, а если переменная не задана — из
    ``DECISION_PRICE_TABLE`` для модели fallback (иначе 0.05), цена ошибки —
    из ``DECISION_CASCADE_ERROR_COST`` (1.0). Обратная связь (``POST /v1/feedback``)
    уточняет ``q`` по реальным ответам внешней модели: вес априорной оценки в
    псевдонаблюдениях — ``DECISION_CASCADE_FEEDBACK_SHRINKAGE`` (50). Политика
    benefit важнее risk-бюджета: если заданы обе, работает benefit. Неизвестная
    политика и недопустимая граница ``q`` — ошибка старта, а не молчаливый
    откат на порог уверенности (контракт — ``docs/stability.md`` §8).

    ``DECISION_CASCADE_EXPLORE`` (0…1, по умолчанию 0) включает исследовательские
    эскалации: доля решений, которые политика оставила бы локально, всё равно
    уходит наружу, чтобы оценка ``q`` не смещалась к трудным случаям;
    ``DECISION_CASCADE_EXPLORE_SEED`` фиксирует генератор для воспроизводимости.

    ``DECISION_FEEDBACK_PATH`` включает журнал обратной связи: примеры few-shot
    и счётчики ``q`` пишутся в JSONL и поднимаются при старте, иначе рестарт
    откатывает подстройку к срезу, снятому при развёртывании (контракт —
    ``docs/stability.md`` §7–§8).

    ``DECISION_CASCADE_POLICY=conformal`` включает conformal-каскад: порог на
    ``P(ошибка)`` берётся из сертификата ``DECISION_CONFORMAL_PATH`` (по
    умолчанию ``<DECISION_CHECKPOINT_DIR>/conformal.json``), посчитанного на
    отложенной калибровке с гарантией доли ошибок среди принятых. Нужен и
    оценщик ``P(ошибка)`` (``DECISION_RISK_MODEL_PATH``). Если гейт сертификата
    отклонён, каскад фолбэчит на ``DECISION_CASCADE_THRESHOLD`` с причиной
    ``conformal_gate``. Conformal важнее risk-бюджета, но уступает benefit.
    Обратную связь conformal-каскад не принимает (контракт —
    ``docs/stability.md`` §9).
    """
    url = os.environ.get("DECISION_CASCADE_FALLBACK_URL")
    if not url:
        raise RuntimeError(
            "DECISION_BACKEND=cascade requires DECISION_CASCADE_FALLBACK_URL"
        )
    primary = LocalHeadsBackend(service or create_service())
    fallback_model = os.environ.get("DECISION_CASCADE_FALLBACK_MODEL", "remote")
    fallback_price = _require_price(price_table, fallback_model)
    fallback = HttpSystemOneBackend(
        url,
        model=fallback_model,
        modalities=parse_modalities(
            os.environ.get("DECISION_CASCADE_FALLBACK_MODALITIES", "text")
        ),
        **http_backend_options(),
    )
    threshold = float(os.environ.get("DECISION_CASCADE_THRESHOLD", "0.6"))
    policy = os.environ.get("DECISION_CASCADE_POLICY", "").strip().lower()
    # Журнал обратной связи: без него примеры и счётчики живут только в памяти.
    # Путь проверяем на старте, чтобы недоступный каталог ломал запуск, а не
    # первый же POST /v1/feedback.
    feedback_path = os.environ.get("DECISION_FEEDBACK_PATH") or None
    if feedback_path:
        parent = Path(feedback_path).expanduser().parent
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"DECISION_FEEDBACK_PATH={feedback_path!r} is not writable: {exc}"
            ) from exc
    if policy not in {
        "",
        "threshold",
        "confidence",
        "benefit",
        "benefit-aware",
        "conformal",
    }:
        raise RuntimeError(
            "DECISION_CASCADE_POLICY must be one of '', 'threshold', "
            f"'confidence', 'benefit', 'benefit-aware', 'conformal'; got {policy!r}"
        )
    if policy in {"benefit", "benefit-aware"}:
        raw_accuracy = os.environ.get("DECISION_CASCADE_REMOTE_ACCURACY")
        if not raw_accuracy:
            raise RuntimeError(
                "DECISION_CASCADE_POLICY=benefit requires "
                "DECISION_CASCADE_REMOTE_ACCURACY (см. "
                "python -m eval.competitors.fit_remote_accuracy)"
            )
        bound = (
            os.environ.get("DECISION_CASCADE_REMOTE_ACCURACY_BOUND", "point")
            .strip()
            .lower()
        )
        if bound not in {"point", "lower"}:
            raise RuntimeError(
                "DECISION_CASCADE_REMOTE_ACCURACY_BOUND must be 'point' or "
                f"'lower'; got {bound!r}"
            )
        from src.backends.benefit import (
            DEFAULT_ESCALATION_COST,
            BenefitAwareCascadeBackend,
            load_remote_accuracy,
        )

        raw_cost = os.environ.get("DECISION_CASCADE_ESCALATION_COST")
        if raw_cost is not None and raw_cost.strip():
            escalation_cost = float(raw_cost)
        elif fallback_price is not None:
            # Реальные деньги: цена таблицы и есть C в формуле выгоды.
            escalation_cost = fallback_price
        else:
            escalation_cost = DEFAULT_ESCALATION_COST

        backend = BenefitAwareCascadeBackend(
            primary,
            fallback,
            load_remote_accuracy(raw_accuracy, conservative=bound == "lower"),
            escalation_cost=escalation_cost,
            error_cost=float(os.environ.get("DECISION_CASCADE_ERROR_COST", "1.0")),
            feedback_shrinkage=float(
                os.environ.get("DECISION_CASCADE_FEEDBACK_SHRINKAGE", "50")
            ),
            feedback_path=feedback_path,
            explore=float(os.environ.get("DECISION_CASCADE_EXPLORE", "0.0")),
            explore_seed=_optional_int("DECISION_CASCADE_EXPLORE_SEED"),
        )
        if fallback_price is not None and not (raw_cost and raw_cost.strip()):
            # Цена за вызов из таблицы: cost_units считаем по вызовам.
            backend.price_per_call_usd = fallback_price
        return backend
    if policy == "conformal":
        from src.backends.conformal import ConformalCascadeBackend
        from src.conformal import load_certificate

        certificate_path = os.environ.get("DECISION_CONFORMAL_PATH") or str(
            Path(
                os.environ.get("DECISION_CHECKPOINT_DIR", DEFAULT_CHECKPOINT_DIR)
            )
            / "conformal.json"
        )
        if not Path(certificate_path).exists():
            raise RuntimeError(
                "DECISION_CASCADE_POLICY=conformal requires a certificate at "
                f"{certificate_path} (set DECISION_CONFORMAL_PATH or fit it via "
                "python -m eval.conformal.run)"
            )
        if feedback_path:
            logger.warning(
                "DECISION_FEEDBACK_PATH задан, но conformal-каскад обратную "
                "связь не принимает: журнал не используется"
            )
        return ConformalCascadeBackend(
            primary,
            fallback,
            _load_risk_model("DECISION_CASCADE_POLICY=conformal"),
            load_certificate(certificate_path),
            fallback_threshold=threshold,
        )
    risk_budget = os.environ.get("DECISION_CASCADE_RISK_BUDGET")
    if risk_budget is not None:
        from src.backends.cascade import RiskAwareCascadeBackend
        from src.risk import RISK_FEW_SHOT_MIN_N, gate_verdict

        risk_model = _load_risk_model("DECISION_CASCADE_RISK_BUDGET")
        gate_delta = float(os.environ.get("DECISION_RISK_GATE_DELTA", "0.0"))
        gate_accepted, gate_worse = gate_verdict(risk_model.gate, gate_delta)
        if not gate_accepted:
            # hard gate отклонил риск-вариант: риск-каскад не применяем
            logger.warning(
                "hard gate отклонил risk-модель (%s); риск-каскад заменён "
                "порогом уверенности %.2f",
                ", ".join(gate_worse) or "метрики не хуже",
                threshold,
            )
        raw_few_shot = os.environ.get("DECISION_RISK_FEW_SHOT_N")
        if raw_few_shot in (None, ""):
            few_shot_n = RISK_FEW_SHOT_MIN_N
        else:
            few_shot_n = int(raw_few_shot)
        return RiskAwareCascadeBackend(
            primary,
            fallback,
            risk_model,
            risk_budget=float(risk_budget),
            fallback_threshold=threshold,
            gate_delta=gate_delta,
            # значение < 2 (в частности 0) отключает few-shot переобучение
            few_shot_n=few_shot_n if few_shot_n >= 2 else None,
            feedback_path=feedback_path,
        )
    if feedback_path:
        logger.warning(
            "DECISION_FEEDBACK_PATH задан, но политика порога уверенности "
            "обратную связь не принимает: журнал не используется"
        )
    return CascadeBackend(primary, fallback, threshold=threshold)


app = FastAPI(title="decision-cascade API", version=__version__)
tracing.configure_tracing()

if MAX_BODY_BYTES > 0:
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_BODY_BYTES)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """422 с машинным кодом, не меняя привычный ``detail``-список FastAPI."""
    return JSONResponse(
        status_code=422,
        content={
            "detail": jsonable_encoder(exc.errors()),
            "error": {
                "code": "REQUEST_INVALID",
                "message": "request validation failed",
            },
        },
    )


# Политика депрекации: реестр проверяется на старте, чтобы объявленный срок
# жизни поверхности не мог быть короче двух минорных версий.
validate_registry()


@app.middleware("http")
async def deprecation_headers(request: Request, call_next):
    """Добавляет ``Deprecation``/``Sunset``/``Link`` для устаревших путей.

    Реестр пуст, пока устаревших поверхностей нет, — middleware тогда ничего не
    меняет. Предупреждение в лог пишется один раз за жизнь процесса.
    """
    response = await call_next(request)
    deprecation = deprecation_for(request.url.path)
    if deprecation is not None:
        warn_once(request.url.path)
        response.headers.update(deprecation.headers())
    return response


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    """Request id, метрики и одна строка доступа на каждый запрос.

    ``X-Request-ID`` из запроса сохраняется, если он безопасен, иначе
    генерируется новый; заголовок возвращается клиенту, поэтому по нему можно
    найти и лог сервиса, и лог вызывающей стороны.
    """
    request_id = new_request_id(request.headers.get(REQUEST_ID_HEADER))
    token = bind_request_id(request_id)
    started = time.perf_counter()
    status = 500
    with tracing.span(
        "http.server",
        **{
            "http.request.method": request.method,
            "decision.request_id": request_id,
        },
    ) as current:
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers[REQUEST_ID_HEADER] = request_id
            return response
        finally:
            elapsed = time.perf_counter() - started
            # маршрут известен только после routing — шаблон пути берём здесь
            path = metrics.route_template(request)
            current.set_attribute("http.route", path)
            current.set_attribute("http.response.status_code", status)
            current.set_attribute(
                "decision.duration_ms", round(elapsed * 1000.0, 3)
            )
            metrics.observe_request(request.method, path, status, elapsed)
            access_record(
                access_logger,
                method=request.method,
                path=request.url.path[:200],
                status=status,
                duration_ms=elapsed * 1000.0,
                request_id=request_id,
            )
            reset_request_id(token)


# Таблица цен внешних моделей: путь к JSON или inline JSON. Читается на старте,
# чтобы опечатка в конфиге ломала запуск, а не первый запрос.
price_table: PriceTable | None = load_price_table(
    os.environ.get("DECISION_PRICE_TABLE")
)

# Единый исполнитель решений для всех эндпоинтов: локальные головы, внешний
# SystemOne-сервис или каскад (по DECISION_BACKEND). Локальный сервис создаётся
# лениво — только если выбранный бэкенд его действительно использует.
backend: Backend = create_backend(price_table=price_table)
jobs = JobManager(
    max_jobs=parse_dim(
        "DECISION_ASYNC_MAX_JOBS",
        os.environ.get("DECISION_ASYNC_MAX_JOBS"),
        default=32,
        lo=1,
        hi=256,
    ),
    max_states=parse_dim(
        "DECISION_ASYNC_MAX_STATES",
        os.environ.get("DECISION_ASYNC_MAX_STATES"),
        default=DEFAULT_MAX_STATES,
        lo=1,
        hi=100_000,
    ),
    max_pairs=parse_dim(
        "DECISION_ASYNC_MAX_PAIRS",
        os.environ.get("DECISION_ASYNC_MAX_PAIRS"),
        default=DEFAULT_MAX_PAIRS,
        lo=1,
        hi=10_000_000,
    ),
    ttl_seconds=float(
        parse_dim(
            "DECISION_ASYNC_TTL_SECONDS",
            os.environ.get("DECISION_ASYNC_TTL_SECONDS"),
            default=3600,
            lo=1,
            hi=86_400,
        )
    ),
)
decision_log = DecisionLog.from_env()
stats = Stats()
_feedback_cache: OrderedDict[str, tuple[float, str, Any]] = OrderedDict()
_feedback_cache_lock = threading.Lock()
_FEEDBACK_CACHE_TTL = 24 * 60 * 60.0
_FEEDBACK_CACHE_MAX = 256


class NoulQuestion(BaseModel):
    type: Literal["noul"]
    instructions: InstructionText
    criteria: list[ShortText] | None = Field(None, min_length=2, max_length=2)


class ChoiceQuestion(BaseModel):
    type: Literal["choice"]
    instructions: InstructionText
    options: list[ShortText] = Field(..., min_length=2, max_length=MAX_OPTIONS)
    criteria: dict[ShortText, ShortText] | None = Field(None, max_length=MAX_OPTIONS)

    @field_validator("options")
    @classmethod
    def _unique_options(cls, options: list[str]) -> list[str]:
        if len(set(options)) != len(options):
            raise ValueError("options must be unique")
        return options


class ScoreQuestion(BaseModel):
    type: Literal["score"]
    instructions: InstructionText
    levels: list[ShortText] = Field(..., min_length=2, max_length=MAX_OPTIONS)
    criteria: list[ShortText] | None = Field(None, max_length=MAX_OPTIONS)

    @field_validator("levels")
    @classmethod
    def _unique_levels(cls, levels: list[str]) -> list[str]:
        if len(set(levels)) != len(levels):
            raise ValueError("levels must be unique")
        return levels

    @model_validator(mode="after")
    def _criteria_match_levels(self) -> ScoreQuestion:
        if self.criteria is not None and len(self.criteria) != len(self.levels):
            raise ValueError("criteria length must match levels length")
        return self


Question = NoulQuestion | ChoiceQuestion | ScoreQuestion


class DecisionRequest(BaseModel):
    state: StateText = Field(..., min_length=1)
    questions: dict[ShortText, Question] = Field(..., min_length=1, max_length=MAX_QUESTIONS)
    #: Медиа как в `/v1/systemone`: пути внутри DECISION_MEDIA_ROOT, bytes или data-URI.
    images: list[Any] | None = Field(None, max_length=MAX_MEDIA_ITEMS)
    videos: list[Any] | None = Field(None, max_length=MAX_MEDIA_ITEMS)
    media_kwargs: MediaKwargs | None = None
    policy: Policy | None = None
    #: Вернуть объяснения: варианты, ближайшие примеры и калибровку.
    explain: bool = False

    @field_validator("images", "videos")
    @classmethod
    def _media_refs(cls, value: list[Any] | None) -> list[Any] | None:
        if value is None:
            return None
        for item in value:
            if not isinstance(item, (str, bytes)):
                raise ValueError(  # noqa: TRY004 - pydantic-валидатор
                    "media items must be strings or bytes"
                )
        return value


class Usage(BaseModel):
    """Типизированные метаданные ответа; лишние ключи бэкенда сохраняются."""

    model_config = ConfigDict(extra="allow")

    route: Literal[
        "local", "fallback", "mixed", "transferred", "option_scoring"
    ] = "local"
    cost_units: float = 0.0
    #: Цена внешних вызовов в долларах по DECISION_PRICE_TABLE; null — неизвестна.
    cost_usd: float | None = None
    latency_ms: float | None = None
    abstained: list[str] | None = None
    abstentions: dict[str, str] | None = None


class ExplanationOption(BaseModel):
    """Вариант решения и его вероятность."""

    label: str
    score: float


class ExplanationNeighbor(BaseModel):
    """Ближайший размеченный пример без ``state`` и текста."""

    question: str
    correct: bool
    distance: float


class Explanation(BaseModel):
    """Объяснение решения по одному вопросу.

    ``calibration`` — обычный dict, чтобы ``response_model_exclude_none`` не
    выкидывал явные ``null`` для неизвестных ``ece``/``threshold``.
    """

    options: list[ExplanationOption]
    neighbors: list[ExplanationNeighbor] | None = None
    calibration: dict[str, float | None]


class DecisionResponse(BaseModel):
    schema_version: str
    decision_id: str
    decisions: dict[str, Annotated[DecisionResult, Field(discriminator="type")]]
    trained: bool | None = None
    usage: Usage | None = None
    #: Объяснения по вопросам (только при ``explain=true`` и локальном бэкенде).
    explanations: dict[str, Explanation] | None = None


class BatchDecisionRequest(BaseModel):
    states: list[StateText] = Field(..., min_length=1, max_length=256)
    questions: dict[ShortText, Question] = Field(..., min_length=1, max_length=MAX_QUESTIONS)
    policy: Policy | None = None

    @field_validator("states")
    @classmethod
    def _non_empty_states(cls, states: list[str]) -> list[str]:
        if any(not state.strip() for state in states):
            raise ValueError("states must be non-empty strings")
        return states


class AsyncBatchRequest(BaseModel):
    states: list[StateText] = Field(..., min_length=1, max_length=100_000)
    questions: dict[ShortText, Question] = Field(..., min_length=1, max_length=MAX_QUESTIONS)

    @field_validator("states")
    @classmethod
    def _non_empty_states(cls, states: list[str]) -> list[str]:
        if any(not state.strip() for state in states):
            raise ValueError("states must be non-empty strings")
        return states


class BatchDecisionResponse(BaseModel):
    schema_version: str
    decision_ids: list[str]
    results: list[dict[str, Annotated[DecisionResult, Field(discriminator="type")]]]
    trained: bool | None = None
    usage: Usage | None = None


class FeedbackExample(BaseModel):
    """Размеченный пример: решение, которое отдал сервис, и его корректность."""

    question: ShortText = Field(..., min_length=1)
    decision: Annotated[DecisionResult, Field(discriminator="type")]
    correct: bool

    @model_validator(mode="after")
    def _decision_is_well_formed(self) -> FeedbackExample:
        """Решение должно быть таким, какое ядро вправе выдать.

        Примеры попадают в копилку риск-модели, поэтому негодное значение
        (вероятность вне [0, 1], распределение, не суммирующееся в единицу,
        исход вне списка вариантов) отклоняем сразу, а не учим на нём.
        """
        decision = self.decision
        confidence = decision.confidence
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence must be in [0.0, 1.0], got {confidence}")
        if decision.type == "noul" and not 0.0 <= decision.noul <= 1.0:
            raise ValueError(f"noul must be in [0.0, 1.0], got {decision.noul}")
        probabilities = getattr(decision, "probabilities", None)
        if probabilities:
            if any(value < 0.0 for value in probabilities.values()):
                raise ValueError("probabilities must be non-negative")
            total = sum(probabilities.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"probabilities must sum to 1.0, got {total}")
            if decision.type == "choice" and decision.choice not in probabilities:
                raise ValueError(
                    f"choice must be one of the probability keys, got {decision.choice!r}"
                )
        return self


class FeedbackItem(BaseModel):
    """Фидбэк по id: клиент не повторяет решение и состояние."""

    decision_id: str = Field(..., min_length=1, max_length=64)
    correct: bool
    question: ShortText | None = None


class FeedbackRequest(BaseModel):
    examples: list[FeedbackExample] | None = Field(None, min_length=1, max_length=1024)
    items: list[FeedbackItem] | None = Field(None, min_length=1, max_length=1024)
    idempotency_key: ShortText | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> FeedbackRequest:
        if (self.examples is None) == (self.items is None):
            raise ValueError("send exactly one of examples or items")
        return self


class FeedbackQuestionReport(BaseModel):
    question: str
    #: примеров принято в этом запросе
    accepted: int
    #: всего примеров накоплено по вопросу (после этого запроса)
    examples: int
    #: чужих строк (примеров других вопросов), на которых дообучена модель;
    #: 0 — обучение только на своих, см. docs/risk-aware-cascade.md
    reference: int
    #: порог few-shot достигнут и риск-модель по вопросу переобучена
    retrained: bool
    #: обновлённая точность внешней модели по вопросу (benefit-каскад);
    #: ``None``, если бэкенд не ведёт такую оценку
    remote_accuracy: float | None = None


class FeedbackResponse(BaseModel):
    accepted: int
    questions: list[FeedbackQuestionReport]


def _batch_trained(usages: list[dict[str, Any]]) -> bool | None:
    """Сводный статус батча: ``False`` — если хоть где-то не обучены, иначе ``True``/``None``."""
    values = [usage.get("trained") for usage in usages]
    if any(value is False for value in values):
        return False
    if values and all(value is True for value in values):
        return True
    return None


def _untrained_response(exc: UntrainedDecisionError) -> JSONResponse:
    """409 на запрос схемы, под которую нет обученных голов (политика refuse)."""
    metrics.observe_refusal()
    return JSONResponse(
        status_code=409,
        content={
            "error": {
                "code": "UNTRAINED_HEADS",
                "message": str(exc),
                "signature": exc.signature,
                "checkpoint_dir": exc.checkpoint_dir,
            }
        },
    )


def _backend_unavailable(exc: RemoteBackendError) -> JSONResponse:
    """502: внешний SystemOne-сервис недоступен после исчерпания таймаута/retry.

    Наружу отдаём только имя бэкенда и HTTP-статус (если был): тело запроса
    (state/images) в ответ и в лог не попадает.
    """
    logger.warning(
        "backend %s unavailable: %s (status=%s)",
        exc.backend,
        exc,
        exc.status_code,
    )
    return JSONResponse(
        status_code=502,
        content={
            "error": {
                "code": "BACKEND_UNAVAILABLE",
                "message": f"backend {exc.backend!r} is unavailable",
                "backend": exc.backend,
                "status_code": exc.status_code,
            }
        },
    )


def _feedback_unsupported() -> JSONResponse:
    """409: бэкенд не принимает обратную связь — few-shot выключен или риск-модели нет."""
    return JSONResponse(
        status_code=409,
        content={
            "error": {
                "code": "FEEDBACK_UNSUPPORTED",
                "message": (
                    "backend does not accept labelled examples; feedback needs "
                    "either a benefit-aware cascade "
                    "(DECISION_BACKEND=cascade with DECISION_CASCADE_POLICY=benefit "
                    "and DECISION_CASCADE_REMOTE_ACCURACY) or few-shot risk "
                    "retraining (DECISION_CASCADE_RISK_BUDGET with "
                    "DECISION_RISK_FEW_SHOT_N >= 2); a conformal cascade uses a "
                    "fixed certificate and does not accept feedback"
                ),
            }
        },
    )


def _engine_info(backend: Backend) -> dict[str, Any] | None:
    """Лучшее, что можно сказать о движке: локальный сервис или каскад."""
    engine = getattr(backend, "engine", None)
    describe = getattr(engine, "info", None)
    if callable(describe):
        return describe()
    primary = getattr(backend, "primary", None)
    fallback = getattr(backend, "fallback", None)
    if primary is not None or fallback is not None:
        info: dict[str, Any] = {
            "primary": _engine_info(primary) if primary is not None else None,
            "fallback": _engine_info(fallback) if fallback is not None else None,
        }
        risk_budget = getattr(backend, "risk_budget", None)
        conformal_info = getattr(backend, "conformal_info", None)
        if risk_budget is not None and not callable(conformal_info):
            info["risk_budget"] = risk_budget
            # видно ли в /info, что hard gate отклонил риск-вариант
            info["risk_gate"] = (
                "rejected" if getattr(backend, "gate_rejected", False) else "ok"
            )
            info["risk_gate_delta"] = getattr(backend, "gate_delta", 0.0)
            few_shot_n = getattr(backend, "few_shot_n", None)
            if few_shot_n is not None:
                info["risk_few_shot_n"] = few_shot_n
                info["risk_few_shot"] = getattr(
                    backend, "few_shot_questions", []
                )
        if callable(conformal_info):
            info.update(conformal_info())
        benefit_info = getattr(backend, "benefit_info", None)
        if callable(benefit_info):
            info.update(benefit_info())
        # Журнал фидбэка: видно, включён ли он и сколько событий поднято с диска
        feedback_path = getattr(backend, "feedback_path", None)
        if feedback_path is not None:
            info["feedback_path"] = str(feedback_path)
            info["feedback_restored"] = int(
                getattr(backend, "restored_examples", 0)
            )
        return info
    return None


def _service_config(service: Any) -> dict[str, Any] | None:
    """Применённая конфигурация локального сервиса (дефолты + env).

    Нужна, чтобы отвечать на вопрос «почему он взял bfloat16?» без чтения кода:
    значения здесь уже разобраны и проверены, а не взяты из окружения.
    """
    encoder = getattr(service, "encoder", None)
    if encoder is None:
        return None
    dtype = getattr(encoder, "dtype", None)
    checkpoint_dir = getattr(service, "checkpoint_dir", None)
    return {
        "encoder": type(encoder).__name__,
        "model_id": getattr(encoder, "model_id", None),
        "feature_dim": getattr(service, "dim", None),
        "device": str(getattr(encoder, "device", "cpu")),
        "dtype": str(dtype).replace("torch.", "") if dtype is not None else None,
        "max_length": getattr(encoder, "max_length", None),
        "encode_batch": getattr(encoder, "batch_size", None),
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else None,
        "untrained": getattr(service, "untrained_policy", None),
        "choice_head": getattr(service, "choice_head", None),
    }


def _effective_config(backend: Backend) -> dict[str, Any] | None:
    """Конфигурация бэкенда: локальный сервис или каскад (primary/fallback)."""
    config = _service_config(getattr(backend, "engine", None))
    if config is not None:
        return config
    primary = getattr(backend, "primary", None)
    fallback = getattr(backend, "fallback", None)
    if primary is not None or fallback is not None:
        return {
            "primary": _effective_config(primary) if primary is not None else None,
            "fallback": _effective_config(fallback) if fallback is not None else None,
        }
    return None


def _to_specs(questions: dict[str, Question]) -> dict[str, QuestionSpec]:
    specs = {}
    for name, q in questions.items():
        if q.type == "noul":
            criteria = tuple(q.criteria) if q.criteria else None
            specs[name] = NoulSpec(instructions=q.instructions, criteria=criteria)
        elif q.type == "choice":
            criteria = dict(q.criteria) if q.criteria else None
            specs[name] = ChoiceSpec(
                instructions=q.instructions, options=tuple(q.options), criteria=criteria
            )
        elif q.type == "score":
            criteria = tuple(q.criteria) if q.criteria else None
            specs[name] = ScoreSpec(
                instructions=q.instructions, levels=tuple(q.levels), criteria=criteria
            )
    return specs


# Все эндпоинты — синхронные (``def``): FastAPI выполняет их в threadpool, поэтому
# тяжёлый CPU-инференс не блокирует event loop и остальные соединения.
def _new_decision_id() -> str:
    """Непрозрачный id решения: нужен для аудита и фидбэка без повторения state."""
    return f"dec_{uuid.uuid4().hex}"


def _record_decision(
    decision_id: str,
    questions: dict[str, Any],
    decisions: dict[str, Any],
    usage: dict[str, Any],
    trained: bool | None,
    state: str,
    policy: Policy | None = None,
) -> None:
    """Пишет аудит-запись; ошибка журнала не ломает выдачу решения."""
    decision_log.record(
        decision_id=decision_id,
        questions={name: str(getattr(q, "type", "unknown")) for name, q in questions.items()},
        decisions=decisions,
        usage=usage,
        trained=trained,
        backend=backend.name,
        state=state,
        policy=policy.model_dump(exclude_none=True) if policy is not None else None,
    )


def _abstentions(
    decisions: dict[str, Any], policy: Policy | None
) -> dict[str, str]:
    """Вопросы, которые политика просит проверить, и причина."""
    if policy is None or policy.mode == "off":
        return {}
    if policy.mode == "abstain":
        return {
            name: "confidence"
            for name, decision in decisions.items()
            if decision.confidence < ABSTAIN_CONFIDENCE
        }
    model = getattr(backend, "risk_model", None)
    if model is None:
        raise PolicyError(
            "POLICY_UNSUPPORTED",
            f"policy {policy.mode!r} requires a risk model",
            status_code=409,
        )
    if policy.mode == "risk":
        candidates = [
            float(value)
            for value in (
                policy.risk_budget,
                getattr(backend, "risk_budget", None),
            )
            if value is not None
        ]
        budget = min(candidates) if candidates else None
        if budget is None:
            raise PolicyError(
                "POLICY_UNSUPPORTED",
                "risk mode requires DECISION_CASCADE_RISK_BUDGET",
                status_code=409,
            )
        return {
            name: "risk_budget"
            for name, decision in decisions.items()
            if model.should_escalate(decision, float(budget))
        }
    if getattr(backend, "policy", None) != "conformal":
        raise PolicyError(
            "POLICY_UNSUPPORTED",
            "conformal mode requires DECISION_CASCADE_POLICY=conformal",
            status_code=409,
        )
    if getattr(backend, "gate_rejected", False):
        raise PolicyError(
            "POLICY_UNSUPPORTED",
            "conformal certificate was rejected by the hard gate",
            status_code=409,
        )
    threshold = getattr(backend, "certificate_threshold", None)
    if threshold is None:
        raise PolicyError(
            "POLICY_UNSUPPORTED",
            "conformal certificate has no threshold",
            status_code=409,
        )
    return {
        name: "conformal"
        for name, decision in decisions.items()
        if float(model.predict_error(decision)) > float(threshold)
    }


def _apply_budget_abstentions(
    abstentions: dict[str, str],
    usage: dict[str, Any],
    policy: Policy | None,
    decisions: dict[str, Any],
) -> None:
    """Помечает решения, если фактическая цена/задержка превысили бюджет."""
    if policy is None:
        return
    if (
        policy.max_cost_units is not None
        and float(usage.get("cost_units") or 0.0) > policy.max_cost_units
    ):
        for name in decisions:
            abstentions.setdefault(name, "cost_budget")
    if policy.max_cost_usd is not None:
        cost_usd = usage.get("cost_usd")
        if cost_usd is None or float(cost_usd) > policy.max_cost_usd:
            for name in decisions:
                abstentions.setdefault(name, "cost_budget")
    if (
        policy.latency_ms is not None
        and float(usage.get("latency_ms") or 0.0) > policy.latency_ms
    ):
        for name in decisions:
            abstentions.setdefault(name, "latency")


def _policy_error(exc: PolicyError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": str(exc)}},
    )


def _usage_with_abstentions(
    usage: dict[str, Any] | None, abstentions: dict[str, str]
) -> dict[str, Any] | None:
    result = dict(usage or {})
    if abstentions:
        result["abstained"] = sorted(abstentions)
        result["abstentions"] = dict(abstentions)
    return result or None


def _local_engine() -> Any | None:
    for candidate in (backend, getattr(backend, "primary", None)):
        engine = getattr(candidate, "engine", None)
        if engine is not None and hasattr(engine, "info"):
            return engine
    return None


def _drift_options() -> tuple[float, int]:
    """Порог ECE и минимум примеров для дрейф-монитора из окружения."""
    threshold = DEFAULT_DRIFT_ECE
    raw = os.environ.get("DECISION_DRIFT_ECE")
    if raw is not None and raw.strip():
        try:
            value = float(raw)
        except ValueError:
            logger.warning("DECISION_DRIFT_ECE is not a number; using default")
        else:
            if 0.0 <= value <= 1.0:
                threshold = value
            else:
                logger.warning("DECISION_DRIFT_ECE is outside [0, 1]; using default")
    min_examples = DEFAULT_DRIFT_MIN_EXAMPLES
    try:
        min_examples = parse_dim(
            "DECISION_DRIFT_MIN_EXAMPLES",
            os.environ.get("DECISION_DRIFT_MIN_EXAMPLES"),
            default=DEFAULT_DRIFT_MIN_EXAMPLES,
            lo=1,
            hi=1000,
        )
    except RuntimeError:
        logger.warning(
            "DECISION_DRIFT_MIN_EXAMPLES is not a valid int in [1, 1000]; using default"
        )
    return threshold, min_examples


def _calibration_payload(engine: Any | None) -> dict[str, Any] | None:
    """Статус калибровки по вопросам: n, ECE, gate и признак переобучения.

    ``state``, примеры и имена вопросов вне паков не отдаются: только
    агрегаты по известным вопросам, число «распакованных» feedback-вопросов
    и порог, который реально применяет каскад (``None`` — выключено).
    """
    counters = next(
        (
            candidate
            for candidate in (backend, getattr(backend, "primary", None))
            if candidate is not None and hasattr(candidate, "example_counts")
        ),
        None,
    )
    counts = getattr(counters, "example_counts", {}) if counters is not None else {}
    if callable(counts):
        counts = counts()
    if not isinstance(counts, dict):
        counts = {}
    few_shot = getattr(counters, "few_shot_questions", None)
    trained = set(few_shot) if few_shot is not None else None
    threshold = getattr(counters, "few_shot_n", None)
    if threshold is not None:
        try:
            threshold = int(threshold)
        except (TypeError, ValueError):
            threshold = None
    catalog = engine.catalog() if engine is not None and hasattr(engine, "catalog") else []
    entries: dict[str, dict[str, Any]] = {}
    known = set()
    for item in catalog:
        name = str(item.get("name"))
        known.add(name)
        entries[name] = {
            "examples": int(counts.get(name, 0)),
            "ece": item.get("ece"),
            "gate": item.get("gate"),
            "retrained": (name in trained) if trained is not None else None,
        }
    extra = [name for name in counts if str(name) not in known]
    if not entries and not extra:
        return None
    ece_threshold, min_examples = _drift_options()
    collector = getattr(counters, "feedback_examples", None)
    drift = None
    if callable(collector):
        try:
            drift = drift_report(
                collector(),
                known=known,
                ece_threshold=ece_threshold,
                min_examples=min_examples,
            )
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            # Дрейф — диагностика: его сбой не должен ломать /v1/stats.
            logger.warning("drift report failed: %s", type(exc).__name__)
    return {
        "questions": dict(sorted(entries.items())),
        "retraining_threshold": threshold,
        "drift": drift,
        "unpacked": {
            "questions": len(extra),
            "examples": sum(int(counts[name]) for name in extra),
            "retrained": (
                sum(1 for name in extra if str(name) in trained)
                if trained is not None
                else None
            ),
        },
    }


def _stats_payload() -> dict[str, Any]:
    engine = _local_engine()
    cache = None
    packs = None
    if engine is not None:
        info = engine.info()
        cache = info.get("heads_cache")
        heads = info.get("heads") or []
        packs = {
            "loaded": len(heads),
            "trained": sum(1 for head in heads if head.get("trained")),
        }
    return stats.snapshot(
        cache=cache, packs=packs, calibration=_calibration_payload(engine)
    )


def _billable_model(candidate: Any) -> str | None:
    """Модель, за вызовы которой платят: внешний бэкенд или fallback каскада."""
    if isinstance(candidate, HttpSystemOneBackend):
        return candidate.name
    fallback = getattr(candidate, "fallback", None)
    if fallback is None:
        return None
    nested = _billable_model(fallback)
    if nested is not None:
        return nested
    name = getattr(fallback, "name", None)
    return name if isinstance(name, str) and name else None


def _provider_calls(candidate: Any, usage: dict[str, Any]) -> int:
    """Сколько внешних вызовов сделал бэкенд на этот результат.

    Протокол SystemOne не батчится: каскад делает один вызов fallback на
    состояние, прямой HTTP-бэкенд — один вызов на ``decide``. Цена таблицы
    задана за вызов, поэтому считать по числу эскалированных вопросов нельзя.
    """
    if isinstance(candidate, HttpSystemOneBackend):
        return 1
    if isinstance(candidate, CascadeBackend):
        escalated = usage.get("escalated")
        return (
            1
            if isinstance(escalated, int)
            and not isinstance(escalated, bool)
            and escalated > 0
            else 0
        )
    return 0


def _cost_usd(
    candidate: Any,
    pricing: PriceTable | None,
    route: str,
    calls: int,
) -> float | None:
    """Фактическая цена вызовов по таблице; ``None`` — цена неизвестна."""
    if calls <= 0:
        return 0.0 if route in {"local", "transferred", "option_scoring"} else None
    model = _billable_model(candidate)
    if pricing is None or model is None:
        return None
    price = pricing.price(model)
    if price is None:
        return None
    return round(price * calls, 8)


def _validate_cost_budget(
    policy: Policy | None,
    candidate: Any,
    pricing: PriceTable | None,
) -> None:
    """``max_cost_usd`` без цены внешней модели проверить нельзя."""
    if policy is None or policy.max_cost_usd is None:
        return
    model = _billable_model(candidate)
    if model is None:
        return
    if pricing is None or pricing.price(model) is None:
        raise PolicyError(
            "POLICY_UNSUPPORTED",
            "policy.max_cost_usd requires DECISION_PRICE_TABLE with a price "
            f"for the external model {model!r}",
            status_code=409,
        )


def _decorate_usage(
    usage: dict[str, Any] | None,
    decisions: int,
    elapsed_ms: float,
    provider_calls: int | None = None,
) -> dict[str, Any]:
    """Добавляет route/cost_units/cost_usd/latency_ms к usage бэкенда."""
    raw = usage or {}
    # Маршрут бэкенда (option_scoring) читаем до очистки: ``route`` — поле
    # синхронного слоя, и чужое значение не должно пережить ответ.
    backend_route = raw.get("route")
    # Пометки отказа и цену считаем сами, а не эхо внешнего бэкенда; поля
    # внутри ``usage.fallback`` тоже недоверенные.
    result = strip_server_usage(raw) or {}
    raw_escalated = result.get("escalated")
    escalated = (
        raw_escalated
        if isinstance(raw_escalated, int)
        and not isinstance(raw_escalated, bool)
        and raw_escalated >= 0
        else 0
    )
    if isinstance(backend, CascadeBackend):
        if escalated == 0:
            route = "local"
        elif escalated >= decisions:
            route = "fallback"
        else:
            route = "mixed"
    elif isinstance(backend, HttpSystemOneBackend):
        route = "fallback"
    else:
        route = "local"
    if route == "local" and backend_route == "option_scoring":
        route = "option_scoring"
    elif route == "local" and result.get("transferred"):
        route = "transferred"
    result["route"] = route
    calls = (
        provider_calls
        if provider_calls is not None
        else _provider_calls(backend, result)
    )
    price_per_call = getattr(backend, "price_per_call_usd", None)
    if price_per_call is not None and calls > 0:
        # Benefit получает C из таблицы: считаем деньги по вызовам, а не по
        # вопросам, иначе cost_units разойдётся с фактическим счётом.
        result["cost_units"] = round(float(price_per_call) * calls, 8)
    else:
        per_call = float(getattr(backend, "escalation_cost", 0.0) or 0.0)
        result["cost_units"] = round(per_call * escalated, 6)
    cost_usd = _cost_usd(backend, price_table, route, calls)
    if cost_usd is not None:
        result["cost_usd"] = cost_usd
    result["latency_ms"] = round(elapsed_ms, 3)
    return result


def _explain_payload(
    state: str,
    questions: dict[str, QuestionSpec],
    decisions: dict[str, Any],
) -> dict[str, Explanation] | None:
    """Объяснения локальных решений; у внешнего/каскадного бэкенда их нет.

    Объяснение — вспомогательное: его сбой не должен ломать само решение.
    """
    if not isinstance(backend, LocalHeadsBackend):
        return None
    explain = getattr(backend.engine, "explain", None)
    if not callable(explain):
        return None
    try:
        payload = explain(state, questions, decisions) or None
        if not payload:
            return None
        # Валидируем здесь же: кривое объяснение не должно ронять ответ 500.
        return {
            name: Explanation.model_validate(entry)
            for name, entry in payload.items()
        }
    except Exception as exc:  # noqa: BLE001 — объяснение вспомогательное
        # Только класс: сообщение может содержать пользовательский текст.
        logger.warning("explain failed: %s", type(exc).__name__)
        return None


@app.post(
    "/decisions", response_model=DecisionResponse, response_model_exclude_none=True
)
def create_decisions(req: DecisionRequest) -> DecisionResponse | JSONResponse:
    """Оценивает все вопросы параллельно одним прогоном энкодера + голов."""
    try:
        validate_policy(req.policy)
        _validate_cost_budget(req.policy, backend, price_table)
    except PolicyError as exc:
        return _policy_error(exc)
    requested = requested_modalities(images=req.images, videos=req.videos)
    missing = missing_modalities(requested, backend.capabilities.modalities)
    if missing:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "MODALITY_NOT_SUPPORTED",
                    "message": (
                        f"backend {backend.name!r} does not support "
                        f"{sorted(missing)}"
                    ),
                    "supported": sorted(backend.capabilities.modalities),
                    "requested": sorted(requested),
                }
            },
        )
    started = time.perf_counter()
    specs = _to_specs(req.questions)
    try:
        result = backend.decide(
            req.state,
            specs,
            images=req.images,
            videos=req.videos,
            media_kwargs=req.media_kwargs.model_dump() if req.media_kwargs else None,
        )
    except UntrainedDecisionError as exc:
        return _untrained_response(exc)
    except MediaValidationError as exc:
        logger.warning("media validation failed: %s", exc)
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "MEDIA_INVALID",
                    "message": "media is invalid or outside the allowed root",
                }
            },
        )
    except RemoteBackendError as exc:
        return _backend_unavailable(exc)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    try:
        abstentions = _abstentions(result.decisions, req.policy)
    except PolicyError as exc:
        return _policy_error(exc)
    usage = _decorate_usage(result.usage, len(result.decisions), elapsed_ms)
    _apply_budget_abstentions(abstentions, usage, req.policy, result.decisions)
    response_usage = _usage_with_abstentions(usage, abstentions)
    stats.observe(result.decisions, usage, abstentions)
    metrics.observe_decisions(result.decisions, usage.get("trained"))
    decision_id = _new_decision_id()
    _record_decision(
        decision_id,
        req.questions,
        result.decisions,
        response_usage or {},
        usage.get("trained"),
        req.state,
        req.policy,
    )
    return DecisionResponse(
        schema_version=SCHEMA_VERSION,
        decision_id=decision_id,
        decisions=result.decisions,
        trained=usage.get("trained"),
        usage=response_usage,
        explanations=(
            _explain_payload(req.state, specs, result.decisions)
            if req.explain
            else None
        ),
    )


@app.post(
    "/decisions/batch",
    response_model=BatchDecisionResponse,
    response_model_exclude_none=True,
)
def create_decisions_batch(req: BatchDecisionRequest) -> BatchDecisionResponse | JSONResponse:
    """Батч: все состояния и вопросы за один вызов энкодера (внутри — батчами)."""
    try:
        validate_policy(req.policy)
        _validate_cost_budget(req.policy, backend, price_table)
    except PolicyError as exc:
        return _policy_error(exc)
    started = time.perf_counter()
    try:
        backend_results = backend.decide_many(req.states, _to_specs(req.questions))
    except UntrainedDecisionError as exc:
        return _untrained_response(exc)
    except RemoteBackendError as exc:
        return _backend_unavailable(exc)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    decision_ids = [_new_decision_id() for _ in backend_results]
    abstentions: dict[str, str] = {}
    merged_usage = {
        "trained": _batch_trained([result.usage for result in backend_results]),
        "escalated": sum(
            value
            for result in backend_results
            if isinstance((value := result.usage.get("escalated")), int)
            and not isinstance(value, bool)
            and value >= 0
        ),
        "fallback": next(
            (
                result.usage["fallback"]
                for result in backend_results
                if isinstance(result.usage.get("fallback"), dict)
            ),
            None,
        ),
        "transferred": sum(
            value
            for result in backend_results
            if isinstance((value := result.usage.get("transferred")), int)
            and not isinstance(value, bool)
            and value >= 0
        ),
        "route": next(
            (
                usage["route"]
                for result in backend_results
                if isinstance((usage := result.usage), dict)
                and usage.get("route") == "option_scoring"
            ),
            None,
        ),
    }
    if not merged_usage.get("transferred"):
        merged_usage.pop("transferred", None)
    usage = _decorate_usage(
        merged_usage,
        sum(len(result.decisions) for result in backend_results),
        elapsed_ms,
        provider_calls=sum(
            _provider_calls(backend, result.usage) for result in backend_results
        ),
    )
    # Бюджет в долларах — на весь batch: сумма по состояниям может превысить
    # max_cost_usd, хотя каждое состояние по отдельности в него укладывается.
    batch_cost_exceeded = (
        req.policy is not None
        and req.policy.max_cost_usd is not None
        and usage.get("cost_usd") is not None
        and float(usage["cost_usd"]) > req.policy.max_cost_usd
    )
    for decision_id, result, state in zip(decision_ids, backend_results, req.states):
        try:
            result_abstentions = _abstentions(result.decisions, req.policy)
        except PolicyError as exc:
            return _policy_error(exc)
        result_usage = _decorate_usage(
            result.usage, len(result.decisions), elapsed_ms
        )
        _apply_budget_abstentions(
            result_abstentions, result_usage, req.policy, result.decisions
        )
        if batch_cost_exceeded:
            for name in result.decisions:
                result_abstentions.setdefault(name, "cost_budget")
        abstentions.update(result_abstentions)
        stats.observe(result.decisions, result_usage, result_abstentions)
        metrics.observe_decisions(result.decisions, result.usage.get("trained"))
        _record_decision(
            decision_id,
            req.questions,
            result.decisions,
            _usage_with_abstentions(result_usage, result_abstentions) or {},
            result.usage.get("trained"),
            state,
            req.policy,
        )
    return BatchDecisionResponse(
        schema_version=SCHEMA_VERSION,
        decision_ids=decision_ids,
        results=[result.decisions for result in backend_results],
        trained=_batch_trained([result.usage for result in backend_results]),
        usage=_usage_with_abstentions(usage, abstentions),
    )


@app.post("/decisions/batch/jobs", status_code=202, response_model=None)
def create_batch_job(req: AsyncBatchRequest) -> dict[str, Any] | JSONResponse:
    """Поставить большой batch в очередь и сразу вернуть ``job_id``.

    Задание живёт в памяти процесса, ограничено ``DECISION_ASYNC_MAX_JOBS`` и
    TTL ``DECISION_ASYNC_TTL_SECONDS``; ``state`` в статус и результат не
    попадает.
    """
    try:
        return jobs.submit(req.states, _to_specs(req.questions), backend)
    except JobQueueFull as exc:
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": "60"},
            content={"error": {"code": "JOB_QUEUE_FULL", "message": str(exc)}},
        )
    except ValueError as exc:
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "REQUEST_INVALID", "message": str(exc)}},
        )


@app.get("/decisions/batch/jobs/{job_id}", response_model=None)
def get_batch_job(job_id: str) -> dict[str, Any] | JSONResponse:
    """Статус задания: ``queued``/``running``/``done``/``failed`` + результаты."""
    payload = jobs.get(job_id)
    if payload is None:
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "JOB_NOT_FOUND", "message": "unknown job"}},
        )
    return payload


@app.delete("/v1/decisions/{decision_id}", response_model=None)
def delete_decision(decision_id: str, request: Request) -> Response | JSONResponse:
    """Удаляет аудит-запись по ``decision_id`` (TTL-очистка не отменяется)."""
    token = os.environ.get("DECISION_STATS_TOKEN", "").strip()
    if token and not _bearer_ok(request, token):
        return JSONResponse(
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
            content={
                "error": {
                    "code": "UNAUTHORIZED",
                    "message": "admin token is required",
                }
            },
        )
    if len(decision_id) > 64:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "code": "DECISION_NOT_FOUND",
                    "message": "decision_id is unknown or already deleted",
                }
            },
        )
    if not decision_log.enabled:
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "code": "DECISION_LOG_DISABLED",
                    "message": "DECISION_DECISION_LOG is not configured",
                }
            },
        )
    if not decision_log.delete(decision_id):
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "code": "DECISION_NOT_FOUND",
                    "message": "decision_id is unknown or already deleted",
                }
            },
        )
    return Response(status_code=204)


def _feedback_body_hash(req: FeedbackRequest) -> str:
    payload = req.model_dump(exclude={"idempotency_key"}, mode="json")
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _feedback_cached(
    key: str, body_hash: str
) -> tuple[FeedbackResponse | None, bool]:
    """Возвращает (ответ, конфликт): тот же ключ с другим телом — 409."""
    now = time.monotonic()
    with _feedback_cache_lock:
        item = _feedback_cache.get(key)
        if item is None:
            return None, False
        created, stored_hash, response = item
        if now - created > _FEEDBACK_CACHE_TTL:
            _feedback_cache.pop(key, None)
            return None, False
        _feedback_cache.move_to_end(key)
        if stored_hash != body_hash:
            return None, True
        return response, False


def _cache_feedback(key: str, body_hash: str, response: FeedbackResponse) -> None:
    with _feedback_cache_lock:
        _feedback_cache[key] = (time.monotonic(), body_hash, response)
        _feedback_cache.move_to_end(key)
        while len(_feedback_cache) > _FEEDBACK_CACHE_MAX:
            _feedback_cache.popitem(last=False)


def _examples_from_items(
    items: list[FeedbackItem],
) -> tuple[list[FeedbackExample] | None, JSONResponse | None]:
    examples: list[FeedbackExample] = []
    seen: set[tuple[str, str]] = set()
    entries = decision_log.get_many([item.decision_id for item in items])
    for item in items:
        entry = entries.get(item.decision_id)
        if entry is None:
            return None, JSONResponse(
                status_code=404,
                content={
                    "error": {
                        "code": "DECISION_NOT_FOUND",
                        "message": "decision_id is unknown or already deleted",
                    }
                },
            )
        if decision_log.is_expired(entry):
            return None, JSONResponse(
                status_code=410,
                content={
                    "error": {
                        "code": "DECISION_EXPIRED",
                        "message": "decision_id is older than the audit TTL",
                    }
                },
            )
        decisions = entry.get("decisions")
        if not isinstance(decisions, dict) or not decisions:
            return None, JSONResponse(
                status_code=422,
                content={
                    "error": {
                        "code": "DECISION_LOG_INVALID",
                        "message": "audit entry has no decisions",
                    }
                },
            )
        question = item.question
        if question is None:
            if len(decisions) != 1:
                return None, JSONResponse(
                    status_code=422,
                    content={
                        "error": {
                            "code": "QUESTION_REQUIRED",
                            "message": "decision has several questions; pass question explicitly",
                        }
                    },
                )
            question = next(iter(decisions))
        if question not in decisions:
            return None, JSONResponse(
                status_code=422,
                content={
                    "error": {
                        "code": "INVALID_QUESTION",
                        "message": f"question {question!r} is not in the audit entry",
                    }
                },
            )
        key = (item.decision_id, question)
        if key in seen:
            continue
        seen.add(key)
        try:
            decision = answer_to_result(decisions[question])
        except (TypeError, ValueError) as exc:
            return None, JSONResponse(
                status_code=422,
                content={
                    "error": {
                        "code": "DECISION_LOG_INVALID",
                        "message": f"audit decision cannot be parsed: {exc}",
                    }
                },
            )
        examples.append(
            FeedbackExample(
                question=question,
                decision=decision,
                correct=item.correct,
            )
        )
    return examples, None


@app.post(
    "/v1/feedback", response_model=FeedbackResponse, response_model_exclude_none=True
)
def submit_feedback(req: FeedbackRequest) -> FeedbackResponse | JSONResponse:
    """Размеченные примеры решений -> few-shot дообучение риск-модели под вопрос.

    Транспорт примеров для риск-модели (``add_examples`` риск-каскада): клиент
    повторяет решение, которое отдал сервис, и говорит, было ли оно верным.
    Пример относится к вопросу по его имени — тому же, что в запросе решений.
    Достигнув ``DECISION_RISK_FEW_SHOT_N`` примеров, каскад переобучает
    риск-модель вопроса (схема {чужие строки + свои}) и применяет её к нему же;
    hard gate при этом не ослабляется.

    В ответе по каждому вопросу: ``examples`` — сколько примеров накоплено после
    запроса, ``reference`` — сколько чужих строк (примеров других вопросов)
    ушло в обучение. ``reference = 0`` — вырожденный режим «только свои»: он
    измерен и хуже, пока своих примеров мало (см. docs/risk-aware-cascade.md),
    поэтому копить примеры лучше по нескольким вопросам.

    Benefit-каскад (``DECISION_CASCADE_POLICY=benefit``) использует тот же
    транспорт иначе: он не переобучает модель, а уточняет точность внешней
    модели по вопросу ``q`` — только для решений, которые действительно ушли
    наружу (ответы локальных голов ``q`` не меняют). По вопросу в ответе
    приходит обновлённая ``remote_accuracy``.

    Отвечает ``409 FEEDBACK_UNSUPPORTED``, если бэкенд не принимает обратную
    связь: каскад не выбран, риск-вариант с few-shot выключен
    (``DECISION_RISK_FEW_SHOT_N`` < 2), это обычный порог уверенности или
    conformal-каскад с фиксированным сертификатом.
    """
    body_hash = _feedback_body_hash(req) if req.idempotency_key else ""
    if req.idempotency_key:
        cached, conflict = _feedback_cached(req.idempotency_key, body_hash)
        if conflict:
            return JSONResponse(
                status_code=409,
                content={
                    "error": {
                        "code": "IDEMPOTENCY_CONFLICT",
                        "message": "idempotency_key was used with a different body",
                    }
                },
            )
        if cached is not None:
            return cached
    if req.items is not None and not decision_log.enabled:
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "code": "DECISION_LOG_DISABLED",
                    "message": "feedback by decision_id requires DECISION_DECISION_LOG",
                }
            },
        )
    if not backend.capabilities.accepts_feedback:
        return _feedback_unsupported()
    add_examples = getattr(backend, "add_examples", None)
    if not callable(add_examples):
        return _feedback_unsupported()
    if req.items is not None:
        examples, error = _examples_from_items(req.items)
        if error is not None:
            return error
    else:
        examples = req.examples or []
    grouped: dict[str, list[FeedbackExample]] = {}
    for example in examples:
        grouped.setdefault(example.question, []).append(example)
    # ``example_counts`` — снимок до этого запроса: из него и получаем «после»
    counts = getattr(backend, "example_counts", {})
    reference_rows = getattr(backend, "reference_rows", None)
    remote_accuracy_for = getattr(backend, "remote_accuracy_for", None)
    reports: list[FeedbackQuestionReport] = []
    for question, examples in grouped.items():
        # чужие строки считаем до приёма примеров: ровно они уйдут в обучение
        n_reference = 0
        if callable(reference_rows):
            features, _labels = reference_rows(question)
            n_reference = 0 if features is None else len(features)
        try:
            retrained = add_examples(
                question,
                [example.decision for example in examples],
                [example.correct for example in examples],
            )
        except FeedbackLimitError as exc:
            return JSONResponse(
                status_code=422,
                content={
                    "error": {
                        "code": "FEEDBACK_LIMIT_EXCEEDED",
                        "message": str(exc),
                    }
                },
            )
        except sqlite3.OperationalError as exc:
            logger.warning("feedback journal is busy: %s", exc)
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "code": "FEEDBACK_STORE_BUSY",
                        "message": (
                            "feedback journal is busy (another process holds "
                            "the SQLite lock); retry the request"
                        ),
                    }
                },
            )
        # Копилку читаем после приёма: benefit-каскад считает не все присланные
        # примеры, а только те, что относятся к ответам внешней модели.
        after_counts = getattr(backend, "example_counts", {})
        reports.append(
            FeedbackQuestionReport(
                question=question,
                accepted=len(examples),
                examples=int(
                    after_counts.get(question, int(counts.get(question, 0)) + len(examples))
                ),
                reference=n_reference,
                retrained=retrained is not None,
                remote_accuracy=(
                    float(remote_accuracy_for(question))
                    if callable(remote_accuracy_for)
                    else None
                ),
            )
        )
    stats.observe_feedback(reports)
    response = FeedbackResponse(
        accepted=sum(report.accepted for report in reports), questions=reports
    )
    if req.idempotency_key:
        _cache_feedback(req.idempotency_key, body_hash, response)
    return response


def _bearer_ok(request: Request, token: str) -> bool:
    provided = request.headers.get("authorization", "")
    return hmac.compare_digest(
        provided.encode("utf-8", "replace"),
        f"Bearer {token}".encode(),
    )


@app.get("/v1/stats", response_model=None)
def get_stats(request: Request) -> dict[str, Any] | JSONResponse:
    """Агрегаты процесса: решения, отказы, маршруты, фидбэк, кэш.

    ``DECISION_STATS_TOKEN`` включает bearer-проверку; без переменной эндпоинт
    открыт, как и остальной локальный сервис.
    """
    token = os.environ.get("DECISION_STATS_TOKEN", "").strip()
    if token and not _bearer_ok(request, token):
        return JSONResponse(
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
            content={
                "error": {
                    "code": "UNAUTHORIZED",
                    "message": "stats token is required",
                }
            },
        )
    return _stats_payload()


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness: процесс жив и event loop отвечает. Зависимости не проверяются."""
    return {"status": "ok", "version": __version__}


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    """Метрики Prometheus: запросы, латентность, решения, готовность.

    Эндпоинт не учитывается в собственных метриках (иначе скрейпер раздувал бы
    счётчик запросов). Формат — Prometheus text 0.0.4.
    """
    return Response(
        content=metrics.render(),
        media_type=metrics.CONTENT_TYPE_LATEST,
    )


@app.get("/ready")
def ready() -> JSONResponse:
    """Readiness: бэкенд действительно может обслуживать решения.

    Для локального бэкенда это загруженный энкодер и читаемые головы (при
    ``DECISION_UNTRAINED=refuse`` — хотя бы один пак); для каскада — готовность
    primary, а недоступный fallback отмечается как ``degraded``. Ответ 503, пока
    сервис не готов, — балансировщик не должен слать на него трафик.
    """
    report = backend_readiness(backend)
    report.setdefault("backend", backend.name)
    report["version"] = __version__
    metrics.set_ready(bool(report.get("ready")))
    if "heads_loaded" in report:
        metrics.set_heads_loaded(int(report["heads_loaded"]))
    return JSONResponse(
        status_code=200 if report.get("ready") else 503,
        content=report,
    )


def _question_catalog(backend: Backend) -> list[dict[str, Any]]:
    """Каталог вопросов локального движка; у внешнего бэкенда — пустой."""
    describe = getattr(backend, "catalog", None)
    if callable(describe):
        return describe()
    engine = getattr(backend, "engine", None)
    describe = getattr(engine, "catalog", None)
    if callable(describe):
        return describe()
    primary = getattr(backend, "primary", None)
    if primary is not None:
        return _question_catalog(primary)
    return []


CONSOLE_HTML = Path(__file__).with_name("console.html")


@app.get("/console", response_class=HTMLResponse, include_in_schema=False)
def console() -> str:
    """Локальная HTML-консоль: форма -> /decisions, без внешних ресурсов."""
    return CONSOLE_HTML.read_text(encoding="utf-8")


@app.get("/v1/questions")
def get_questions() -> dict[str, Any]:
    """Имена вопросов, подписи, паки, размер обратной связи, ECE и гейт.

    Не отдаёт ``state``, примеры и пути к чекпоинтам — только агрегаты.
    """
    return {"questions": _question_catalog(backend)}


@app.get("/info")
def get_info() -> dict[str, Any]:
    """Конфигурация сервиса: бэкенд, модальности, головы и применённые настройки."""
    return {
        "version": __version__,
        "backend": backend.name,
        "modalities": sorted(backend.capabilities.modalities),
        # принимает ли бэкенд обратную связь (few-shot риск-модели, /v1/feedback)
        "accepts_feedback": backend.capabilities.accepts_feedback,
        "engine": _engine_info(backend),
        # что реально применилось (device/dtype/обрезка/паки) — после разбора env
        "config": _effective_config(backend),
        # цены внешних моделей за вызов; null — таблица не задана
        "pricing": price_table.as_dict() if price_table is not None else None,
        # локальные медиа: ffmpeg нужен, если видео объявлено модальностью
        "media": {
            "ffmpeg": _ffmpeg_status(),
            "video": VIDEO_MODALITY in backend.capabilities.modalities,
        },
    }


@app.post("/v1/systemone", response_model=SystemOneResponse)
def create_systemone_decisions(
    req: SystemOneRequest,
    response: Response,
) -> SystemOneResponse | JSONResponse:
    """Стандартный протокол Jev/SystemOne: state + типизированные вопросы -> ответы.

    Неподдерживаемая бэкендом модальность (например, изображения на текстовом
    локальном бэкенде) отклоняется типизированной ошибкой до исполнения.
    """
    try:
        validate_policy(req.policy)
        _validate_cost_budget(req.policy, backend, price_table)
    except PolicyError as exc:
        return _policy_error(exc)
    requested = requested_modalities(images=req.images, videos=req.videos)
    missing = missing_modalities(requested, backend.capabilities.modalities)
    if missing:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "MODALITY_NOT_SUPPORTED",
                    "message": (
                        f"backend {backend.name!r} does not support "
                        f"{sorted(missing)}"
                    ),
                    "supported": sorted(backend.capabilities.modalities),
                    "requested": sorted(requested),
                }
            },
        )
    try:
        specs = systemone_to_specs(req.questions)
    except ValueError as exc:
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "INVALID_QUESTION", "message": str(exc)}},
        )
    started = time.perf_counter()
    try:
        result = backend.decide(
            req.state,
            specs,
            images=req.images,
            videos=req.videos,
            media_kwargs=req.media_kwargs.model_dump() if req.media_kwargs else None,
        )
    except UntrainedDecisionError as exc:
        return _untrained_response(exc)
    except MediaValidationError as exc:
        logger.warning("media validation failed: %s", exc)
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "MEDIA_INVALID",
                    "message": "media is invalid or outside the allowed root",
                }
            },
        )
    except RemoteBackendError as exc:
        return _backend_unavailable(exc)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    try:
        abstentions = _abstentions(result.decisions, req.policy)
    except PolicyError as exc:
        return _policy_error(exc)
    usage = _decorate_usage(result.usage, len(result.decisions), elapsed_ms)
    _apply_budget_abstentions(abstentions, usage, req.policy, result.decisions)
    response_usage = _usage_with_abstentions(usage, abstentions) or {}
    stats.observe(result.decisions, usage, abstentions)
    answers = {
        name: result_to_answer_model(decision)
        for name, decision in result.decisions.items()
    }
    metrics.observe_decisions(result.decisions, usage.get("trained"))
    decision_id = _new_decision_id()
    _record_decision(
        decision_id,
        req.questions,
        result.decisions,
        response_usage,
        usage.get("trained"),
        req.state,
        req.policy,
    )
    response.headers["X-Decision-Id"] = decision_id
    return SystemOneResponse(
        model=backend.name,
        answers=answers,
        usage=response_usage,
    )