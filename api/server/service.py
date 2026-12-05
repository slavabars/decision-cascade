"""Сервис принятия решений: state + вопросы -> типизированные ответы.

Головы кэшируются по подписи набора вопросов и переиспользуются между
запросами; веса могут подгружаться из чекпоинтов. Кэш признаков избавляет
от повторного прогона энкодера по неизменному состоянию.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from src import tracing
from src.decision_head.heads import (
    CHOICE_HEADS,
    DecisionHeads,
    build_option_embeddings,
)
from src.encoder.base import StateEncoder
from src.encoder.vision import VisionEncoder
from src.errors import MediaValidationError, UntrainedDecisionError
from src.explain import option_scores, rank_neighbors
from src.heads_index import SharedHeadsIndex
from src.media.video import FfmpegUnavailableError
from src.question_router import ROUTER_MODES, route_questions
from src.sampler.parallel import sample_decisions
from src.sampler.questions import (
    QuestionSpec,
    build_prompt,
    questions_signature,
    spec_from_dict,
    spec_to_dict,
    template_signature,
)
from src.schemas import DecisionResult

logger = logging.getLogger("decision.service")

FEATURE_DIM = 64
DEFAULT_CHECKPOINT_DIR = "checkpoints"
DEFAULT_MEDIA_WEIGHT = 0.5
TEXT_MODALITY = "text"
#: Сколько примеров пака максимум читать для explain и сколько соседей отдавать.
EXPLAIN_MAX_SOURCE = 500
EXPLAIN_NEIGHBORS = 5
EXPLAIN_MAX_NEIGHBORS = 20
IMAGE_MODALITY = "image"
VIDEO_MODALITY = "video"

# Политика поведения на необученных головах:
#   allow    — отдаём решения (в ответе видно ``trained: false``);
#   refuse   — отклоняем запрос (API отвечает 409 UNTRAINED_HEADS);
#   fallback — сигналим каскаду эскалировать во внешнюю модель (без каскада — как refuse).
UNTRAINED_POLICIES = ("allow", "refuse", "fallback")


class HashStateEncoder:
    """Детерминированный fallback-энкодер: bag-of-токенов по хэшам."""

    def __init__(self, dim: int = FEATURE_DIM):
        self.dim = dim

    def encode(self, states: list[str]) -> Tensor:
        features = torch.zeros(len(states), self.dim)
        for row, text in enumerate(states):
            for token in text.lower().split():
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).hexdigest()
                features[row, int(digest, 16) % self.dim] += 1.0
            norm = features[row].norm()
            if norm > 0:
                features[row] /= norm
        return features


class DecisionService:
    def __init__(
        self,
        encoder: StateEncoder | None = None,
        dim: int = FEATURE_DIM,
        seed: int = 0,
        checkpoint_dir: str | Path | None = None,
        cache_size: int = 256,
        heads_cache_size: int = 64,
        vision_encoder: VisionEncoder | None = None,
        untrained_policy: str = "allow",
        choice_head: str = "linear",
        question_router: str = "off",
        question_router_threshold: float = 0.9,
        decision_threshold: float | None = None,
        heads_index: SharedHeadsIndex | None = None,
    ):
        self.encoder = encoder or HashStateEncoder(dim)
        self.dim = dim
        self.seed = seed
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.cache_size = max(0, cache_size)
        self.heads_cache_size = max(1, heads_cache_size)
        self.vision_encoder = vision_encoder
        #: Общий между worker-процессами индекс выбора чекпоинта (опционально).
        self._heads_index = heads_index
        policy = str(untrained_policy).strip().lower()
        if policy not in UNTRAINED_POLICIES:
            raise ValueError(
                f"untrained_policy must be one of {UNTRAINED_POLICIES}, "
                f"got {untrained_policy!r}"
            )
        self.untrained_policy = policy
        mode = str(choice_head).strip().lower()
        if mode not in CHOICE_HEADS:
            raise ValueError(
                f"choice_head must be one of {CHOICE_HEADS}, got {choice_head!r}"
            )
        self.choice_head = mode
        self.question_router = str(question_router).strip().lower()
        if self.question_router not in ROUTER_MODES:
            raise ValueError(
                "question_router must be one of "
                f"{ROUTER_MODES}, got {self.question_router!r}"
            )
        try:
            self.question_router_threshold = float(question_router_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "question_router_threshold must be a number, "
                f"got {question_router_threshold!r}"
            ) from exc
        if not 0.0 <= self.question_router_threshold <= 1.0:
            raise ValueError(
                "question_router_threshold must be in [0, 1], "
                f"got {self.question_router_threshold}"
            )
        self._heads_cache: OrderedDict[str, DecisionHeads] = OrderedDict()
        self._trained: dict[str, bool] = {}
        #: Откуда загружены головы (путь к паку) — для ``/info`` и диагностики.
        self._sources: dict[str, str] = {}
        self._feature_cache: OrderedDict[str, Tensor] = OrderedDict()
        #: Кэш размеченных примеров пака для explain: (features, labels).
        self._neighbor_cache: OrderedDict[str, tuple[Tensor, list[Any]]] = (
            OrderedDict()
        )
        #: Порог уверенности для справки в explain (None — каскад не настроен).
        self.decision_threshold = decision_threshold
        #: Был ли выполнен прогрев чекпоинтов (нужно ``readiness``: отличить
        #: «голов нет» от «головы не читаются»).
        self._warmup_done = False
        # Эндпоинты синхронные и обслуживаются threadpool'ом FastAPI, поэтому
        # общие кэши (головы и признаков) прикрываем блокировкой.
        self._lock = threading.RLock()

    @property
    def modalities(self) -> frozenset[str]:
        """Модальности входа, которые сервис способен обработать."""
        supported = {TEXT_MODALITY}
        if self.vision_encoder is not None:
            supported |= set(
                getattr(
                    self.vision_encoder,
                    "modalities",
                    {IMAGE_MODALITY, VIDEO_MODALITY},
                )
            )
        return frozenset(supported)

    @staticmethod
    def _heads_key(dim: int, questions: dict[str, QuestionSpec]) -> str:
        return f"{dim}:{questions_signature(questions)}"

    def _trim_heads_cache(self) -> None:
        """Держит кэш голов в пределах лимита; вызывается под ``self._lock``."""
        while len(self._heads_cache) > self.heads_cache_size:
            old_key, _ = self._heads_cache.popitem(last=False)
            self._trained.pop(old_key, None)
            self._sources.pop(old_key, None)

    @property
    def known_questions(self) -> frozenset[str]:
        """Имена вопросов из загруженных голов — для ограниченных меток."""
        with self._lock:
            names: set[str] = set()
            for heads in self._heads_cache.values():
                names.update(heads.questions)
            return frozenset(names)

    @property
    def encoder_id(self) -> str | None:
        """HF-id энкодера, если он известен; у hash-энкодера id нет."""
        value = getattr(self.encoder, "model_id", None)
        return str(value) if value else None

    def _encoder_matches(self, pack_encoder: str | None) -> bool:
        """Совместим ли пак с энкодером сервиса по имени модели.

        Подпись вопросов и размерность не различают ``public-gpt2`` и
        ``public-distilgpt2``; без этой проверки сервис мог взять головы
        distilgpt2 для gpt2-энкодера. Сравниваем по последнему сегменту id,
        чтобы алиасы ``gpt2`` и ``openai-community/gpt2`` считались одним.
        Если id нет у одной из сторон, ограничение не применяется.
        """
        current = self.encoder_id
        if not current or not pack_encoder:
            return True

        def normalized(value: str) -> str:
            return str(value).strip().lower().rstrip("/").rsplit("/", 1)[-1]

        return normalized(current) == normalized(pack_encoder)

    def _pack_dirs(self) -> list[Path]:
        """Каталоги паков: ``<checkpoint_dir>/*/metadata.json`` + ``heads.pt``.

        Многодоменная раскладка — по каталогу на пак
        (``checkpoints/packs/<домен>/``); плоские ``*.pt`` в корне остаются
        поддержанными для старых установок. Сам корень тоже считается паком,
        если в нём лежат ``metadata.json`` и ``heads.pt``: так работает пак,
        скачанный с Hugging Face в отдельный каталог и указанный в
        ``DECISION_CHECKPOINT_DIR`` целиком (см. ``docs/huggingface.md``).
        """
        if self.checkpoint_dir is None or not self.checkpoint_dir.is_dir():
            return []
        packs = [
            metadata.parent
            for metadata in sorted(self.checkpoint_dir.glob("*/metadata.json"))
            if (metadata.parent / "heads.pt").is_file()
        ]
        if (self.checkpoint_dir / "heads.pt").is_file() and (
            self.checkpoint_dir / "metadata.json"
        ).is_file():
            packs.insert(0, self.checkpoint_dir)
        return packs

    def _checkpoint_paths(self) -> list[Path]:
        """Все читаемые чекпоинты: корневые ``*.pt`` и паки в подкаталогах."""
        if self.checkpoint_dir is None or not self.checkpoint_dir.is_dir():
            return []
        paths = sorted(self.checkpoint_dir.glob("*.pt"))
        paths.extend(pack / "heads.pt" for pack in self._pack_dirs())
        # Пак в корне даёт ``heads.pt`` дважды: как ``*.pt`` и как пак.
        unique: list[Path] = []
        seen: set[Path] = set()
        for path in paths:
            key = path.resolve()
            if key in seen:
                continue
            seen.add(key)
            unique.append(path)
        return unique

    def _find_checkpoint(
        self, questions: dict[str, QuestionSpec], dim: int | None = None
    ) -> Path | None:
        """Ищет пак под подпись вопросов в корне и в подкаталогах.

        Порядок: ``<dir>/<signature>.pt`` (старая раскладка), затем пак, чей
        ``metadata.json`` объявляет эту подпись, затем (только для
        ``option_scoring``) пак, чей шаблон совпал без ``options``, затем
        ``*/<signature>.pt``. Если задан ``dim``, паки с другим ``feature_dim``
        пропускаются: один и тот же набор вопросов может быть обучен под разные
        энкодеры, и сервис должен взять совместимый, а не первый по алфавиту.
        При совпадении подписи и размерности предпочитается пак с тем же
        энкодером, что у сервиса (``public-gpt2`` против ``public-distilgpt2``).
        """
        if self.checkpoint_dir is None:
            return None
        signature = questions_signature(questions)
        direct = self.checkpoint_dir / f"{signature}.pt"
        if direct.is_file():
            return direct
        index_key: str | None = None
        if self._heads_index is not None:
            index_key = self._heads_index.make_key(
                self.checkpoint_dir,
                signature,
                dim,
                self.choice_head,
                self.encoder_id,
            )
            cached = self._heads_index.lookup(index_key, self.checkpoint_dir)
            if cached is not None:
                return cached
        # mtime корня до обхода: если пак появится во время поиска, следующая
        # запись не совпадёт с ним и индекс будет пересобран.
        try:
            scan_mtime = self.checkpoint_dir.stat().st_mtime_ns
        except OSError:
            scan_mtime = None
        template = (
            template_signature(questions)
            if self.choice_head == "option_scoring"
            else None
        )
        fallback: Path | None = None
        compatible: list[tuple[bool, Path, str | None]] = []
        matched_by_template: list[Path] = []
        for pack in self._pack_dirs():
            metadata = pack / "metadata.json"
            try:
                payload = json.loads(metadata.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                logger.warning("cannot read pack metadata %s", metadata)
                continue
            by_template = payload.get("questions_signature") != signature
            if by_template and (
                template is None or not self._template_matches(payload, template)
            ):
                continue
            if by_template:
                matched_by_template.append(pack)
            pack_dim = payload.get("feature_dim")
            if dim is not None and pack_dim is not None and int(pack_dim) != dim:
                fallback = fallback or pack / "heads.pt"
                continue
            compatible.append((by_template, pack, payload.get("encoder")))
        chosen: Path | None = None
        # Точная подпись всегда важнее шаблона: иначе пак, обученный на другом
        # наборе вариантов, мог бы перекрыть пак именно под этот набор.
        for group in (False, True):
            for by_template, pack, encoder in compatible:
                if by_template is group and self._encoder_matches(encoder):
                    chosen = pack / "heads.pt"
                    break
            if chosen is not None:
                break
        if chosen is None:
            for group in (False, True):
                candidate = next(
                    (pack for flag, pack, _ in compatible if flag is group), None
                )
                if candidate is not None:
                    chosen = candidate / "heads.pt"
                    break
        if chosen is None and fallback is not None:
            # Совместимого по dim пака нет — вернём хоть какой-то: загрузчик
            # проверит dim по самому чекпоинту и честно предупредит.
            chosen = fallback
        if chosen is None:
            nested = sorted(self.checkpoint_dir.glob(f"*/{signature}.pt"))
            chosen = nested[0] if nested else None
        if chosen is not None and chosen.parent in matched_by_template:
            logger.info(
                "checkpoint %s selected by question template %s",
                chosen,
                template,
            )
            if len(matched_by_template) > 1:
                logger.warning(
                    "multiple packs match template %s: %s",
                    template,
                    [pack.name for pack in matched_by_template],
                )
        if (
            chosen is not None
            and index_key is not None
            and self._heads_index is not None
        ):
            self._heads_index.store(
                index_key,
                self.checkpoint_dir,
                chosen,
                dir_mtime_ns=scan_mtime,
            )
        return chosen

    @staticmethod
    def _template_matches(payload: dict[str, Any], template: str) -> bool:
        """Совпадает ли шаблон пака с запросом: choice без options, score с levels."""
        stored = payload.get("questions")
        if not isinstance(stored, dict) or not stored:
            return False
        try:
            specs = {
                str(name): spec_from_dict(data)
                for name, data in stored.items()
                if isinstance(data, dict)
            }
        except (KeyError, TypeError, ValueError):
            return False
        return bool(specs) and template_signature(specs) == template

    def _ensure_heads(
        self, dim: int, questions: dict[str, QuestionSpec]
    ) -> tuple[DecisionHeads, bool]:
        """Возвращает головы и признак «обучены» (загружен обученный чекпоинт)."""
        key = self._heads_key(dim, questions)
        with self._lock:
            heads = self._heads_cache.get(key)
            if heads is None:
                option_embeddings = None
                if self.choice_head == "option_scoring":
                    option_embeddings = build_option_embeddings(
                        questions, self._encode_prompts
                    )
                heads = DecisionHeads(
                    dim,
                    questions,
                    seed=self.seed,
                    choice_head=self.choice_head,
                    option_embeddings=option_embeddings,
                )
                loaded = self._load_checkpoint_into(heads, dim)
                self._heads_cache[key] = heads
                self._trained[key] = loaded is not None
                if loaded is not None:
                    self._sources[key] = str(loaded)
                self._trim_heads_cache()
                trained = self._trained[key]
            else:
                self._heads_cache.move_to_end(key)
                trained = self._trained.get(key, False)
        return heads, trained

    def get_heads(self, dim: int, questions: dict[str, QuestionSpec]) -> DecisionHeads:
        """Возвращает головы для набора вопросов, переиспользуя их между запросами."""
        return self._ensure_heads(dim, questions)[0]

    def is_trained(self, questions: dict[str, QuestionSpec]) -> bool:
        """Есть ли под текущий набор вопросов загруженный обученный чекпоинт.

        Ключ строится по ``self.dim``: энкодеры сервиса создаются под эту
        размерность, поэтому она совпадает с фактической размерностью признаков.
        """
        key = self._heads_key(self.dim, questions)
        with self._lock:
            return self._trained.get(key, False)

    def info(self) -> dict[str, Any]:
        """Снимок конфигурации и загруженных голов — для эндпоинта ``/info``."""
        with self._lock:
            heads = [
                {
                    "dim": int(key.split(":", 1)[0]),
                    "signature": key.split(":", 1)[1],
                    "trained": self._trained.get(key, False),
                    "source": self._sources.get(key),
                }
                for key in self._heads_cache
            ]
        return {
            "encoder": type(self.encoder).__name__,
            "dim": self.dim,
            "untrained_policy": self.untrained_policy,
            "choice_head": self.choice_head,
            "checkpoint_dir": (
                str(self.checkpoint_dir) if self.checkpoint_dir else None
            ),
            "heads": heads,
            "heads_cache": {
                "size": len(self._heads_cache),
                "limit": self.heads_cache_size,
            },
            "heads_index": (
                self._heads_index.stats()
                if self._heads_index is not None
                else {"enabled": False}
            ),
        }

    @staticmethod
    def _component_loaded(component: Any) -> bool:
        """Загружен ли компонент: у трансформеров признак — непустой ``_model``."""
        if hasattr(component, "_model"):
            return component._model is not None
        loaded = getattr(component, "loaded", None)
        if isinstance(loaded, bool):
            return loaded
        return True

    def readiness(self) -> dict[str, Any]:
        """Готовность сервиса: энкодер загружен, а головы есть и читаются.

        Политика ``refuse`` требует хотя бы одного чекпоинта: иначе первый же
        запрос получит 409, и балансировщику незачем считать инстанс готовым.
        При ``allow``/``fallback`` сервис отвечает и без паков (демо-режим или
        эскалация во внешнюю модель), поэтому отсутствие чекпоинтов не делает
        его неготовым.
        """
        reasons: list[str] = []
        encoder_ready = self._component_loaded(self.encoder)
        if not encoder_ready:
            reasons.append("encoder is not loaded")
        vision_ready = True
        if self.vision_encoder is not None:
            vision_ready = self._component_loaded(self.vision_encoder)
            if not vision_ready:
                reasons.append("vision encoder is not loaded")
        packs = self._checkpoint_paths()
        with self._lock:
            heads_loaded = sum(1 for trained in self._trained.values() if trained)
        if self.untrained_policy == "refuse":
            if not packs:
                reasons.append("no trained checkpoints for untrained_policy=refuse")
            elif self._warmup_done and heads_loaded == 0:
                reasons.append("checkpoints are not readable by this service")
        return {
            "ready": not reasons,
            "reasons": reasons,
            "encoder": type(self.encoder).__name__,
            "encoder_loaded": encoder_ready,
            "vision_loaded": vision_ready,
            "untrained_policy": self.untrained_policy,
            "checkpoint_dir": (
                str(self.checkpoint_dir) if self.checkpoint_dir else None
            ),
            "checkpoints": len(packs),
            "heads_loaded": heads_loaded,
        }

    def known_specs(self) -> dict[str, QuestionSpec]:
        """Спецификации вопросов из реально загруженных паков."""
        with self._lock:
            cached = [
                heads
                for key, heads in self._heads_cache.items()
                if key in self._sources
            ]
        specs: dict[str, QuestionSpec] = {}
        conflicts: set[str] = set()
        for heads in sorted(cached, key=lambda item: questions_signature(item.questions)):
            for name, spec in heads.questions.items():
                if name in specs and specs[name] != spec:
                    conflicts.add(name)
                else:
                    specs.setdefault(name, spec)
        for name in conflicts:
            specs.pop(name, None)
        return specs

    def route(self, questions: dict[str, QuestionSpec]) -> tuple[
        dict[str, QuestionSpec], dict[str, str]
    ]:
        """Применить ``DECISION_QUESTION_ROUTER`` к входящим вопросам."""
        if self.question_router == "off":
            return dict(questions), {}
        encode = None
        if self.question_router == "embedding":
            def encode(texts: list[str]) -> list[list[float]]:
                return [row.tolist() for row in self.encoder.encode(texts)]

        return route_questions(
            questions,
            self.known_specs(),
            mode=self.question_router,
            threshold=self.question_router_threshold,
            encode=encode,
        )

    def _neighbor_examples(
        self, source: str | None, signature: str, name: str, spec: QuestionSpec
    ) -> tuple[Tensor, list[Any]] | None:
        """Признаки и метки размеченных примеров пака для ближайших соседей.

        Читается ``dataset.jsonl`` рядом с чекпоинтом (его пишет обучение и
        ``pack init``); у паков без него соседей нет — это не ошибка. Строки
        остаются на сервере: наружу уходят только метки и расстояния.
        """
        if not source:
            return None
        path = Path(source)
        metadata_path = path.parent / "metadata.json"
        if metadata_path.is_file():
            try:
                recorded = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                recorded = {}
            if isinstance(recorded, dict):
                stored = recorded.get("questions_signature")
                if stored is not None and stored != signature:
                    # Чекпоинт лежит рядом с чужим паком: его примеры не наши.
                    return None
        dataset = path.parent / "dataset.jsonl"
        if not dataset.is_file():
            return None
        key = f"{dataset}:{name}:{signature}"
        with self._lock:
            cached = self._neighbor_cache.get(key)
            if cached is not None:
                self._neighbor_cache.move_to_end(key)
                return cached
        rows: list[tuple[str, Any]] = []
        try:
            with dataset.open(encoding="utf-8") as handle:
                for line in handle:
                    if len(rows) >= EXPLAIN_MAX_SOURCE:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(payload, dict):
                        continue
                    state = payload.get("state")
                    labels = payload.get("labels")
                    if not isinstance(state, str) or not state.strip():
                        continue
                    if not isinstance(labels, dict) or name not in labels:
                        continue
                    rows.append((state, labels[name]))
        except OSError:
            return None
        if not rows:
            return None
        prompts = [build_prompt(state, spec) for state, _ in rows]
        features = self.encoder.encode(prompts)
        labels = [label for _, label in rows]
        with self._lock:
            self._neighbor_cache[key] = (features, labels)
            while len(self._neighbor_cache) > 16:
                self._neighbor_cache.popitem(last=False)
        return features, labels

    def explain(
        self,
        state: str,
        questions: dict[str, QuestionSpec],
        decisions: dict[str, Any],
        *,
        neighbors: int = EXPLAIN_NEIGHBORS,
    ) -> dict[str, dict[str, Any]]:
        """Объяснения решений: варианты, ближайшие примеры и калибровка.

        Возвращает только метки, расстояния и агрегаты; ``state`` и тексты
        примеров в результат не попадают. ``neighbors`` ограничен сверху,
        меньшее число примеров — не ошибка.
        """
        if not questions or not decisions:
            return {}
        try:
            limit = int(neighbors)
        except (TypeError, ValueError):
            limit = EXPLAIN_NEIGHBORS
        limit = max(0, min(limit, EXPLAIN_MAX_NEIGHBORS))
        # Объясняем те же головы, что и решение: роутер мог переименовать
        # парафраз в известный вопрос, иначе калибровка была бы от ad-hoc голов.
        routed, transfers = self.route(questions)
        by_target: dict[str, list[str]] = {}
        for original, target in transfers.items():
            by_target.setdefault(target, []).append(original)
        prompts = [build_prompt(state, spec) for spec in routed.values()]
        features = self._encode_prompts(prompts)
        key = self._heads_key(features.shape[-1], routed)
        heads, _ = self._ensure_heads(features.shape[-1], routed)
        temperatures = heads.temperatures()
        signature = key.split(":", 1)[1]
        with self._lock:
            source = self._sources.get(key)
        metadata = self._pack_metadata(source, signature) if source else {}
        explanations: dict[str, dict[str, Any]] = {}
        for index, (name, spec) in enumerate(routed.items()):
            result = next(
                (
                    decisions[original]
                    for original in by_target.get(name, [name])
                    if original in decisions
                ),
                None,
            )
            if result is None:
                continue
            entry: dict[str, Any] = {"options": option_scores(result)}
            if limit:
                cached = self._neighbor_examples(source, signature, name, spec)
                if cached is not None:
                    example_features, labels = cached
                    entry["neighbors"] = rank_neighbors(
                        features[index],
                        example_features,
                        labels,
                        result,
                        name=name,
                        limit=limit,
                    )
            entry["calibration"] = {
                "ece": self._pack_ece(metadata, name) if metadata else None,
                "temperature": temperatures.get(name),
                "threshold": self.decision_threshold,
            }
            for original in by_target.get(name, [name]):
                if original in decisions:
                    explanations[original] = entry
        return explanations

    def catalog(self) -> list[dict[str, Any]]:
        """Каталог вопросов из паков, реально загруженных с диска.

        ``_heads_cache`` содержит и головы под клиентские наборы вопросов —
        они не пак и в каталог не попадают. Запись соответствует загруженному
        паку; ``packs`` содержит имя этого пака (в текущем кэше signature
        уникален, второй пак с той же подписью прогрев пропускает).
        """
        with self._lock:
            cached = [
                (key, heads, self._sources[key])
                for key, heads in self._heads_cache.items()
                if key in self._sources
            ]
        entries: list[dict[str, Any]] = []
        for key, heads, source in cached:
            signature = key.split(":", 1)[1]
            metadata = self._pack_metadata(source, signature)
            pack_name = self._pack_name(source, signature)
            for name, spec in heads.questions.items():
                entries.append(
                    {
                        "name": name,
                        "type": spec_to_dict(spec)["type"],
                        "signature": signature,
                        "packs": [pack_name],
                        "examples": self._pack_examples(metadata),
                        "ece": self._pack_ece(metadata, name),
                        "gate": self._pack_gate(metadata),
                    }
                )
        return sorted(entries, key=lambda item: (item["name"], item["signature"]))

    def _pack_metadata(
        self, source: str | None, signature: str
    ) -> dict[str, Any]:
        path = Path(source) if source else None
        if path is not None and path.name == "heads.pt":
            metadata_path = path.parent / "metadata.json"
        elif self.checkpoint_dir is not None:
            metadata_path = self.checkpoint_dir / "metadata.json"
        else:
            return {}
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(payload, dict):
            return {}
        recorded = payload.get("questions_signature")
        if recorded is not None and recorded != signature:
            # В каталоге рядом с корневым паком может лежать плоский
            # <sig>.pt другого вопроса: чужие metadata ему не принадлежат.
            return {}
        return payload

    def _pack_name(self, source: str | None, signature: str) -> str:
        if source:
            path = Path(source)
            if path.name == "heads.pt":
                return path.parent.name
            # Пак в корне каталога — только если metadata принадлежит этой
            # подписи; иначе это плоский чекпоинт другого вопроса.
            if self.checkpoint_dir is not None and (
                self.checkpoint_dir / "heads.pt"
            ).is_file() and self._pack_metadata(source, signature):
                return self.checkpoint_dir.name
            return path.stem
        return "unknown"

    @staticmethod
    def _pack_examples(metadata: dict[str, Any]) -> int | None:
        """Число размеченных примеров: ``feedback.n`` или ``dataset.n``."""
        for section in ("feedback", "dataset"):
            value = metadata.get(section)
            if (
                isinstance(value, dict)
                and isinstance(value.get("n"), int)
                and not isinstance(value.get("n"), bool)
            ):
                return int(value["n"])
        return None

    @staticmethod
    def _pack_ece(metadata: dict[str, Any], question: str) -> float | None:
        """ECE вопроса: val, затем test, затем train; ``None`` без метрик."""
        metrics = metadata.get("metrics")
        if not isinstance(metrics, dict):
            return None
        for split in ("val", "test", "train"):
            report = metrics.get(split)
            if not isinstance(report, dict):
                continue
            questions = report.get("questions")
            if isinstance(questions, dict) and isinstance(questions.get(question), dict):
                value = questions[question].get("ece")
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                ):
                    return float(value)
        return None

    @staticmethod
    def _pack_gate(metadata: dict[str, Any]) -> str:
        """Вердикт гейта пака; без поля — ``unknown``, а не выдуманный ``ok``."""
        gate = metadata.get("gate")
        if not isinstance(gate, dict) or "accepted" not in gate:
            return "unknown"
        return "ok" if gate.get("accepted") else "rejected"

    def warmup(self) -> int:
        """Загружает головы из чекпоинтов в кэш при старте.

        Обходит корневые ``*.pt`` и паки ``*/heads.pt`` с ``metadata.json`` —
        так один сервис может держать несколько доменов и выбирать пак по
        подписи вопросов. Прогрев делает ``/ready`` правдивым (головы
        действительно загружены) и убирает задержку первого запроса. Паки другой
        размерности или другого режима ``choice_head`` пропускаются: они всё
        равно не подойдут этому сервису. Ошибка чтения одного файла не мешает
        остальным — она видна в логе и в ``readiness``.
        """
        self._warmup_done = True
        loaded = 0
        for path in self._checkpoint_paths():
            if path.name == "heads.pt":
                metadata = path.parent / "metadata.json"
                if metadata.is_file():
                    try:
                        payload = json.loads(metadata.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        payload = {}
                    if not self._encoder_matches(payload.get("encoder")):
                        logger.info(
                            "skip checkpoint %s: encoder=%s, service encoder=%s",
                            path,
                            payload.get("encoder"),
                            self.encoder_id,
                        )
                        continue
            try:
                heads = DecisionHeads.load_checkpoint(path, seed=self.seed)
            except Exception as exc:  # noqa: BLE001 - один битый пак не блокирует старт
                logger.warning(
                    "cannot load checkpoint %s: %s", path.name, type(exc).__name__
                )
                continue
            if heads.dim != self.dim:
                logger.info(
                    "skip checkpoint %s: dim=%s, service dim=%s",
                    path.name,
                    heads.dim,
                    self.dim,
                )
                continue
            if heads.choice_head != self.choice_head:
                logger.warning(
                    "skip checkpoint %s: choice_head=%s, service choice_head=%s",
                    path.name,
                    heads.choice_head,
                    self.choice_head,
                )
                continue
            key = self._heads_key(heads.dim, heads.questions)
            with self._lock:
                if key in self._heads_cache:
                    # ``heads.pt`` и ``<signature>.pt`` — один и тот же пак.
                    previous = self._sources.get(key)
                    if previous is not None and previous != str(path):
                        logger.warning(
                            "skip checkpoint %s: questions signature %s is "
                            "already served by %s",
                            path,
                            key.split(":", 1)[1],
                            previous,
                        )
                    continue
                self._heads_cache[key] = heads
                self._trained[key] = True
                self._sources[key] = str(path)
                self._trim_heads_cache()
            loaded += 1
        return loaded

    def save_heads(
        self,
        dim: int,
        questions: dict[str, QuestionSpec],
        directory: str | Path | None = None,
    ) -> Path:
        """Сохраняет текущие (в т.ч. обученные) головы в чекпоинт."""
        base = (
            Path(directory)
            if directory is not None
            else (self.checkpoint_dir or Path(DEFAULT_CHECKPOINT_DIR))
        )
        path = base / f"{questions_signature(questions)}.pt"
        return self.get_heads(dim, questions).save_checkpoint(path)

    def _load_checkpoint_into(self, heads: DecisionHeads, dim: int) -> Path | None:
        path = self._find_checkpoint(heads.questions, dim)
        if path is None:
            # Молчаливое обслуживание необученными головами — источник трудно
            # диагностируемых низких метрик. Если каталог есть, а нужной подписи
            # нет (например, критерии в вопросе не совпали с обучением) — предупреждаем.
            if self.checkpoint_dir is not None and self.checkpoint_dir.exists():
                logger.warning(
                    "no checkpoint for questions signature %s in %s; "
                    "serving untrained heads",
                    questions_signature(heads.questions),
                    self.checkpoint_dir,
                )
            else:
                logger.info(
                    "no checkpoint dir %s; serving untrained heads",
                    self.checkpoint_dir,
                )
            return None
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if int(payload.get("dim", -1)) != dim:
            logger.warning(
                "checkpoint dim=%s does not match features dim=%s; ignoring %s",
                payload.get("dim"),
                dim,
                path,
            )
            return None
        checkpoint_choice_head = str(payload.get("choice_head", "linear"))
        if checkpoint_choice_head != heads.choice_head:
            logger.warning(
                "checkpoint choice_head=%s does not match service choice_head=%s; "
                "ignoring %s",
                checkpoint_choice_head,
                heads.choice_head,
                path,
            )
            return None
        try:
            heads.load_state_dict(payload["state_dict"])
        except RuntimeError:
            logger.warning(
                "checkpoint %s is not compatible with heads; ignoring", path
            )
            return None
        heads.set_temperatures(payload.get("temperature") or {})
        return path

    def _check_trained(
        self, questions: dict[str, QuestionSpec], trained: bool
    ) -> None:
        """Не отдаём решения необученными головами, если политика это запрещает."""
        if trained or self.untrained_policy == "allow":
            return
        raise UntrainedDecisionError(
            questions_signature(questions),
            str(self.checkpoint_dir) if self.checkpoint_dir else None,
        )

    def _encode_prompts(self, prompts: list[str], *, use_cache: bool = True) -> Tensor:
        if not use_cache or not self.cache_size:
            return self.encoder.encode(prompts)
        # Блокировка оберегает только кэш (OrderedDict). Сам forward энкодера
        # выполняется вне блокировки, иначе синхронные эндпоинты в threadpool
        # сериализовались бы на время дорогого encode/GPU-прохода.
        with self._lock:
            rows: list[Tensor | None] = [None] * len(prompts)
            missing: list[str] = []
            missing_idx: list[int] = []
            for i, prompt in enumerate(prompts):
                cached = self._feature_cache.get(prompt)
                if cached is not None:
                    self._feature_cache.move_to_end(prompt)
                    rows[i] = cached
                else:
                    missing.append(prompt)
                    missing_idx.append(i)
        if missing:
            features = self.encoder.encode(missing)
            if features.shape[0] != len(missing):
                raise ValueError(
                    "encoder returned "
                    f"{features.shape[0]} rows for {len(missing)} prompts"
                )
            with self._lock:
                for j, i in enumerate(missing_idx):
                    vector = features[j]
                    rows[i] = vector
                    self._feature_cache[prompts[i]] = vector
                    self._feature_cache.move_to_end(prompts[i])
                    while len(self._feature_cache) > self.cache_size:
                        self._feature_cache.popitem(last=False)
        return torch.stack([row for row in rows if row is not None])

    @staticmethod
    def _media_settings(
        media_kwargs: dict[str, object] | None,
    ) -> tuple[int, float]:
        """Проверяет параметры медиа; невалидные значения — ошибка, не 500."""
        kwargs = media_kwargs or {}
        max_frames = kwargs.get("max_frames", 8)
        weight = kwargs.get("media_weight", DEFAULT_MEDIA_WEIGHT)
        if isinstance(max_frames, bool) or not isinstance(max_frames, int):
            raise TypeError("max_frames must be an int in [1, 64]")
        if not 1 <= max_frames <= 64:
            raise ValueError("max_frames must be an int in [1, 64]")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError("media_weight must be a finite number in [0.0, 1.0]")
        weight_value = float(weight)
        if not math.isfinite(weight_value) or not 0.0 <= weight_value <= 1.0:
            raise ValueError("media_weight must be a finite number in [0.0, 1.0]")
        return max_frames, weight_value

    def _encode_media(
        self,
        images: list[str] | None,
        videos: list[str] | None,
        media_kwargs: dict[str, object] | None,
    ) -> Tensor | None:
        """Усреднённый вектор модальностей состояния (общий для всех вопросов)."""
        try:
            max_frames, _ = self._media_settings(media_kwargs)
            vectors: list[Tensor] = []
            if images:
                vectors.append(self.vision_encoder.encode_images(images).mean(dim=0))
            if videos:
                vectors.append(
                    self.vision_encoder.encode_videos(
                        videos, max_frames=max_frames
                    ).mean(dim=0)
                )
        except FfmpegUnavailableError as exc:
            # ffmpeg исчез между стартом и запросом.
            raise MediaValidationError(str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise MediaValidationError(str(exc)) from exc
        if not vectors:
            return None
        return torch.stack(vectors).mean(dim=0)

    @staticmethod
    def _fuse(
        features: Tensor, media: Tensor | None, weight: float
    ) -> Tensor:
        if media is None or weight == 0.0:
            return features
        projected = media
        if projected.shape[-1] != features.shape[-1]:
            projection = torch.eye(
                features.shape[-1], projected.shape[-1]
            )
            projected = projection @ projected
        return features + (weight * projected).unsqueeze(0)

    def decide_many(
        self,
        states: list[str],
        questions: dict[str, QuestionSpec],
    ) -> list[dict[str, DecisionResult]]:
        """Решает набор состояний за один вызов энкодера (промпты — батчами)."""
        if not states or not questions:
            return [{} for _ in states]
        names = list(questions)
        prompts = [
            build_prompt(state, questions[name]) for state in states for name in names
        ]
        with tracing.span(
            "decision.decide_many",
            **{
                "decision.states": len(states),
                "decision.questions": len(questions),
            },
        ):
            with tracing.span(
                "decision.encode",
                **{"decision.prompts": len(prompts), "decision.cache": True},
            ) as encode_span:
                features = self._encode_prompts(prompts)
                encode_span.set_attribute(
                    "decision.feature_dim", int(features.shape[-1])
                )
            with tracing.span(
                "decision.heads",
                **{
                    "decision.feature_dim": int(features.shape[-1]),
                    "decision.questions": len(questions),
                },
            ) as heads_span:
                heads, trained = self._ensure_heads(features.shape[-1], questions)
                heads_span.set_attribute(
                    "decision.trained", bool(trained) if trained is not None else False
                )
            self._check_trained(questions, trained)
            with tracing.span(
                "decision.sample", **{"decision.questions": len(questions)}
            ):
                width = len(names)
                return [
                    sample_decisions(heads, features[i * width : (i + 1) * width])
                    for i in range(len(states))
                ]

    def decide(
        self,
        state: str,
        questions: dict[str, QuestionSpec],
        *,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        media_kwargs: dict[str, object] | None = None,
    ) -> dict[str, DecisionResult]:
        if not questions:
            return {}
        has_media = bool(images or videos)
        if has_media:
            supported = self.modalities
            requested = set()
            if images:
                requested.add(IMAGE_MODALITY)
            if videos:
                requested.add(VIDEO_MODALITY)
            missing = requested - supported
            if missing:
                raise ValueError(
                    f"service does not support modalities {sorted(missing)}; "
                    "configure a matching vision encoder"
                )
        prompts = [build_prompt(state, spec) for spec in questions.values()]
        with tracing.span(
            "decision.decide",
            **{
                "decision.questions": len(questions),
                "decision.media": has_media,
            },
        ):
            with tracing.span(
                "decision.encode",
                **{
                    "decision.prompts": len(prompts),
                    "decision.cache": not has_media,
                },
            ) as encode_span:
                features = self._encode_prompts(prompts, use_cache=not has_media)
                encode_span.set_attribute(
                    "decision.feature_dim", int(features.shape[-1])
                )
            with tracing.span(
                "decision.encode_media",
                **{
                    "decision.images": len(images or []),
                    "decision.videos": len(videos or []),
                },
            ):
                media = self._encode_media(images, videos, media_kwargs)
            _, weight = self._media_settings(media_kwargs)
            with tracing.span("decision.fuse", **{"decision.media_weight": weight}):
                features = self._fuse(features, media, weight)
            with tracing.span(
                "decision.heads",
                **{
                    "decision.feature_dim": int(features.shape[-1]),
                    "decision.questions": len(questions),
                },
            ) as heads_span:
                heads, trained = self._ensure_heads(features.shape[-1], questions)
                heads_span.set_attribute(
                    "decision.trained", bool(trained) if trained is not None else False
                )
            self._check_trained(questions, trained)
            with tracing.span(
                "decision.sample", **{"decision.questions": len(questions)}
            ):
                results = sample_decisions(heads, features)
        for name, result in results.items():
            dist = getattr(result, "probabilities", None) or {"p": result.noul}
            # Логируем только решение (вопрос, тип, распределение, confidence).
            # state, images и тела /v1/feedback сюда не попадают — это
            # зафиксировано тестом tests/test_logging_privacy.py.
            logger.info(
                "decision name=%s type=%s distribution=%s confidence=%.3f",
                name,
                result.type,
                dist,
                result.confidence,
            )
        return results
