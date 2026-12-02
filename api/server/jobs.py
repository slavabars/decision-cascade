"""Асинхронные batch-задания: очередь в памяти, статус и результат.

HTTP-эндпоинт возвращает ``job_id`` сразу, а тяжёлый ``backend.decide_many``
выполняется в фоновом потоке. Задания живут в памяти процесса, ограничены по
числу и TTL; ``state`` в статус и результат не попадает — только решения и
очищенный ``usage`` бэкенда.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from api.server.usage import strip_server_usage
from src.sampler.questions import QuestionSpec

logger = logging.getLogger("decision.jobs")

DEFAULT_MAX_JOBS = 32
DEFAULT_MAX_STATES = 10_000
DEFAULT_MAX_PAIRS = 65_536
DEFAULT_TTL_SECONDS = 3600.0


class JobQueueFull(RuntimeError):
    """Очередь заданий заполнена активными/готовыми результатами."""


@dataclass
class Job:
    job_id: str
    total: int
    status: Literal["queued", "running", "done", "failed"] = "queued"
    completed: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    error: str | None = None
    results: list[dict[str, Any]] | None = None

    def payload(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "total": self.total,
            "completed": self.completed,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "error": self.error,
            "results": self.results,
        }


class JobManager:
    """Очередь batch-заданий; один фоновый worker на процесс."""

    def __init__(
        self,
        *,
        max_jobs: int = DEFAULT_MAX_JOBS,
        max_states: int = DEFAULT_MAX_STATES,
        max_pairs: int = DEFAULT_MAX_PAIRS,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
    ):
        if (
            max_jobs < 1
            or max_states < 1
            or max_pairs < 1
            or ttl_seconds <= 0
        ):
            raise ValueError(
                "max_jobs, max_states, max_pairs and ttl_seconds must be positive"
            )
        self.max_jobs = int(max_jobs)
        self.max_states = int(max_states)
        self.max_pairs = int(max_pairs)
        self.ttl_seconds = float(ttl_seconds)
        self._jobs: dict[str, Job] = {}
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

    def submit(
        self,
        states: list[str],
        questions: dict[str, QuestionSpec],
        backend: Any,
    ) -> dict[str, Any]:
        """Поставить задание в очередь и сразу вернуть его статус."""
        if not states:
            raise ValueError("states must not be empty")
        if len(states) > self.max_states:
            raise ValueError(
                f"too many states: at most {self.max_states} per job"
            )
        if not questions:
            raise ValueError("questions must not be empty")
        if len(states) * len(questions) > self.max_pairs:
            raise ValueError(
                "too many state-question pairs: at most "
                f"{self.max_pairs} per job"
            )
        with self._lock:
            self._prune_locked()
            if len(self._jobs) >= self.max_jobs:
                done = [
                    job_id
                    for job_id, job in self._jobs.items()
                    if job.status in {"done", "failed"}
                ]
                if done:
                    self._jobs.pop(done[0], None)
                else:
                    raise JobQueueFull("batch job queue is full")
            job = Job(job_id=f"job_{uuid.uuid4().hex}", total=len(states))
            self._jobs[job.job_id] = job
            self._ensure_worker_locked()
        self._queue.put((job.job_id, list(states), dict(questions), backend))
        return job.payload()

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._prune_locked()
            job = self._jobs.get(job_id)
            return job.payload() if job is not None else None

    def _prune_locked(self) -> None:
        cutoff = time.time() - self.ttl_seconds
        expired = [
            job_id
            for job_id, job in self._jobs.items()
            if job.updated_at < cutoff and job.status != "running"
        ]
        for job_id in expired:
            self._jobs.pop(job_id, None)

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(
            target=self._run, name="decision-batch-jobs", daemon=True
        )
        self._worker.start()

    def _run(self) -> None:
        while True:
            job_id, states, questions, backend = self._queue.get()
            try:
                self._update(job_id, status="running")
                chunk = max(1, min(len(states), self._chunk_size(len(questions))))
                payload: list[dict[str, Any]] = []
                for start in range(0, len(states), chunk):
                    part = backend.decide_many(states[start : start + chunk], questions)
                    payload.extend(
                        {
                            "decisions": {
                                name: asdict(result)
                                for name, result in item.decisions.items()
                            },
                            "usage": strip_server_usage(item.usage),
                        }
                        for item in part
                    )
                    self._update(job_id, completed=len(payload))
                self._update(
                    job_id,
                    status="done",
                    completed=len(payload),
                    results=payload,
                )
            except Exception as exc:  # noqa: BLE001 — задание не должно убивать worker
                # Только класс: сообщение может содержать пользовательский текст.
                logger.warning("batch job %s failed: %s", job_id, type(exc).__name__)
                self._update(
                    job_id,
                    status="failed",
                    error=type(exc).__name__,
                )
            finally:
                self._queue.task_done()

    @staticmethod
    def _chunk_size(questions: int) -> int:
        """Не больше ~1024 пар state×question на один прогон энкодера."""
        return max(1, 1024 // max(1, questions))

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for name, value in fields.items():
                setattr(job, name, value)
            job.updated_at = time.time()
