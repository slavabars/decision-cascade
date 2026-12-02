"""Асинхронные batch-задания: очередь, статус и результат без state."""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from api.server import main
from api.server.jobs import JobManager
from src.backends.base import BackendResult
from src.schemas import NoulResult


class _Backend:
    def decide_many(self, states, questions):
        return [
            BackendResult(
                decisions={
                    name: NoulResult(noul=0.5, confidence=0.0)
                    for name in questions
                },
                usage={"trained": False},
            )
            for _ in states
        ]


def _wait(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = client.get(f"/decisions/batch/jobs/{job_id}").json()
        if payload["status"] in {"done", "failed"}:
            return payload
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_job_manager_limits_states():
    manager = JobManager(max_states=2)
    with pytest.raises(ValueError):
        manager.submit(["a", "b", "c"], {"q": object()}, _Backend())


def test_async_job_endpoint(monkeypatch):
    monkeypatch.setattr(main, "backend", _Backend())
    monkeypatch.setattr(main, "jobs", JobManager(max_states=10))
    client = TestClient(main.app)
    body = {
        "states": ["one", "two"],
        "questions": {"q": {"type": "noul", "instructions": "?"}},
    }

    created = client.post("/decisions/batch/jobs", json=body)
    assert created.status_code == 202
    payload = _wait(client, created.json()["job_id"])
    assert payload["status"] == "done"
    assert payload["total"] == 2
    assert payload["completed"] == 2
    assert len(payload["results"]) == 2
    assert payload["results"][0]["decisions"]["q"]["type"] == "noul"
    assert "state" not in payload
    assert "state" not in payload["results"][0]
    assert "state" not in (payload["results"][0]["usage"] or {})


def test_async_job_rejects_too_many_states(monkeypatch):
    monkeypatch.setattr(main, "backend", _Backend())
    monkeypatch.setattr(main, "jobs", JobManager(max_states=2))
    client = TestClient(main.app)

    response = client.post(
        "/decisions/batch/jobs",
        json={
            "states": ["a", "b", "c"],
            "questions": {"q": {"type": "noul", "instructions": "?"}},
        },
    )

    assert response.status_code == 422


def test_unknown_job_is_404(monkeypatch):
    monkeypatch.setattr(main, "jobs", JobManager())
    response = TestClient(main.app).get("/decisions/batch/jobs/job_missing")
    assert response.status_code == 404


def _wait_manager(manager, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = manager.get(job_id)
        if payload and payload["status"] in {"done", "failed"}:
            return payload
        time.sleep(0.01)
    raise AssertionError("job did not finish")


class _DirtyBackend:
    def decide_many(self, states, questions):
        return [
            BackendResult(
                decisions={
                    name: NoulResult(noul=0.5, confidence=0.0)
                    for name in questions
                },
                usage={
                    "trained": False,
                    "cost_usd": 42.0,
                    "route": "fallback",
                    "latency_ms": 1.0,
                    "abstained": ["q"],
                    "abstentions": {"q": "confidence"},
                    "fallback": {"trained": False, "cost_usd": 99.0},
                },
            )
            for _ in states
        ]


def test_async_job_strips_untrusted_usage_fields():
    manager = JobManager()
    created = manager.submit(["one"], {"q": object()}, _DirtyBackend())
    payload = _wait_manager(manager, created["job_id"])

    assert payload["results"][0]["usage"] == {
        "trained": False,
        "fallback": {"trained": False},
    }
    assert "cost_usd" not in str(payload)


class _Failing:
    def decide_many(self, states, questions):
        raise RuntimeError("secret state must not leak")


def test_job_failure_hides_message():
    manager = JobManager()
    created = manager.submit(["one"], {"q": object()}, _Failing())
    payload = _wait_manager(manager, created["job_id"])

    assert payload["status"] == "failed"
    assert payload["error"] == "RuntimeError"
    assert "secret" not in str(payload)


def test_job_ttl_prunes_finished():
    manager = JobManager(ttl_seconds=1.0)
    created = manager.submit(["one"], {"q": object()}, _Backend())
    _wait_manager(manager, created["job_id"])
    manager._jobs[created["job_id"]].updated_at = time.time() - 10
    assert manager.get(created["job_id"]) is None


def test_job_queue_full_and_done_eviction():
    import threading

    from api.server.jobs import JobQueueFull

    gate = threading.Event()
    started = threading.Event()

    class _Blocking:
        def decide_many(self, states, questions):
            started.set()
            gate.wait(2)
            return _Backend().decide_many(states, questions)

    manager = JobManager(max_jobs=1)
    first = manager.submit(["one"], {"q": object()}, _Blocking())
    assert started.wait(2)
    with pytest.raises(JobQueueFull):
        manager.submit(["two"], {"q": object()}, _Backend())
    gate.set()
    _wait_manager(manager, first["job_id"])
    second = manager.submit(["two"], {"q": object()}, _Backend())
    assert second["job_id"] != first["job_id"]


def test_async_job_rejects_empty_state(monkeypatch):
    monkeypatch.setattr(main, "backend", _Backend())
    monkeypatch.setattr(main, "jobs", JobManager())
    response = TestClient(main.app).post(
        "/decisions/batch/jobs",
        json={
            "states": ["   "],
            "questions": {"q": {"type": "noul", "instructions": "?"}},
        },
    )
    assert response.status_code == 422


def test_job_manager_limits_pairs():
    manager = JobManager(max_states=100, max_pairs=2)
    with pytest.raises(ValueError):
        manager.submit(["a", "b"], {"q1": object(), "q2": object()}, _Backend())


def test_failed_job_is_evicted_before_queue_full():
    manager = JobManager(max_jobs=1)
    first = manager.submit(["one"], {"q": object()}, _Failing())
    _wait_manager(manager, first["job_id"])

    second = manager.submit(["two"], {"q": object()}, _Backend())

    assert second["status"] == "queued"
