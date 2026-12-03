"""Асинхронный Python SDK: тот же контракт, что и sync-клиент."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from api.sdk.client import AsyncDecisionClient
from src.schemas import SCHEMA_VERSION


def _payload() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "decisions": {
            "u": {"type": "noul", "noul": 0.9, "confidence": 0.8},
            "c": {
                "type": "choice",
                "choice": "x",
                "probabilities": {"x": 0.6, "y": 0.4},
                "confidence": 0.6,
            },
        },
    }


def _feedback() -> dict:
    return {
        "accepted": 1,
        "questions": [
            {
                "question": "u",
                "accepted": 1,
                "examples": 1,
                "reference": 2,
                "retrained": False,
            }
        ],
    }


def test_async_decisions_canonicalizes_state_and_explain():
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/decisions"
        body = json.loads(request.content)
        assert body["state"] == '{"a":1,"b":2}'
        assert body["explain"] is True
        return httpx.Response(200, json=_payload())

    async def run():
        async with AsyncDecisionClient(
            transport=httpx.MockTransport(handler)
        ) as client:
            return await client.decisions(
                {"b": 2, "a": 1},
                {"u": {"type": "noul", "instructions": "?"}},
                explain=True,
            )

    result = asyncio.run(run())
    assert result["decisions"]["u"]["noul"] == 0.9


def test_async_feedback_contract():
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/feedback"
        return httpx.Response(200, json=_feedback())

    async def run():
        async with AsyncDecisionClient(transport=httpx.MockTransport(handler)) as client:
            return await client.feedback(
                [{"question": "u", "decision": _payload()["decisions"]["u"], "correct": True}]
            )

    result = asyncio.run(run())
    assert result["questions"][0]["question"] == "u"


def test_async_client_runs_requests_concurrently():
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        return httpx.Response(200, json=_payload())

    async def run():
        async with AsyncDecisionClient(transport=httpx.MockTransport(handler)) as client:
            return await asyncio.gather(
                *(client.decisions("state", {"u": {"type": "noul"}}) for _ in range(3))
            )

    results = asyncio.run(run())
    assert len(results) == 3
    assert calls == 3


def test_async_client_propagates_http_errors():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="busy")

    async def run():
        async with AsyncDecisionClient(transport=httpx.MockTransport(handler)) as client:
            await client.decisions("state", {"u": {"type": "noul"}})

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(run())


def test_async_client_rejects_bad_distribution():
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = _payload()
        payload["decisions"]["c"]["probabilities"] = {"x": 0.9, "y": 0.9}
        return httpx.Response(200, json=payload)

    async def run():
        async with AsyncDecisionClient(transport=httpx.MockTransport(handler)) as client:
            await client.decisions("state", {"c": {"type": "choice"}})

    with pytest.raises(ValueError):
        asyncio.run(run())
