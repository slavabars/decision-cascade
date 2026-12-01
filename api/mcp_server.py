"""MCP-сервер decision-cascade: stdio-транспорт для агентов.

Сервер говорит на JSON-RPC 2.0 поверх stdin/stdout (по сообщению на строку) и
отдаёт четыре инструмента: ``decide``, ``feedback``, ``capabilities`` и
``calibrate``. Входящих соединений сервер не принимает: транспорт — только
stdio, stdout занят протоколом, логи идут в stderr. Исходящие HTTP-вызовы
возможны только если выбран внешний бэкенд ``DECISION_BACKEND=http|cascade``. Тяжёлые решения выполняет тот же бэкенд, что и
HTTP API, поэтому конфигурация ``DECISION_*`` общая.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from typing import Any, TextIO

from src import __version__
from src.schemas import SCHEMA_VERSION

logger = logging.getLogger("decision.mcp")

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "decision-cascade"
TOOL_NAMES = frozenset({"capabilities", "decide", "feedback", "calibrate"})
FEEDBACK_MAX_EXAMPLES = 1024

#: Схемы инструментов: минимальные, без описаний пользовательских данных.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "capabilities",
        "description": "Версия, бэкенд, модальности, приём фидбэка и имена вопросов.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "decide",
        "description": "Типизированные решения по состоянию и вопросам.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "state": {"type": "string", "minLength": 1},
                "questions": {"type": "object", "minProperties": 1},
            },
            "required": ["state", "questions"],
            "additionalProperties": False,
        },
    },
    {
        "name": "feedback",
        "description": "Размеченные примеры решений для few-shot риск-модели.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "examples": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": FEEDBACK_MAX_EXAMPLES,
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string", "minLength": 1},
                            "decision": {"type": "object"},
                            "correct": {"type": "boolean"},
                        },
                        "required": ["question", "decision", "correct"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["examples"],
            "additionalProperties": False,
        },
    },
    {
        "name": "calibrate",
        "description": "Калибровка по вопросам: ECE, примеры, дрейф; без state.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]


def _result(request_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(
    request_id: Any, code: int, message: str, data: Any | None = None
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def _tool_error(name: str, exc: Exception) -> dict[str, Any]:
    # Текст исключения может содержать state: наружу уходит только класс.
    logger.warning("tool %s failed: %s", name, type(exc).__name__)
    return {
        "content": [
            {"type": "text", "text": f"{name} failed: {type(exc).__name__}"}
        ],
        "isError": True,
    }


def _capabilities(server: Any) -> dict[str, Any]:
    backend = server.backend
    catalog = server._question_catalog(backend)
    return {
        "version": __version__,
        "backend": backend.name,
        "modalities": sorted(backend.capabilities.modalities),
        "accepts_feedback": backend.capabilities.accepts_feedback,
        "questions": [item["name"] for item in catalog],
    }


def _decide(server: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    extra = set(arguments) - {"state", "questions"}
    if extra:
        raise ValueError(f"unsupported arguments: {sorted(extra)}")
    request = server._request_model.model_validate(arguments)
    result = server.backend.decide(
        request.state, server._to_specs(request.questions)
    )
    usage = result.usage or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "trained": usage.get("trained"),
        "usage": result.usage,
        "decisions": {
            name: asdict(value) for name, value in result.decisions.items()
        },
    }


def _feedback(server: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    backend = server.backend
    if not backend.capabilities.accepts_feedback:
        raise ValueError("backend does not accept feedback")
    target = backend if hasattr(backend, "add_examples") else getattr(
        backend, "primary", None
    )
    if target is None or not hasattr(target, "add_examples"):
        raise ValueError("backend does not accept feedback")
    extra = set(arguments) - {"examples"}
    if extra:
        raise ValueError(f"unsupported arguments: {sorted(extra)}")
    examples = arguments.get("examples")
    if not isinstance(examples, list):
        raise TypeError("examples must be an array")
    if not examples:
        raise ValueError("examples must not be empty")
    if len(examples) > FEEDBACK_MAX_EXAMPLES:
        raise ValueError(
            f"too many examples: at most {FEEDBACK_MAX_EXAMPLES} per call"
        )
    grouped: dict[str, tuple[list[Any], list[bool]]] = {}
    for raw in examples:
        example = server._feedback_model.model_validate(raw)
        decisions, correct = grouped.setdefault(example.question, ([], []))
        decisions.append(example.decision)
        correct.append(bool(example.correct))
    accepted = 0
    reports: list[dict[str, Any]] = []
    for question, (decisions, correct) in grouped.items():
        retrained = target.add_examples(question, decisions, correct)
        accepted += len(decisions)
        reports.append(
            {
                "question": question,
                "accepted": len(decisions),
                "retrained": retrained is not None,
            }
        )
    return {"accepted": accepted, "questions": reports}


def _calibrate(server: Any) -> dict[str, Any]:
    engine = server._local_engine()
    return {"calibration": server._calibration_payload(engine)}


def _call_tool(server: Any, name: str, arguments: dict[str, Any]) -> Any:
    if name in {"capabilities", "calibrate"} and arguments:
        raise ValueError(f"{name} takes no arguments")
    if name == "capabilities":
        return _capabilities(server)
    if name == "decide":
        return _decide(server, arguments)
    if name == "feedback":
        return _feedback(server, arguments)
    if name == "calibrate":
        return _calibrate(server)
    raise KeyError(name)


def _safe_id(request: Any) -> Any:
    if not isinstance(request, dict):
        return None
    value = request.get("id")
    if isinstance(value, (str, int, float)) or value is None:
        return value
    return None


def _handle(server: Any, request: Any) -> dict[str, Any] | None:
    request_id = _safe_id(request)
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
        return _error(request_id, -32600, "invalid request")
    method = request.get("method")
    if method == "notifications/initialized":
        return None
    if "id" not in request:
        # Прочие notifications не требуют ответа.
        return None
    if method == "initialize":
        return _result(
            request_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": __version__},
            },
        )
    if method == "ping":
        return _result(request_id, {})
    if method == "tools/list":
        return _result(request_id, {"tools": TOOL_SCHEMAS})
    if method == "tools/call":
        params = request.get("params") or {}
        if not isinstance(params, dict):
            return _error(request_id, -32602, "invalid params")
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return _error(request_id, -32602, "invalid params")
        if name not in TOOL_NAMES:
            return _error(request_id, -32602, f"unknown tool: {name}")
        try:
            result = _call_tool(server, name, arguments)
            text = json.dumps(result, ensure_ascii=False, allow_nan=False)
        except Exception as exc:  # noqa: BLE001 — ошибка инструмента
            return _result(request_id, _tool_error(name, exc))
        return _result(
            request_id,
            {"content": [{"type": "text", "text": text}]},
        )
    return _error(request_id, -32601, f"method not found: {method}")


def serve(stdin: TextIO, stdout: TextIO, server: Any) -> int:
    """Цикл stdio: по JSON-RPC сообщению на строку, ответ — в stdout."""
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            response = _error(None, -32700, "parse error")
        else:
            response = _handle(server, request)
        if response is None:
            continue
        try:
            payload = json.dumps(response, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            payload = json.dumps(_error(None, -32603, "internal error"))
        try:
            stdout.write(payload + "\n")
            stdout.flush()
        except BrokenPipeError:
            return 0
    return 0


class _Server:
    """Ленивый доступ к HTTP-серверу: бэкенд и валидаторы уже собраны там."""

    def __init__(self) -> None:
        from api.server import main as http_main

        self.backend = http_main.backend
        self._request_model = http_main.DecisionRequest
        self._feedback_model = http_main.FeedbackExample
        self._to_specs = http_main._to_specs
        self._question_catalog = http_main._question_catalog
        self._local_engine = http_main._local_engine
        self._calibration_payload = http_main._calibration_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="decision mcp")
    parser.add_argument(
        "--stdio", action="store_true", help="stdio-транспорт (единственный)"
    )
    args = parser.parse_args(argv)
    if not args.stdio:
        print("error: only --stdio is supported", file=sys.stderr)
        return 2
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return serve(sys.stdin, sys.stdout, _Server())


if __name__ == "__main__":  # pragma: no cover - запуск как модуля
    raise SystemExit(main())
