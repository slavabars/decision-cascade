"""MCP-сервер decision-cascade: stdio-транспорт для агентов.

Сервер говорит на JSON-RPC 2.0 поверх stdin/stdout (по сообщению на строку)
или opt-in HTTP на loopback и отдаёт четыре инструмента: ``decide``,
``feedback``, ``capabilities`` и ``calibrate``. stdout занят протоколом, логи
идут в stderr. Входящие HTTP-соединения принимает только ``--http``; исходящие
HTTP-вызовы возможны лишь при внешнем бэкенде ``DECISION_BACKEND=http|cascade``.
Тяжёлые решения выполняет тот же бэкенд, что и HTTP API, поэтому конфигурация
``DECISION_*`` общая.
"""
from __future__ import annotations

import argparse
import hmac
import json
import logging
import math
import os
import sys
from dataclasses import asdict
from typing import Any, TextIO
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from api.server.limits import MAX_MEDIA_ITEMS, BodySizeLimitMiddleware, parse_dim
from src import __version__
from src.backends.base import missing_modalities, requested_modalities
from src.errors import MediaValidationError
from src.schemas import SCHEMA_VERSION

logger = logging.getLogger("decision.mcp")

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "decision-cascade"
TOOL_NAMES = frozenset({"capabilities", "decide", "feedback", "calibrate"})
FEEDBACK_MAX_EXAMPLES = 1024
DEFAULT_MCP_HOST = "127.0.0.1"
DEFAULT_MCP_PORT = 8765
DEFAULT_MCP_MAX_BYTES = 1_048_576
MCP_MAX_LINE = 1_048_576
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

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
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_MEDIA_ITEMS,
                },
                "videos": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_MEDIA_ITEMS,
                },
                "media_kwargs": {
                    "type": "object",
                    "properties": {
                        "max_frames": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 64,
                        },
                        "media_weight": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                    },
                    "additionalProperties": False,
                },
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
    extra = set(arguments) - {"state", "questions", "images", "videos", "media_kwargs"}
    if extra:
        raise ValueError(f"unsupported arguments: {sorted(extra)}")
    request = server._request_model.model_validate(arguments)
    requested = requested_modalities(images=request.images, videos=request.videos)
    supported = server.backend.capabilities.modalities
    missing = missing_modalities(requested, supported)
    if missing:
        raise ValueError(f"backend does not support modalities {sorted(missing)}")
    try:
        result = server.backend.decide(
            request.state,
            server._to_specs(request.questions),
            images=request.images,
            videos=request.videos,
            media_kwargs=(
                request.media_kwargs.model_dump() if request.media_kwargs else None
            ),
        )
    except MediaValidationError:
        raise ValueError("media is invalid or outside the allowed root") from None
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
    if isinstance(value, float) and not math.isfinite(value):
        return None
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
    while True:
        line = stdin.readline(MCP_MAX_LINE + 1)
        if not line:
            break
        if len(line) > MCP_MAX_LINE:
            while line and not line.endswith("\n"):
                line = stdin.readline(MCP_MAX_LINE)
            response = _error(None, -32600, "message too large")
        else:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except (ValueError, RecursionError):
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


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _hostname(value: str | None) -> str | None:
    if not value:
        return None
    try:
        parsed = urlsplit("//" + value)
    except ValueError:
        return None
    return parsed.hostname


def _host_allowed(request: Any) -> bool:
    host = _hostname(request.headers.get("host"))
    return host in LOOPBACK_HOSTS


def _origin_allowed(request: Any, *, token_required: bool) -> bool:
    origin = request.headers.get("origin")
    if not origin:
        return True
    if not token_required:
        # Браузерная страница без токена не должна дёргать инструменты.
        return False
    try:
        host = urlsplit(origin).hostname
    except ValueError:
        return False
    return host in LOOPBACK_HOSTS


def _stats_bearer_ok(request: Any) -> bool:
    token = os.environ.get("DECISION_STATS_TOKEN", "").strip()
    if not token:
        return True
    provided = request.headers.get("authorization", "")
    return hmac.compare_digest(
        provided.encode("utf-8", "replace"),
        f"Bearer {token}".encode(),
    )


def _is_calibrate(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and payload.get("method") == "tools/call"
        and isinstance(payload.get("params"), dict)
        and payload["params"].get("name") == "calibrate"
    )


def _bearer_ok(request: Any) -> bool:
    token = os.environ.get("DECISION_MCP_TOKEN", "").strip()
    if not token:
        return True
    provided = request.headers.get("authorization", "")
    return hmac.compare_digest(
        provided.encode("utf-8", "replace"),
        f"Bearer {token}".encode(),
    )


def create_http_app(server: Any | None = None) -> Any:
    """HTTP-транспорт: local-only JSON-RPC на ``POST /mcp``.

    Защита рассчитана на локальный периметр: Host/Origin allowlist не пускает
    DNS-rebinding из браузера, ``DECISION_MCP_TOKEN`` добавляет bearer, тело
    ограничено. Входящих файловых инструментов нет — читать ``/etc/passwd``
    нечем.
    """
    app = FastAPI(
        title="decision-cascade MCP",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.mcp_server = server
    max_bytes = parse_dim(
        "DECISION_MCP_MAX_BYTES",
        os.environ.get("DECISION_MCP_MAX_BYTES"),
        default=DEFAULT_MCP_MAX_BYTES,
        lo=1,
        hi=1_000_000_000,
    )
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=max_bytes)

    def _server() -> Any:
        if app.state.mcp_server is None:
            app.state.mcp_server = _Server()
        return app.state.mcp_server

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/mcp")
    async def rpc(request: Request) -> Response:
        if not _host_allowed(request):
            return JSONResponse(
                status_code=403,
                content={"error": {"code": "HOST_NOT_ALLOWED", "message": "host is not allowed"}},
            )
        mcp_token = bool(os.environ.get("DECISION_MCP_TOKEN", "").strip())
        if not _origin_allowed(request, token_required=mcp_token):
            return JSONResponse(
                status_code=403,
                content={
                    "error": {
                        "code": "ORIGIN_NOT_ALLOWED",
                        "message": "browser origin requires DECISION_MCP_TOKEN",
                    }
                },
            )
        if not _bearer_ok(request):
            return JSONResponse(
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
                content={"error": {"code": "UNAUTHORIZED", "message": "bearer token is required"}},
            )
        length = request.headers.get("content-length")
        if length is not None:
            try:
                if int(length) > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"error": {"code": "REQUEST_TOO_LARGE", "message": "request body is too large"}},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"code": "INVALID_CONTENT_LENGTH", "message": "invalid content-length"}},
                )
        body = await request.body()
        if len(body) > max_bytes:
            return JSONResponse(
                status_code=413,
                content={"error": {"code": "REQUEST_TOO_LARGE", "message": "request body is too large"}},
            )
        try:
            payload = json.loads(body)
        except (ValueError, RecursionError):
            return JSONResponse(_error(None, -32700, "parse error"))
        if _is_calibrate(payload) and not _stats_bearer_ok(request):
            return JSONResponse(
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
                content={
                    "error": {
                        "code": "UNAUTHORIZED",
                        "message": "DECISION_STATS_TOKEN is required for calibrate",
                    }
                },
            )
        try:
            response = await run_in_threadpool(_handle, _server(), payload)
        except Exception as exc:  # noqa: BLE001 — внутренняя ошибка транспорта
            logger.warning("mcp http failed: %s", type(exc).__name__)
            return JSONResponse(_error(None, -32603, "internal error"))
        if response is None:
            return Response(status_code=202)
        try:
            return JSONResponse(response)
        except (TypeError, ValueError):
            return JSONResponse(_error(None, -32603, "internal error"))

    return app


def serve_http(host: str | None = None, port: int | None = None) -> int:
    """Запустить HTTP-транспорт; не-loopback адрес запрещён."""
    import uvicorn

    target_host = host or os.environ.get("DECISION_MCP_HOST", DEFAULT_MCP_HOST)
    target_port = int(
        port
        if port is not None
        else os.environ.get("DECISION_MCP_PORT", DEFAULT_MCP_PORT)
    )
    if target_host not in LOOPBACK_HOSTS:
        raise RuntimeError("MCP HTTP binds to loopback only")
    if not 1 <= target_port <= 65535:
        raise ValueError("MCP port must be in [1, 65535]")
    uvicorn.run(
        create_http_app(_Server()),
        host=target_host,
        port=target_port,
        proxy_headers=False,
    )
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
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument(
        "--stdio", action="store_true", help="stdio-транспорт (по умолчанию)"
    )
    transport.add_argument(
        "--http", action="store_true", help="HTTP-транспорт на loopback"
    )
    parser.add_argument("--host", default=None, help="HTTP host (loopback)")
    parser.add_argument("--port", type=int, default=None, help="HTTP port")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
    )
    use_http = args.http or (not args.stdio and _env_flag("DECISION_MCP_HTTP"))
    if use_http:
        try:
            return serve_http(args.host, args.port)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    return serve(sys.stdin, sys.stdout, _Server())


if __name__ == "__main__":  # pragma: no cover - запуск как модуля
    raise SystemExit(main())
