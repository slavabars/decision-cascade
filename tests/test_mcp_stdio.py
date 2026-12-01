"""MCP stdio: handshake, инструменты и ошибки без сетевого доступа."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from api.cli import build_parser
from api.mcp_server import serve

ROOT = Path(__file__).resolve().parents[1]


def _env(tmp_path: Path) -> dict[str, str]:
    env = {name: value for name, value in os.environ.items() if not name.startswith("DECISION_")}
    env["DECISION_CHECKPOINT_DIR"] = str(tmp_path / "empty")
    env["DECISION_UNTRAINED"] = "allow"
    return env


def _run(tmp_path: Path, messages: list[dict]) -> list[dict]:
    payload = "\n".join(json.dumps(item, ensure_ascii=False) for item in messages)
    completed = subprocess.run(
        [sys.executable, "-m", "api.mcp_server", "--stdio"],
        input=payload + "\n",
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=_env(tmp_path),
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    return [json.loads(line) for line in completed.stdout.splitlines()]


def _handshake(request_id: int = 1) -> list[dict]:
    return [
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
    ]


def _tool(request_id: int, name: str, arguments: dict) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }


def test_mcp_initialize_and_tools_list(tmp_path):
    responses = _run(
        tmp_path,
        _handshake() + [{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}],
    )

    assert responses[0]["result"]["protocolVersion"] == "2024-11-05"
    assert responses[0]["result"]["serverInfo"]["name"] == "decision-cascade"
    tools = {item["name"] for item in responses[1]["result"]["tools"]}
    assert tools == {"capabilities", "decide", "feedback", "calibrate"}


def test_mcp_capabilities(tmp_path):
    responses = _run(
        tmp_path, _handshake() + [_tool(2, "capabilities", {})]
    )

    payload = json.loads(responses[1]["result"]["content"][0]["text"])
    assert payload["backend"] == "local"
    assert payload["modalities"] == ["text"]
    assert payload["accepts_feedback"] is False


def test_mcp_decide(tmp_path):
    responses = _run(
        tmp_path,
        _handshake()
        + [
            _tool(
                2,
                "decide",
                {
                    "state": "клиент просит возврат",
                    "questions": {
                        "refund": {
                            "type": "noul",
                            "instructions": "Вернуть деньги?",
                        }
                    },
                },
            )
        ],
    )

    payload = json.loads(responses[1]["result"]["content"][0]["text"])
    assert payload["schema_version"] == "1"
    assert "trained" in payload
    assert payload["decisions"]["refund"]["type"] == "noul"
    assert 0.0 <= payload["decisions"]["refund"]["noul"] <= 1.0


def test_mcp_validation_error_is_tool_error(tmp_path):
    responses = _run(tmp_path, _handshake() + [_tool(2, "decide", {"state": ""})])

    assert responses[1]["result"]["isError"] is True
    assert "ValidationError" in responses[1]["result"]["content"][0]["text"]


def test_mcp_unknown_tool_is_protocol_error(tmp_path):
    responses = _run(tmp_path, _handshake() + [_tool(2, "nope", {})])

    assert responses[1]["error"]["code"] == -32602


def test_mcp_feedback_without_cascade_is_tool_error(tmp_path):
    responses = _run(
        tmp_path,
        _handshake()
        + [
            _tool(
                2,
                "feedback",
                {
                    "examples": [
                        {
                            "question": "refund",
                            "decision": {
                                "type": "noul",
                                "noul": 0.8,
                                "confidence": 0.6,
                            },
                            "correct": True,
                        }
                    ]
                },
            )
        ],
    )

    assert responses[1]["result"]["isError"] is True


def test_mcp_calibrate_without_packs(tmp_path):
    responses = _run(
        tmp_path, _handshake() + [_tool(2, "calibrate", {})]
    )

    payload = json.loads(responses[1]["result"]["content"][0]["text"])
    assert payload["calibration"] is None


def test_mcp_rejects_remote_http_bind(capsys):
    from api.mcp_server import main

    assert main(["--http", "--host", "0.0.0.0"]) == 2
    assert "loopback" in capsys.readouterr().err


def test_cli_mcp_command_is_registered():
    args = build_parser().parse_args(["mcp", "--stdio"])
    assert args.stdio is True
    assert args.func.__name__ == "_cmd_mcp"


def _serve(messages: list[dict]) -> list[dict]:
    payload = "\n".join(json.dumps(item, ensure_ascii=False) for item in messages)
    output = io.StringIO()
    assert serve(io.StringIO(payload + "\n"), output, object()) == 0
    return [json.loads(line) for line in output.getvalue().splitlines()]


def test_mcp_parse_error_and_notification():
    output = io.StringIO()
    raw = 'not json\n{"jsonrpc": "2.0", "method": "notifications/initialized"}\n'
    assert serve(io.StringIO(raw), output, object()) == 0
    responses = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(responses) == 1
    assert responses[0]["error"]["code"] == -32700


def test_mcp_invalid_request_echoes_scalar_id():
    responses = _serve([{"jsonrpc": "1.0", "id": 9, "method": "ping"}])
    assert responses[0]["id"] == 9
    assert responses[0]["error"]["code"] == -32600


def test_mcp_unknown_method():
    responses = _serve([{"jsonrpc": "2.0", "id": 7, "method": "nope"}])
    assert responses[0]["id"] == 7
    assert responses[0]["error"]["code"] == -32601


def test_mcp_ping_with_null_id_answers():
    responses = _serve([{"jsonrpc": "2.0", "id": None, "method": "ping"}])
    assert responses[0]["id"] is None
    assert responses[0]["result"] == {}


def test_mcp_notification_without_id_has_no_response():
    assert _serve([{"jsonrpc": "2.0", "method": "ping"}]) == []


def test_mcp_decide_rejects_extra_arguments(tmp_path):
    responses = _run(
        tmp_path,
        _handshake()
        + [
            _tool(
                2,
                "decide",
                {
                    "state": "текст",
                    "questions": {
                        "refund": {"type": "noul", "instructions": "?"}
                    },
                    "policy": {"mode": "abstain"},
                },
            )
        ],
    )
    assert responses[1]["result"]["isError"] is True


def test_mcp_no_argument_tools_reject_extra(tmp_path):
    responses = _run(
        tmp_path, _handshake() + [_tool(2, "capabilities", {"extra": 1})]
    )
    assert responses[1]["result"]["isError"] is True


def test_mcp_feedback_coerces_bool_and_groups_questions():
    from types import SimpleNamespace

    from pydantic import BaseModel

    from api.mcp_server import _feedback

    class _Example(BaseModel):
        question: str
        decision: dict
        correct: bool

    class _Backend:
        capabilities = SimpleNamespace(accepts_feedback=True)

        def __init__(self):
            self.calls = []

        def add_examples(self, question, decisions, correct):
            self.calls.append((question, decisions, correct))

    server = SimpleNamespace(backend=_Backend(), _feedback_model=_Example)
    result = _feedback(
        server,
        {
            "examples": [
                {"question": "q", "decision": {}, "correct": "false"},
                {"question": "q", "decision": {}, "correct": True},
            ]
        },
    )

    assert result["accepted"] == 2
    assert len(server.backend.calls) == 1
    assert server.backend.calls[0][2] == [False, True]


def test_mcp_feedback_rejects_too_many_examples():
    from types import SimpleNamespace

    from pydantic import BaseModel

    from api.mcp_server import FEEDBACK_MAX_EXAMPLES, _feedback

    class _Example(BaseModel):
        question: str
        decision: dict
        correct: bool

    class _Backend:
        capabilities = SimpleNamespace(accepts_feedback=True)

        def add_examples(self, question, decisions, correct):
            pass

    server = SimpleNamespace(backend=_Backend(), _feedback_model=_Example)
    examples = [
        {"question": "q", "decision": {}, "correct": True}
    ] * (FEEDBACK_MAX_EXAMPLES + 1)
    with pytest.raises(ValueError):
        _feedback(server, {"examples": examples})


def test_mcp_error_text_does_not_leak_state(tmp_path):
    secret = "секретный текст клиента"
    responses = _run(
        tmp_path,
        _handshake()
        + [
            _tool(
                2,
                "decide",
                {
                    "state": secret,
                    "questions": {"bad": {"type": "nope"}},
                },
            )
        ],
    )
    text = responses[1]["result"]["content"][0]["text"]
    assert secret not in text


def test_mcp_feedback_rejects_extra_arguments_and_empty_list():
    from types import SimpleNamespace

    from pydantic import BaseModel

    from api.mcp_server import _feedback

    class _Example(BaseModel):
        question: str
        decision: dict
        correct: bool

    class _Backend:
        capabilities = SimpleNamespace(accepts_feedback=True)

        def add_examples(self, question, decisions, correct):
            pass

    server = SimpleNamespace(backend=_Backend(), _feedback_model=_Example)
    with pytest.raises(ValueError):
        _feedback(server, {"examples": [], "items": []})
    with pytest.raises(ValueError):
        _feedback(server, {"examples": []})


def test_mcp_broken_pipe_ends_cleanly():
    class _Closed:
        def write(self, text):
            raise BrokenPipeError

        def flush(self):
            pass

    payload = '{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n'
    assert serve(io.StringIO(payload), _Closed(), object()) == 0


def test_mcp_deep_json_does_not_kill_stdio():
    payload = "[" * 100_000 + "]" * 100_000 + "\n"
    ping = '{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n'
    output = io.StringIO()
    assert serve(io.StringIO(payload + ping), output, object()) == 0
    responses = [json.loads(line) for line in output.getvalue().splitlines()]
    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["result"] == {}
