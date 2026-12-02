"""Slack-пример: подпись X-Slack-Signature обязательна вне демо."""
from __future__ import annotations

import hashlib
import hmac
import importlib.util
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "examples/integrations/slack_app.py"


def _module():
    spec = importlib.util.spec_from_file_location("slack_app_security", PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _post(client: TestClient, body: bytes, headers: dict[str, str] | None = None):
    return client.post(
        "/slack/triage",
        content=body,
        headers={"content-type": "application/x-www-form-urlencoded", **(headers or {})},
    )


def test_slack_demo_without_secret_is_allowed(monkeypatch):
    monkeypatch.delenv("SLACK_SIGNING_SECRET", raising=False)
    module = _module()
    module.app.state.demo_mode = True
    assert _post(TestClient(module.app), b"text=hello").status_code == 200


def test_slack_rejects_missing_or_bad_signature(monkeypatch):
    monkeypatch.setenv("SLACK_SIGNING_SECRET", "secret")
    module = _module()
    module.app.state.demo_mode = False
    client = TestClient(module.app)
    body = b"text=hello"
    assert _post(client, body, {}).status_code == 401
    assert (
        _post(client, body, {"x-slack-signature": "v0=bad", "x-slack-request-timestamp": str(int(time.time()))}).status_code
        == 401
    )
    timestamp = str(int(time.time()))
    expected = "v0=" + hmac.new(
        b"secret", f"v0:{timestamp}:".encode() + body, hashlib.sha256
    ).hexdigest()
    assert (
        _post(
            client,
            body,
            {
                "x-slack-signature": expected,
                "x-slack-request-timestamp": timestamp,
            },
        ).status_code
        == 200
    )
