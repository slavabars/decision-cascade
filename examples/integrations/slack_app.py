"""Slack: слэш-команда ``/triage`` -> решения -> ответ (FastAPI-заготовка).

Slack присылает слэш-команду формой ``application/x-www-form-urlencoded``; чтобы
не тащить лишние зависимости, тело разбирается стандартным ``urllib.parse``.
Без ``--serve`` запускается офлайн-демонстрация через ``TestClient``.

Запуск:

    .venv/bin/python examples/integrations/slack_app.py           # демо
    .venv/bin/python examples/integrations/slack_app.py --serve   # uvicorn :8000
    # затем URL команды в Slack: https://<host>/slack/triage
"""
import argparse
import hashlib
import hmac
import os
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from api.sdk.agent import route_ticket
from examples._common import build_service, ticket_specs

app = FastAPI(title="Decision Slack app")
app.state.demo_mode = False
_service = build_service()


def _signature_ok(request: Request, body: bytes) -> bool:
    """Проверка X-Slack-Signature; без секрета работает только демо."""
    secret = os.environ.get("SLACK_SIGNING_SECRET")
    if not secret:
        return bool(getattr(app.state, "demo_mode", False))
    timestamp = request.headers.get("x-slack-request-timestamp", "")
    provided = request.headers.get("x-slack-signature", "")
    try:
        moment = int(timestamp)
    except (TypeError, ValueError):
        return False
    if abs(time.time() - moment) > 300:
        return False
    expected = "v0=" + hmac.new(
        secret.encode("utf-8"),
        f"v0:{timestamp}:".encode() + body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, provided)


@app.post("/slack/triage", response_model=None)
async def triage(request: Request) -> dict | JSONResponse:
    """Текст команды -> решения -> ответ для Slack."""
    body = await request.body()
    if not _signature_ok(request, body):
        return JSONResponse(
            status_code=401,
            content={"error": "invalid Slack signature"},
        )
    raw = body.decode("utf-8")
    text = (parse_qs(raw).get("text") or [""])[0].strip()
    decisions = _service.decide(text or "пустое обращение", ticket_specs())
    action = route_ticket(decisions)
    summary = (
        f"*{action.team}* · приоритет: {action.priority} · тон: {action.tone}"
    )
    return {
        "response_type": "in_channel",
        "text": action.reply,
        "attachments": [{"text": summary}],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Slack slash-command app")
    parser.add_argument("--serve", action="store_true", help="запустить uvicorn")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.serve:
        if not os.environ.get("SLACK_SIGNING_SECRET"):
            print(
                "error: SLACK_SIGNING_SECRET is required with --serve",
                file=sys.stderr,
            )
            return 2
        import uvicorn

        uvicorn.run(app, port=args.port)
        return

    app.state.demo_mode = True
    from fastapi.testclient import TestClient

    client = TestClient(app)
    resp = client.post(
        "/slack/triage",
        content="text=Деньги списались дважды, верните и разберитесь",
        headers={"content-type": "application/x-www-form-urlencoded"},
    )
    print(f"[демо] HTTP {resp.status_code}")
    print(resp.json())


if __name__ == "__main__":
    main()
