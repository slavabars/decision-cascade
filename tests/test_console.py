"""Локальная HTML-консоль: отдаётся без внешних ресурсов."""
from __future__ import annotations

from fastapi.testclient import TestClient

from api.server import main


def test_console_serves_inline_html():
    client = TestClient(main.app)

    response = client.get("/console")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert "/decisions" in body
    assert 'id="state"' in body
    assert "https://" not in body  # никаких CDN: консоль работает офлайн
