"""Вывод CLI не пропускает управляющие символы из имён паков."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from api import cli
from src import packs_hub


def _entry(**overrides) -> SimpleNamespace:
    values = {
        "repo": "owner/name",
        "revision": "v1",
        "packs": ("pack",),
        "path": Path("/tmp/cache"),
        "current": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_terminal_safe_strips_control_characters():
    assert cli._terminal_safe("ok\x1b[31mred\x07\x9b") == "ok?[31mred??"


def test_json_dumps_roundtrips_c1_and_del():
    from api.terminal import json_dumps

    value = {"x": "a\x9bb\x7f"}
    text = json_dumps(value)
    assert "\x9b" not in text
    assert "\x7f" not in text
    assert json.loads(text) == value


def test_pack_list_output_is_terminal_safe(monkeypatch, capsys):
    entry = _entry(
        repo="owner/\x1b[31mname",
        revision="v1\x07",
        packs=("pack\x1b[0m",),
        path=Path("/tmp/\x1b]0;title\x07"),
    )
    monkeypatch.setattr(packs_hub, "list_cached", lambda root=None: [entry])

    assert cli.main(["pack", "list"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "\x07" not in out
    assert "owner/?[31mname" in out
    assert "pack?[0m" in out


def test_pack_list_json_escapes_control_characters(monkeypatch, capsys):
    original = "pack\x1b[0m\x9b[2J\x7fX"
    entry = _entry(packs=(original,))
    monkeypatch.setattr(packs_hub, "list_cached", lambda root=None: [entry])

    assert cli.main(["pack", "list", "--json"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    raw = out.encode("utf-8")
    assert b"\x1b" not in raw
    assert b"\xc2\x9b" not in raw
    assert b"\x7f" not in raw
    payload = json.loads(out)
    assert payload["packs"][0]["packs"] == [original]


def test_serve_report_output_is_terminal_safe(monkeypatch, capsys):
    report = cli.ServeReport(
        config={
            "host": "127.0.0.1",
            "port": 8000,
            "backend": "local",
            "model_source": "encoder",
            "model_id": "gpt2\x1b[31m",
            "encoder_kind": "causal",
            "feature_dim": 768,
        },
        warnings=["warn\x1b[31m"],
        errors=["error\x1b]0;title\x07"],
    )
    monkeypatch.setattr(cli, "_check_serve", lambda host, port: report)

    assert cli.main(["serve", "--dry-run"]) == cli.EXIT_USAGE
    captured = capsys.readouterr()
    assert "\x1b" not in captured.out + captured.err
    assert "\x07" not in captured.out + captured.err


def test_doctor_report_is_terminal_safe():
    from api.doctor import PASS, Check, DoctorReport, format_report

    report = DoctorReport(
        checks=[
            Check(
                name="pack\x1b[31m",
                status=PASS,
                detail="encoder=\x1b]0;title\x07",
            )
        ]
    )
    out = format_report(report)
    assert "\x1b" not in out
    assert "\x07" not in out
    assert "pack?[31m" in out


def test_cli_error_is_terminal_safe(monkeypatch, capsys):
    def explode(root=None):
        raise ValueError("bad \x1b[31mred")

    monkeypatch.setattr(packs_hub, "list_cached", explode)
    assert cli.main(["pack", "list"]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "\x1b" not in err
    assert "bad ?[31mred" in err
