"""CLI ``decision``: точка входа, dry-run и честные заглушки."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import src
from api.cli import EXIT_OK, EXIT_USAGE, main

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def clean_env(monkeypatch):
    """Убирает DECISION_* из окружения, чтобы тесты не зависели от машины."""
    for key in [name for name in os.environ if name.startswith("DECISION_")]:
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_project_scripts_declares_decision_entry_point():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["decision"] == "api.cli:main"


def test_help_lists_commands(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == EXIT_OK
    out = capsys.readouterr().out
    for command in ("serve", "mcp", "doctor", "eval", "train", "pack", "feedback", "batch"):
        assert command in out


def test_version_uses_package_version(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == EXIT_OK
    assert f"decision {src.__version__}" in capsys.readouterr().out


def test_no_command_prints_help(capsys):
    assert main([]) == EXIT_OK
    assert "usage: decision" in capsys.readouterr().out


def test_unknown_command_is_usage_error(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["frobnicate"])
    assert excinfo.value.code == EXIT_USAGE
    assert "invalid choice" in capsys.readouterr().err


def test_serve_dry_run_clean_environment(clean_env, capsys):
    assert main(["serve", "--dry-run"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "decision serve (dry-run)" in out
    assert "listen: 127.0.0.1:8000" in out
    assert "backend: local" in out
    assert "model: hash" in out


def test_serve_dry_run_json(clean_env, capsys):
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "serve"
    assert payload["dry_run"] is True
    assert payload["ok"] is True
    assert payload["errors"] == []
    assert payload["config"]["host"] == "127.0.0.1"
    assert payload["config"]["port"] == 8000
    assert payload["config"]["backend"] == "local"


def test_serve_dry_run_rejects_pack_and_checkpoint(clean_env, capsys):
    clean_env.setenv("DECISION_PACK_REPO", "owner/name@v1")
    clean_env.setenv("DECISION_CHECKPOINT_DIR", "checkpoints")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "not both" in capsys.readouterr().err


def test_serve_dry_run_http_requires_url(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "http")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_BACKEND_URL" in capsys.readouterr().err


def test_serve_dry_run_redacts_backend_url(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "http")
    clean_env.setenv(
        "DECISION_BACKEND_URL",
        "https://user:super-secret@example.com/api?token=topsecret",
    )
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["config"]["backend_url"] == "https://***@example.com/api?<redacted>"
    assert "super-secret" not in out
    assert "topsecret" not in out


def test_serve_dry_run_rejects_invalid_encoder_kind(clean_env, capsys):
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    clean_env.setenv("DECISION_ENCODER_KIND", "bert")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_ENCODER_KIND" in capsys.readouterr().err


def test_serve_dry_run_rejects_invalid_log_format(clean_env, capsys):
    clean_env.setenv("DECISION_LOG_FORMAT", "xml")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_LOG_FORMAT" in capsys.readouterr().err


def test_serve_dry_run_rejects_float16_on_cpu(clean_env, capsys):
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float16")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "float16" in capsys.readouterr().err


def test_serve_dry_run_does_not_import_api(clean_env):
    """Dry-run не должен тянуть приложение и веса — иначе это не dry-run."""
    code = (
        "import sys\n"
        "from api.cli import main\n"
        "assert main(['serve', '--dry-run', '--json']) == 0\n"
        "print('api.server.main' in sys.modules)\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("DECISION_")}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip().splitlines()[-1] == "False"


def test_serve_passes_options_to_uvicorn(clean_env, monkeypatch):
    import uvicorn

    calls: dict[str, object] = {}

    def fake_run(app, **options):
        calls["app"] = app
        calls.update(options)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    assert main(["serve", "--port", "8765", "--log-level", "warning"]) == EXIT_OK
    assert calls == {
        "app": "api.server.main:app",
        "host": "127.0.0.1",
        "port": 8765,
        "reload": False,
        "log_level": "warning",
    }


def test_pack_requires_action(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["pack"])
    assert excinfo.value.code == EXIT_USAGE
    assert "действие" in capsys.readouterr().err


def test_eval_requires_suite(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["eval"])
    assert excinfo.value.code == EXIT_USAGE
    assert "suite" in capsys.readouterr().err


def test_eval_passes_arguments_to_suite(capsys):
    assert main(["eval", "report", "--help"]) == EXIT_OK
    assert "Untrained vs trained report" in capsys.readouterr().out


def test_train_passes_arguments_to_suite(capsys):
    assert main(["train", "heads", "--help"]) == EXIT_OK
    assert "Train decision heads" in capsys.readouterr().out


def test_serve_dry_run_rejects_unknown_backend(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "magic")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_BACKEND" in capsys.readouterr().err


def test_serve_dry_run_rejects_non_http_backend_url(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "http")
    clean_env.setenv("DECISION_BACKEND_URL", "ftp://example.com/api")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "http or https" in capsys.readouterr().err


def test_serve_dry_run_cascade_requires_fallback(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_FALLBACK_URL" in capsys.readouterr().err


def test_serve_dry_run_cascade_checks_risk_and_conformal(
    clean_env, tmp_path, capsys
):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "conformal")
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))

    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    err = capsys.readouterr().err
    assert "risk.json" in err
    assert "conformal.json" in err

    (tmp_path / "risk.json").write_text("{}", encoding="utf-8")
    (tmp_path / "conformal.json").write_text("{}", encoding="utf-8")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK


def test_serve_dry_run_risk_budget_requires_model(clean_env, tmp_path, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_RISK_BUDGET", "0.1")
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_RISK_BUDGET" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DECISION_FEATURE_DIM", "0"),
        ("DECISION_ENCODE_BATCH", "0"),
        ("DECISION_MAX_LENGTH", "-1"),
    ],
)
def test_serve_dry_run_rejects_bad_model_dimensions(clean_env, capsys, name, value):
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    clean_env.setenv(name, value)
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert name in capsys.readouterr().err


def test_serve_dry_run_allows_untruncated_input(clean_env, capsys):
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    clean_env.setenv("DECISION_MAX_LENGTH", "none")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["max_length"] is None
    assert payload["config"]["device"] == "cpu"


def test_serve_dry_run_prints_encoder_config(clean_env, capsys):
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    assert main(["serve", "--dry-run"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "model: openai-community/gpt2" in out
    assert "encoder: causal" in out
    assert "device=cpu" in out


def test_serve_dry_run_vision_requires_media_root(clean_env, capsys):
    clean_env.setenv("DECISION_VISION_MODEL_ID", "openai/clip-vit-base-patch32")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_MEDIA_ROOT" in capsys.readouterr().err


def test_serve_dry_run_vision_checks_media_root(clean_env, tmp_path, capsys):
    clean_env.setenv("DECISION_VISION_MODEL_ID", "openai/clip-vit-base-patch32")
    media = tmp_path / "media"
    clean_env.setenv("DECISION_MEDIA_ROOT", str(media))
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["model_source"] == "vision-only"
    assert any("does not exist" in item for item in payload["warnings"])

    media.write_text("not a dir", encoding="utf-8")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "is not a directory" in capsys.readouterr().err


def test_serve_dry_run_lists_packs(clean_env, tmp_path, capsys):
    pack = tmp_path / "demo-pack"
    pack.mkdir()
    (pack / "metadata.json").write_text("{}", encoding="utf-8")
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["packs"] == ["demo-pack"]

    empty = tmp_path / "empty"
    empty.mkdir()
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(empty))
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert any("untrained" in item for item in payload["warnings"])


def test_serve_dry_run_pack_repo_is_not_resolved(clean_env, capsys):
    clean_env.setenv("DECISION_PACK_REPO", "owner/name@v1")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["pack_repo"] == "owner/name@v1"
    assert payload["config"]["packs"] is None
    assert any("not resolved" in item for item in payload["warnings"])


def test_serve_dry_run_feedback_parent_must_be_directory(clean_env, tmp_path, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    parent_file = tmp_path / "not-a-dir"
    parent_file.write_text("x", encoding="utf-8")
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(parent_file / "feedback.jsonl"))
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "is not a directory" in capsys.readouterr().err


def test_serve_without_dry_run_stops_on_config_error(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "http")
    assert main(["serve"]) == EXIT_USAGE
    assert "DECISION_BACKEND_URL" in capsys.readouterr().err


def test_serve_rejects_invalid_port(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["serve", "--port", "0"])
    assert excinfo.value.code == EXIT_USAGE
    assert "порт" in capsys.readouterr().err


def test_serve_dry_run_never_prints_stats_token(clean_env, capsys):
    clean_env.setenv("DECISION_STATS_TOKEN", "stats-super-secret")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "stats-super-secret" not in out


def test_http_backend_ignores_local_model_and_packs(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "http")
    clean_env.setenv("DECISION_BACKEND_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_PACK_REPO", "owner/name@v1")
    clean_env.setenv("DECISION_CHECKPOINT_DIR", "checkpoints")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["model_source"] == "remote"
    assert "checkpoint_dir" not in payload["config"]


def test_local_backend_ignores_cascade_settings(clean_env, capsys):
    clean_env.setenv("DECISION_CASCADE_POLICY", "nonsense")
    clean_env.setenv("DECISION_CASCADE_THRESHOLD", "2")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert "cascade_policy" not in payload["config"]


def test_cascade_rejects_bad_threshold(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_THRESHOLD", "abc")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_THRESHOLD" in capsys.readouterr().err


def test_cascade_rejects_threshold_outside_probability_range(clean_env, capsys):
    """Не-benefit каскад передаёт порог в CascadeBackend, который ждёт [0, 1]."""
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_THRESHOLD", "2")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_THRESHOLD" in capsys.readouterr().err


def test_cascade_benefit_ignores_threshold_range(clean_env, capsys):
    """Benefit-политика порог не читает, поэтому 2 не мешает запуску."""
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "benefit")
    clean_env.setenv("DECISION_CASCADE_REMOTE_ACCURACY", "0.8")
    clean_env.setenv("DECISION_CASCADE_THRESHOLD", "2")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["cascade_threshold"] == 2.0


@pytest.mark.parametrize("policy", ["threshold", "confidence", "benefit-aware"])
def test_cascade_accepts_documented_policy_aliases(clean_env, capsys, policy):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", policy)
    if policy == "benefit-aware":
        clean_env.setenv("DECISION_CASCADE_REMOTE_ACCURACY", "0.8")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    expected = "benefit" if policy == "benefit-aware" else ""
    assert payload["config"].get("cascade_policy", "") == expected


def test_cascade_benefit_requires_remote_accuracy(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "benefit")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_REMOTE_ACCURACY" in capsys.readouterr().err


def test_cascade_benefit_wins_over_risk_budget(clean_env, tmp_path, capsys):
    """benefit важнее risk-бюджета: risk.json не требуется."""
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "benefit")
    clean_env.setenv("DECISION_CASCADE_REMOTE_ACCURACY", "0.8")
    clean_env.setenv("DECISION_CASCADE_RISK_BUDGET", "0.1")
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["cascade_policy"] == "benefit"


def test_cascade_rejects_unknown_policy(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "nonsense")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_POLICY" in capsys.readouterr().err


def test_remote_dry_run_prints_redacted_url(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "http")
    clean_env.setenv(
        "DECISION_BACKEND_URL", "https://user:secret@example.com/api?token=top"
    )
    assert main(["serve", "--dry-run"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "external https://***@example.com/api?<redacted>" in out
    assert "secret" not in out


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:99999/api",
        "http://[::1/api",
        "user:super-secret@example.com/api",
    ],
)
def test_serve_dry_run_rejects_malformed_url_without_leaking(clean_env, capsys, url):
    clean_env.setenv("DECISION_BACKEND", "http")
    clean_env.setenv("DECISION_BACKEND_URL", url)
    assert main(["serve", "--dry-run", "--json"]) == EXIT_USAGE
    captured = capsys.readouterr()
    assert "super-secret" not in captured.out
    assert "super-secret" not in captured.err
    assert "Traceback" not in captured.err
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["config"]["backend_url"] == "<unparseable url>"


def test_serve_dry_run_rejects_invalid_untrained(clean_env, capsys):
    clean_env.setenv("DECISION_UNTRAINED", "bogus")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_UNTRAINED" in capsys.readouterr().err


def test_serve_dry_run_rejects_invalid_backend_timeout(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "http")
    clean_env.setenv("DECISION_BACKEND_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_BACKEND_TIMEOUT", "abc")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_BACKEND_TIMEOUT" in capsys.readouterr().err


def test_serve_dry_run_rejects_invalid_choice_head(clean_env, capsys):
    clean_env.setenv("DECISION_CHOICE_HEAD", "magic")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CHOICE_HEAD" in capsys.readouterr().err


def test_serve_dry_run_rejects_non_numeric_dim_with_name(clean_env, capsys):
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    clean_env.setenv("DECISION_FEATURE_DIM", "abc")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_FEATURE_DIM must be an integer" in capsys.readouterr().err


def test_cascade_benefit_rejects_missing_accuracy_file(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "benefit")
    clean_env.setenv(
        "DECISION_CASCADE_REMOTE_ACCURACY", "/nonexistent/accuracy.json"
    )
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_REMOTE_ACCURACY" in capsys.readouterr().err


def test_backend_and_encoder_kind_are_case_insensitive(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "HTTP")
    clean_env.setenv("DECISION_BACKEND_URL", "http://127.0.0.1:9000")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    capsys.readouterr()

    clean_env.setenv("DECISION_BACKEND", "local")
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    clean_env.setenv("DECISION_ENCODER_KIND", "Causal")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["encoder_kind"] == "causal"


def test_cascade_benefit_warns_below_explore_cap(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "benefit")
    clean_env.setenv("DECISION_CASCADE_REMOTE_ACCURACY", "0.8")
    clean_env.setenv("DECISION_CASCADE_EXPLORE", "0.02")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert any("DECISION_CASCADE_EXPLORE" in row for row in payload["warnings"])

    clean_env.setenv("DECISION_CASCADE_EXPLORE", "0.05")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert not any(
        "DECISION_CASCADE_EXPLORE" in row for row in payload["warnings"]
    )


def test_cascade_benefit_validates_costs(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "benefit")
    clean_env.setenv("DECISION_CASCADE_REMOTE_ACCURACY", "0.8")
    clean_env.setenv("DECISION_CASCADE_ESCALATION_COST", "-1")
    clean_env.setenv("DECISION_CASCADE_ERROR_COST", "abc")
    clean_env.setenv("DECISION_CASCADE_FEEDBACK_SHRINKAGE", "0")
    clean_env.setenv("DECISION_CASCADE_EXPLORE", "2")
    clean_env.setenv("DECISION_CASCADE_EXPLORE_SEED", "abc")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    err = capsys.readouterr().err
    for name in (
        "DECISION_CASCADE_ESCALATION_COST",
        "DECISION_CASCADE_ERROR_COST",
        "DECISION_CASCADE_FEEDBACK_SHRINKAGE",
        "DECISION_CASCADE_EXPLORE",
        "DECISION_CASCADE_EXPLORE_SEED",
    ):
        assert name in err


def test_cascade_risk_options_must_be_numeric(clean_env, tmp_path, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_RISK_BUDGET", "0.1")
    clean_env.setenv("DECISION_RISK_GATE_DELTA", "abc")
    clean_env.setenv("DECISION_RISK_FEW_SHOT_N", "abc")
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    (tmp_path / "risk.json").write_text("{}", encoding="utf-8")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    err = capsys.readouterr().err
    assert "DECISION_RISK_GATE_DELTA" in err
    assert "DECISION_RISK_FEW_SHOT_N" in err


def test_serve_dry_run_checks_checkpoint_path_type(clean_env, tmp_path, capsys):
    path = tmp_path / "checkpoints"
    path.write_text("x", encoding="utf-8")
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(path))
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "is not a directory" in capsys.readouterr().err


def test_serve_dry_run_validates_vision_dimensions(clean_env, tmp_path, capsys):
    clean_env.setenv("DECISION_VISION_MODEL_ID", "openai/clip-vit-base-patch32")
    clean_env.setenv("DECISION_MEDIA_ROOT", str(tmp_path))
    clean_env.setenv("DECISION_VISION_DIM", "0")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_VISION_DIM" in capsys.readouterr().err


def test_serve_dry_run_rejects_negative_retries(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "http")
    clean_env.setenv("DECISION_BACKEND_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_BACKEND_RETRIES", "-1")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_BACKEND_RETRIES" in capsys.readouterr().err


def test_cascade_benefit_ignores_unused_risk_budget(clean_env, capsys):
    """benefit не читает risk budget, поэтому его формат не должен мешать."""
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "benefit")
    clean_env.setenv("DECISION_CASCADE_REMOTE_ACCURACY", "0.8")
    clean_env.setenv("DECISION_CASCADE_RISK_BUDGET", "abc")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["cascade_policy"] == "benefit"


@pytest.mark.parametrize(
    ("backend", "env_name", "extra"),
    [
        ("http", "DECISION_BACKEND_TIMEOUT", {}),
        ("http", "DECISION_BACKEND_RETRIES", {}),
        (
            "cascade",
            "DECISION_CASCADE_THRESHOLD",
            {"DECISION_CASCADE_FALLBACK_URL": "http://127.0.0.1:9000"},
        ),
        (
            "cascade",
            "DECISION_CASCADE_RISK_BUDGET",
            {"DECISION_CASCADE_FALLBACK_URL": "http://127.0.0.1:9000"},
        ),
        ("local", "DECISION_HEADS_CACHE_SIZE", {}),
        ("local", "DECISION_CHOICE_HEAD", {}),
        ("local", "DECISION_UNTRAINED", {}),
    ],
)
def test_empty_numeric_env_is_usage_error(
    clean_env, capsys, backend, env_name, extra
):
    """Пустая строка — ошибка: рантайм подставляет default только при None."""
    clean_env.setenv("DECISION_BACKEND", backend)
    for key, value in extra.items():
        clean_env.setenv(key, value)
    clean_env.setenv("DECISION_BACKEND_URL", "http://127.0.0.1:9000")
    clean_env.setenv(env_name, "")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert env_name in capsys.readouterr().err


def test_empty_model_dim_is_usage_error(clean_env, capsys):
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    clean_env.setenv("DECISION_FEATURE_DIM", "")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_FEATURE_DIM" in capsys.readouterr().err


def test_empty_encode_batch_is_usage_error(clean_env, capsys):
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    clean_env.setenv("DECISION_ENCODE_BATCH", "")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_ENCODE_BATCH" in capsys.readouterr().err


def test_empty_vision_dim_is_usage_error(clean_env, tmp_path, capsys):
    clean_env.setenv("DECISION_VISION_MODEL_ID", "openai/clip-vit-base-patch32")
    clean_env.setenv("DECISION_MEDIA_ROOT", str(tmp_path))
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    clean_env.setenv("DECISION_VISION_DIM", "")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_VISION_DIM" in capsys.readouterr().err


def test_non_finite_threshold_is_usage_error(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_THRESHOLD", "nan")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_THRESHOLD" in capsys.readouterr().err


def test_risk_budget_outside_range_is_usage_error(clean_env, tmp_path, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_RISK_BUDGET", "5")
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    (tmp_path / "risk.json").write_text("{}", encoding="utf-8")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_RISK_BUDGET" in capsys.readouterr().err


def test_remote_accuracy_outside_range_is_usage_error(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "benefit")
    clean_env.setenv("DECISION_CASCADE_REMOTE_ACCURACY", "86")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_REMOTE_ACCURACY" in capsys.readouterr().err


def test_remote_accuracy_json_without_keys_is_usage_error(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "benefit")
    clean_env.setenv("DECISION_CASCADE_REMOTE_ACCURACY", '{"foo": 1}')
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_REMOTE_ACCURACY" in capsys.readouterr().err


def test_remote_accuracy_file_with_bad_json_is_usage_error(clean_env, tmp_path, capsys):
    path = tmp_path / "accuracy.json"
    path.write_text("{not json", encoding="utf-8")
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "benefit")
    clean_env.setenv("DECISION_CASCADE_REMOTE_ACCURACY", str(path))
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_CASCADE_REMOTE_ACCURACY" in capsys.readouterr().err


def test_remote_accuracy_file_is_accepted(clean_env, tmp_path, capsys):
    path = tmp_path / "accuracy.json"
    path.write_text('{"accuracy": 0.8}', encoding="utf-8")
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_POLICY", "benefit")
    clean_env.setenv("DECISION_CASCADE_REMOTE_ACCURACY", str(path))
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["remote_accuracy"] == "<configured>"


def test_empty_risk_gate_delta_is_usage_error(clean_env, tmp_path, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CASCADE_RISK_BUDGET", "0.1")
    clean_env.setenv("DECISION_RISK_GATE_DELTA", "")
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    (tmp_path / "risk.json").write_text("{}", encoding="utf-8")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_RISK_GATE_DELTA" in capsys.readouterr().err


def test_serve_dry_run_validates_feedback_backend(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_FEEDBACK_BACKEND", "magic")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_FEEDBACK_BACKEND" in capsys.readouterr().err


def test_serve_dry_run_sqlite_feedback_config(clean_env, tmp_path, capsys):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_FEEDBACK_BACKEND", "sqlite")
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(tmp_path / "feedback.sqlite"))
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["feedback_backend"] == "sqlite"


def test_serve_dry_run_rejects_feedback_path_directory(clean_env, tmp_path, capsys):
    directory = tmp_path / "journal"
    directory.mkdir()
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(directory))
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "is a directory" in capsys.readouterr().err


@pytest.mark.skipif(os.geteuid() == 0, reason="root игнорирует права")
def test_dry_run_unreadable_checkpoint_dir_is_usage_error(clean_env, tmp_path, capsys):
    path = tmp_path / "checkpoints"
    path.mkdir()
    path.chmod(0o000)
    try:
        clean_env.setenv("DECISION_CHECKPOINT_DIR", str(path))
        assert main(["serve", "--dry-run"]) == EXIT_USAGE
        err = capsys.readouterr().err
        assert "not readable" in err
        assert "Traceback" not in err
    finally:
        path.chmod(0o755)


def test_serve_dry_run_validates_question_router(clean_env, capsys):
    clean_env.setenv("DECISION_QUESTION_ROUTER", "magic")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_QUESTION_ROUTER" in capsys.readouterr().err

    clean_env.setenv("DECISION_QUESTION_ROUTER", "embedding")
    clean_env.setenv("DECISION_QUESTION_ROUTER_THRESHOLD", "1.5")
    assert main(["serve", "--dry-run"]) == EXIT_USAGE
    assert "DECISION_QUESTION_ROUTER_THRESHOLD" in capsys.readouterr().err

    clean_env.setenv("DECISION_QUESTION_ROUTER_THRESHOLD", "0.85")
    assert main(["serve", "--dry-run", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["question_router"] == "embedding"
    assert payload["config"]["question_router_threshold"] == 0.85
