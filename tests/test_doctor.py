"""``decision doctor``: PASS/WARN/FAIL, подсказки и редактирование секретов."""
from __future__ import annotations

import json
import os
import socket

import pytest

from api.cli import EXIT_OK, EXIT_USAGE, _check_serve, main
from api.doctor import FAIL, PASS, WARN, format_report, run_doctor


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """Убирает DECISION_* и прокси; чекпоинты изолированы от рабочего каталога."""
    for key in [
        name
        for name in os.environ
        if name.startswith("DECISION_") or name.lower().endswith("_proxy")
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    return monkeypatch


def _free_port() -> int:
    """Свободный порт на loopback: проверка порта не должна давать WARN."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _doctor(port: int | None = None):
    port = _free_port() if port is None else port
    report = _check_serve("127.0.0.1", port)
    return run_doctor(
        host="127.0.0.1",
        port=port,
        config_errors=report.errors,
        config_warnings=report.warnings,
        config=report.config,
    )


def _write_pack(root, name="public-gpt2", **metadata):
    pack = root / name
    pack.mkdir(parents=True)
    (pack / "heads.pt").write_bytes(b"fake")
    (pack / "metadata.json").write_text(
        json.dumps(metadata or {"encoder": "gpt2", "feature_dim": 64}),
        encoding="utf-8",
    )
    return pack


def _statuses(report):
    return {check.name: check.status for check in report.checks}


def test_clean_environment_has_no_failures(clean_env, tmp_path):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    _write_pack(tmp_path)
    report = _doctor()
    assert report.ok
    assert report.count(FAIL) == 0
    statuses = _statuses(report)
    assert statuses["python"] == PASS
    assert statuses["torch"] == PASS
    assert statuses["device"] == PASS
    assert statuses["pack:public-gpt2"] == PASS
    assert statuses["port"] == PASS


def test_broken_pack_metadata_fails_with_hint(clean_env, tmp_path):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    pack = tmp_path / "broken"
    pack.mkdir()
    (pack / "heads.pt").write_bytes(b"fake")
    (pack / "metadata.json").write_text("{not json", encoding="utf-8")
    report = _doctor()
    assert not report.ok
    check = next(c for c in report.checks if c.name == "pack:broken")
    assert check.status == FAIL
    assert check.hint
    assert "metadata.json" in check.detail


def test_pack_without_heads_fails(clean_env, tmp_path):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    pack = tmp_path / "incomplete"
    pack.mkdir()
    (pack / "metadata.json").write_text("{}", encoding="utf-8")
    report = _doctor()
    assert not report.ok
    check = next(c for c in report.checks if c.name == "pack:incomplete")
    assert check.status == FAIL
    assert "heads.pt" in check.detail


def test_foreign_encoder_is_warning(clean_env, tmp_path):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    _write_pack(tmp_path, encoder="distilgpt2", feature_dim=768)
    report = _doctor()
    check = next(c for c in report.checks if c.name == "pack:public-gpt2")
    assert check.status == WARN
    assert "DECISION_MODEL_ID" in check.hint


def test_matching_encoder_alias_passes(clean_env, tmp_path):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    clean_env.setenv("DECISION_MODEL_ID", "gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    _write_pack(tmp_path, encoder="openai-community/gpt2", feature_dim=768)
    report = _doctor()
    check = next(c for c in report.checks if c.name == "pack:public-gpt2")
    assert check.status == PASS


def test_empty_checkpoint_dir_warns(clean_env, tmp_path):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    report = _doctor()
    assert report.ok
    check = next(c for c in report.checks if c.name == "packs")
    assert check.status == WARN


def test_pack_repo_format_is_failure(clean_env):
    clean_env.delenv("DECISION_CHECKPOINT_DIR", raising=False)
    clean_env.setenv("DECISION_PACK_REPO", "not a repo")
    report = _doctor()
    assert not report.ok
    check = next(c for c in report.checks if c.name == "pack_repo")
    assert check.status == FAIL
    assert "owner/name" in check.hint


def test_pack_repo_not_cached_is_warning(clean_env, tmp_path):
    clean_env.delenv("DECISION_CHECKPOINT_DIR", raising=False)
    clean_env.setenv("DECISION_PACK_REPO", "owner/name@v1")
    clean_env.setenv("DECISION_PACK_CACHE", str(tmp_path / "cache"))
    report = _doctor()
    assert report.ok
    check = next(c for c in report.checks if c.name == "pack_repo")
    assert check.status == WARN


def test_media_root_missing_warns_like_dry_run(clean_env, tmp_path):
    clean_env.setenv("DECISION_VISION_MODEL_ID", "openai/clip-vit-base-patch32")
    clean_env.setenv("DECISION_MEDIA_ROOT", str(tmp_path / "missing"))
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    report = _doctor()
    assert report.ok
    check = next(c for c in report.checks if c.name == "media")
    assert check.status == WARN


def test_media_without_vision_is_not_checked(clean_env, tmp_path):
    clean_env.setenv("DECISION_MEDIA_ROOT", str(tmp_path / "missing"))
    report = _doctor()
    assert report.ok
    check = next(c for c in report.checks if c.name == "media")
    assert check.status == PASS


def test_feedback_parent_file_is_failure(clean_env, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(blocker / "feedback.jsonl"))
    report = _doctor()
    assert not report.ok
    config = next(c for c in report.checks if c.name == "config")
    assert config.status == FAIL
    assert "feedback" in config.detail.lower()
    assert not any(c.name == "feedback" for c in report.checks)


def test_busy_port_is_warning(clean_env):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        report = _doctor(port)
    check = next(c for c in report.checks if c.name == "port")
    assert check.status == WARN
    assert str(port) in check.detail


def test_proxy_with_loopback_backend_is_warning(clean_env):
    clean_env.setenv("HTTP_PROXY", "http://proxy.local:3128")
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    report = _doctor()
    check = next(c for c in report.checks if c.name == "proxy")
    assert check.status == WARN
    assert "NO_PROXY" in check.hint


def test_cli_json_redacts_secrets(clean_env, capsys):
    clean_env.setenv("DECISION_BACKEND", "http")
    clean_env.setenv(
        "DECISION_BACKEND_URL", "https://user:super-secret@example.com/api?token=top"
    )
    clean_env.setenv("DECISION_STATS_TOKEN", "top-secret-token")
    assert main(["doctor", "--json", "--port", str(_free_port())]) == EXIT_OK
    out = capsys.readouterr().out
    assert "super-secret" not in out
    assert "top-secret-token" not in out
    payload = json.loads(out)
    assert payload["command"] == "doctor"
    assert payload["ok"] is True
    assert payload["config"]["backend_url"] == "https://***@example.com/api?<redacted>"
    assert "DECISION_STATS_TOKEN" not in payload["config"]


def test_cli_human_reports_failure_and_hint(clean_env, tmp_path, capsys):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    pack = tmp_path / "broken"
    pack.mkdir()
    (pack / "heads.pt").write_bytes(b"fake")
    (pack / "metadata.json").write_text("{not json", encoding="utf-8")
    assert main(["doctor", "--port", str(_free_port())]) == EXIT_USAGE
    out = capsys.readouterr().out
    assert "FAIL" in out
    assert "decision doctor" in out
    assert "hint:" in out
    assert "PASS" in out


def test_format_report_includes_summary(clean_env, tmp_path):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    text = format_report(_doctor())
    assert "PASS" in text
    assert "FAIL 0" in text


def test_doctor_does_not_import_server(clean_env):
    """Doctor, как и dry-run, не поднимает приложение и не читает веса."""
    import subprocess
    import sys

    code = (
        "import sys, api.cli\n"
        "try:\n"
        "    api.cli.main(['doctor', '--json', '--port', '65500'])\n"
        "except SystemExit:\n"
        "    pass\n"
        "assert 'api.server.main' not in sys.modules\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("DECISION_")}
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_invalid_device_fails_with_hint(clean_env):
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "bogus")
    report = _doctor()
    assert not report.ok
    check = next(c for c in report.checks if c.name == "device")
    assert check.status == FAIL
    assert "DECISION_DEVICE" in check.hint


def test_missing_torch_and_transformers_are_failures(
    clean_env, monkeypatch
):
    from api import doctor

    monkeypatch.setattr(doctor, "_version", lambda name: None)
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    report = _doctor()
    assert not report.ok
    statuses = _statuses(report)
    assert statuses["torch"] == FAIL
    assert statuses["transformers"] == FAIL


def test_missing_transformers_with_hash_encoder_passes(clean_env, monkeypatch):
    from api import doctor

    monkeypatch.setattr(doctor, "_version", lambda name: None)
    report = _doctor()
    check = next(c for c in report.checks if c.name == "transformers")
    assert check.status == PASS
    assert "не требуется" in check.detail


def test_media_root_file_is_failure(clean_env, tmp_path):
    path = tmp_path / "media"
    path.write_text("x", encoding="utf-8")
    clean_env.setenv("DECISION_VISION_MODEL_ID", "openai/clip-vit-base-patch32")
    clean_env.setenv("DECISION_MEDIA_ROOT", str(path))
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    report = _doctor()
    assert not report.ok
    check = next(c for c in report.checks if c.name == "media")
    assert check.status == FAIL
    assert "не каталог" in check.detail


def test_feedback_creates_missing_parent(clean_env, tmp_path):
    path = tmp_path / "nested" / "feedback.jsonl"
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(path))
    report = _doctor()
    check = next(c for c in report.checks if c.name == "feedback")
    assert check.status == PASS


def test_feedback_without_cascade_is_not_checked(clean_env, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(blocker / "feedback.jsonl"))
    report = _doctor()
    assert report.ok
    check = next(c for c in report.checks if c.name == "feedback")
    assert check.status == PASS
    assert "cascade" in check.detail


def test_proxy_with_no_proxy_passes(clean_env):
    clean_env.setenv("HTTP_PROXY", "http://proxy.local:3128")
    clean_env.setenv("NO_PROXY", "127.0.0.1,localhost")
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    report = _doctor()
    check = next(c for c in report.checks if c.name == "proxy")
    assert check.status == PASS


def _write_cache(root, *, valid: bool):
    import hashlib

    pack_dir = root / "packs" / "public-gpt2"
    pack_dir.mkdir(parents=True)
    (pack_dir / "heads.pt").write_bytes(b"fake")
    digest = hashlib.sha256(b"fake").hexdigest()
    if not valid:
        digest = "0" * 64
    manifest = {
        "schema_version": "1",
        "packs": [
            {
                "name": "public-gpt2",
                "files": {"heads.pt": {"sha256": digest}},
            }
        ],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_cached_pack_repo_is_verified(clean_env, tmp_path):
    cache = tmp_path / "cache"
    _write_cache(cache / "owner--name" / "v1", valid=True)
    clean_env.delenv("DECISION_CHECKPOINT_DIR", raising=False)
    clean_env.setenv("DECISION_PACK_REPO", "owner/name@v1")
    clean_env.setenv("DECISION_PACK_CACHE", str(cache))
    report = _doctor()
    check = next(c for c in report.checks if c.name == "pack_repo")
    assert check.status == PASS
    assert "1 паков" in check.detail


def test_corrupted_pack_cache_warns(clean_env, tmp_path):
    cache = tmp_path / "cache"
    _write_cache(cache / "owner--name" / "v1", valid=False)
    clean_env.delenv("DECISION_CHECKPOINT_DIR", raising=False)
    clean_env.setenv("DECISION_PACK_REPO", "owner/name@v1")
    clean_env.setenv("DECISION_PACK_CACHE", str(cache))
    report = _doctor()
    assert report.ok
    check = next(c for c in report.checks if c.name == "pack_repo")
    assert check.status == WARN
    assert "перекачает" in check.hint


def test_pack_metadata_not_object_fails(clean_env, tmp_path):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    pack = tmp_path / "list-meta"
    pack.mkdir()
    (pack / "heads.pt").write_bytes(b"fake")
    (pack / "metadata.json").write_text("[]", encoding="utf-8")
    report = _doctor()
    assert not report.ok
    check = next(c for c in report.checks if c.name == "pack:list-meta")
    assert check.status == FAIL
    assert "объектом" in check.detail


def test_pack_dim_mismatch_with_hash_encoder_warns(clean_env, tmp_path):
    """У hash-энкодера dim=64, gpt2-пак на 768 не загрузится."""
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    _write_pack(tmp_path, encoder="gpt2", feature_dim=768)
    report = _doctor()
    assert report.ok
    check = next(c for c in report.checks if c.name == "pack:public-gpt2")
    assert check.status == WARN
    assert "feature_dim" in check.detail


def test_remote_backend_skips_local_packs(clean_env, tmp_path):
    clean_env.setenv("DECISION_BACKEND", "http")
    clean_env.setenv("DECISION_BACKEND_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    pack = tmp_path / "broken"
    pack.mkdir()
    (pack / "metadata.json").write_text("{bad", encoding="utf-8")
    report = _doctor()
    assert report.ok
    check = next(c for c in report.checks if c.name == "packs")
    assert check.status == PASS
    assert "внешний backend" in check.detail


def test_flat_checkpoints_are_recognized(clean_env, tmp_path):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    (tmp_path / "signature.pt").write_bytes(b"fake")
    report = _doctor()
    check = next(c for c in report.checks if c.name == "packs")
    assert check.status == PASS
    assert "без metadata.json" in check.detail


def test_pack_repo_manifest_not_object_warns(clean_env, tmp_path):
    target = tmp_path / "cache" / "owner--name" / "v1"
    target.mkdir(parents=True)
    (target / "manifest.json").write_text("[]", encoding="utf-8")
    clean_env.delenv("DECISION_CHECKPOINT_DIR", raising=False)
    clean_env.setenv("DECISION_PACK_REPO", "owner/name@v1")
    clean_env.setenv("DECISION_PACK_CACHE", str(tmp_path / "cache"))
    report = _doctor()
    assert report.ok
    check = next(c for c in report.checks if c.name == "pack_repo")
    assert check.status == WARN
    assert "кэш" in check.detail


def test_unrelated_no_proxy_is_warning(clean_env):
    clean_env.setenv("HTTP_PROXY", "http://proxy.local:3128")
    clean_env.setenv("NO_PROXY", "example.com")
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    report = _doctor()
    check = next(c for c in report.checks if c.name == "proxy")
    assert check.status == WARN


def test_config_error_becomes_fail_with_hint(clean_env):
    clean_env.setenv("DECISION_UNTRAINED", "bogus")
    report = _doctor()
    assert not report.ok
    check = next(c for c in report.checks if c.name == "config")
    assert check.status == FAIL
    assert "DECISION_UNTRAINED" in check.detail
    assert check.hint


def test_media_existing_dir_passes(clean_env, tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    clean_env.setenv("DECISION_VISION_MODEL_ID", "openai/clip-vit-base-patch32")
    clean_env.setenv("DECISION_MEDIA_ROOT", str(media))
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    report = _doctor()
    check = next(c for c in report.checks if c.name == "media")
    assert check.status == PASS


def test_remote_backend_does_not_need_transformers(clean_env, monkeypatch):
    from api import doctor

    monkeypatch.setattr(doctor, "_version", lambda name: None)
    clean_env.setenv("DECISION_BACKEND", "http")
    clean_env.setenv("DECISION_BACKEND_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    report = _doctor()
    check = next(c for c in report.checks if c.name == "transformers")
    assert check.status == PASS
    assert "не требуется" in check.detail


def test_pack_dim_mismatch_with_default_encoder_dim_warns(clean_env, tmp_path):
    """Без DECISION_FEATURE_DIM у gpt2 dim=768, пак на 512 не загрузится."""
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    _write_pack(tmp_path, encoder="gpt2", feature_dim=512)
    report = _doctor()
    check = next(c for c in report.checks if c.name == "pack:public-gpt2")
    assert check.status == WARN
    assert "768" in check.detail


def test_feedback_path_directory_fails(clean_env, tmp_path):
    directory = tmp_path / "journal"
    directory.mkdir()
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(directory))
    report = _doctor()
    assert not report.ok
    config = next(c for c in report.checks if c.name == "config")
    assert config.status == FAIL
    assert "directory" in config.detail


def test_media_without_root_warns(clean_env):
    clean_env.setenv("DECISION_VISION_MODEL_ID", "openai/clip-vit-base-patch32")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    report = _doctor()
    check = next(c for c in report.checks if c.name == "media")
    assert check.status == WARN
    assert "DECISION_MEDIA_ROOT" in check.detail


@pytest.mark.parametrize(
    "value", [".localhost", "127.0.0.1:8000", "[::1]", "127.0.0.0/8", "*"]
)
def test_no_proxy_forms_cover_loopback(clean_env, value):
    clean_env.setenv("HTTP_PROXY", "http://proxy.local:3128")
    clean_env.setenv("NO_PROXY", value)
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    report = _doctor()
    check = next(c for c in report.checks if c.name == "proxy")
    assert check.status == PASS


def test_float_feature_dim_pack_passes(clean_env, tmp_path):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    clean_env.setenv("DECISION_MODEL_ID", "openai-community/gpt2")
    clean_env.setenv("DECISION_DEVICE", "cpu")
    clean_env.setenv("DECISION_DTYPE", "float32")
    _write_pack(tmp_path, encoder="gpt2", feature_dim=768.0)
    report = _doctor()
    check = next(c for c in report.checks if c.name == "pack:public-gpt2")
    assert check.status == PASS


def test_doctor_accepts_sqlite_feedback(clean_env, tmp_path):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_FEEDBACK_BACKEND", "sqlite")
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(tmp_path / "feedback.sqlite"))
    report = _doctor()
    assert report.ok
    check = next(c for c in report.checks if c.name == "feedback")
    assert check.status == PASS


def test_doctor_rejects_unknown_feedback_backend(clean_env, tmp_path):
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_FEEDBACK_BACKEND", "magic")
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(tmp_path / "feedback.jsonl"))
    report = _doctor()
    assert not report.ok
    config = next(c for c in report.checks if c.name == "config")
    assert "DECISION_FEEDBACK_BACKEND" in config.detail


def test_doctor_rejects_jsonl_file_for_sqlite_backend(clean_env, tmp_path):
    path = tmp_path / "feedback.jsonl"
    path.write_text('{"v": 1, "kind": "benefit"}\n', encoding="utf-8")
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_FEEDBACK_BACKEND", "sqlite")
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(path))
    report = _doctor()
    assert not report.ok
    check = next(c for c in report.checks if c.name == "feedback")
    assert check.status == FAIL
    assert "SQLite" in check.detail
    assert "JSONL" in check.hint


def test_doctor_accepts_empty_sqlite_journal(clean_env, tmp_path):
    path = tmp_path / "empty.sqlite"
    path.write_bytes(b"")
    clean_env.setenv("DECISION_BACKEND", "cascade")
    clean_env.setenv("DECISION_CASCADE_FALLBACK_URL", "http://127.0.0.1:9000")
    clean_env.setenv("DECISION_FEEDBACK_BACKEND", "sqlite")
    clean_env.setenv("DECISION_FEEDBACK_PATH", str(path))
    report = _doctor()
    check = next(c for c in report.checks if c.name == "feedback")
    assert check.status == PASS
    assert "пустой" in check.detail


def test_doctor_ffmpeg_not_required_without_vision(clean_env, tmp_path):
    clean_env.setenv("DECISION_CHECKPOINT_DIR", str(tmp_path))
    report = _doctor()
    check = next(c for c in report.checks if c.name == "ffmpeg")
    assert check.status == PASS
    assert "не требуется" in check.detail


def test_doctor_video_on_without_ffmpeg_fails(clean_env, tmp_path, monkeypatch):
    from src.media import video

    clean_env.setenv("DECISION_VISION_MODEL_ID", "openai/clip-vit-base-patch32")
    clean_env.setenv("DECISION_MEDIA_ROOT", str(tmp_path))
    clean_env.setenv("DECISION_VIDEO", "on")
    monkeypatch.setattr(video.shutil, "which", lambda name: None)
    report = _doctor()
    check = next(c for c in report.checks if c.name == "ffmpeg")
    assert check.status == FAIL
    assert "DECISION_VIDEO=on" in check.detail


def test_doctor_video_auto_without_ffmpeg_warns(clean_env, tmp_path, monkeypatch):
    from src.media import video

    clean_env.setenv("DECISION_VISION_MODEL_ID", "openai/clip-vit-base-patch32")
    clean_env.setenv("DECISION_MEDIA_ROOT", str(tmp_path))
    clean_env.setenv("DECISION_VIDEO", "auto")
    monkeypatch.setattr(video.shutil, "which", lambda name: None)
    report = _doctor()
    check = next(c for c in report.checks if c.name == "ffmpeg")
    assert check.status == WARN


@pytest.mark.skipif(os.geteuid() == 0, reason="root игнорирует права")
def test_doctor_unreadable_checkpoint_dir_is_failure(clean_env, tmp_path, capsys):
    path = tmp_path / "checkpoints"
    path.mkdir()
    path.chmod(0o000)
    try:
        clean_env.setenv("DECISION_CHECKPOINT_DIR", str(path))
        assert main(["doctor", "--port", str(_free_port())]) == EXIT_USAGE
        out = capsys.readouterr().out
        assert "не читается" in out
        assert "Traceback" not in out
    finally:
        path.chmod(0o755)
