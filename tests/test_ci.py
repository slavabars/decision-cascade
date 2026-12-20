"""Гейты CI не должны тихо исчезнуть из workflow-файлов."""
from __future__ import annotations

from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def test_ci_keeps_quality_gates():
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    for gate in (
        "ruff check",
        "shellcheck",
        "uv lock --check",
        "pip-audit",
        "pytest",
        "--cov=src",
        "smoke_wheel.sh",
    ):
        assert gate in ci, f"в CI пропал гейт: {gate}"


def test_nightly_workflow_runs_quality_regression():
    nightly = (WORKFLOWS / "nightly.yml").read_text(encoding="utf-8")
    assert "schedule:" in nightly
    assert "eval.nightly" in nightly
    assert "*-weights.tar.gz" in nightly
    assert "upload-artifact" in nightly


def test_nightlies_take_packs_from_library_release_not_latest():
    # Релизы отдельных наборов весов (snake-v1, dino-v1) тоже становятся
    # Latest, но не содержат public-gpt2/routerbench-gpt2.
    for name in ("nightly.yml", "nightly-gpu.yml"):
        text = (WORKFLOWS / name).read_text(encoding="utf-8")
        assert "gh release download --pattern" not in text, (
            f"{name} качает паки из Latest вместо релиза vX.Y.Z"
        )
        assert 'gh release download "$PACKS_RELEASE"' in text
        assert r'test("^v[0-9]+\\.[0-9]+\\.[0-9]+$")' in text


def test_nightly_gpu_cleans_cache_after_testing():
    text = (WORKFLOWS / "nightly-gpu.yml").read_text(encoding="utf-8")
    assert "actions/cache/restore@" in text
    assert "actions/cache/save@" in text
    assert "Clean up test cache" in text
    assert 'rm -rf "$HF_HOME"' in text
    save_at = text.index("Save Hugging Face models")
    clean_at = text.index("Clean up test cache")
    assert save_at < clean_at, "кэш нужно сохранить до очистки раннера"


def test_workflows_verify_archives_before_extracting():
    for name in ("nightly.yml", "nightly-gpu.yml", "publish-hf.yml"):
        text = (WORKFLOWS / name).read_text(encoding="utf-8")
        assert "verify_archive.py" in text, f"{name} распаковывает архив без проверки"
        verify_at = text.index("verify_archive.py")
        extract_at = text.index("tar -xzf")
        assert verify_at < extract_at, f"{name}: проверка должна идти до tar -xzf"


def test_workflows_do_not_use_sudo():
    for path in WORKFLOWS.glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        assert "sudo " not in text, f"{path.name} требует root"


def test_publish_hf_is_gated_and_does_not_leak_token():
    text = (WORKFLOWS / "publish-hf.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch" in text
    assert "HF_PUBLISH_ENABLED" in text
    assert "secrets.HF_TOKEN" in text
    assert "publish_hf" in text
    assert "--verify" in text or "snapshot_download" in text
    # токен не должен попадать в аргументы командной строки или вывод
    assert "print(token" not in text
    assert "HF_TOKEN=" not in text
