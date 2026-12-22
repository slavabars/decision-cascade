"""Hardening systemd-юнита и supply chain: шаблон, рендер, CI и bootstrap."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "deploy" / "systemd" / "decision-api@.service"
COMMON = ROOT / "deploy" / "lib" / "common.sh"

HARDENING = (
    "NoNewPrivileges=yes",
    "PrivateTmp=yes",
    "ProtectSystem=strict",
    "ProtectHome=__PROTECT_HOME__",
    "ProtectKernelTunables=yes",
    "ProtectKernelModules=yes",
    "ProtectControlGroups=yes",
    "RestrictSUIDSGID=yes",
    "RestrictRealtime=yes",
    "LockPersonality=yes",
    "CapabilityBoundingSet=",
    "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6 AF_NETLINK",
    "ReadWritePaths=__PROJECT_DIR__/data __PROJECT_DIR__/.cache",
    "Environment=HF_HOME=__PROJECT_DIR__/.cache/hf",
    "Environment=DECISION_PACK_CACHE=__PROJECT_DIR__/.cache/packs",
    "MemoryMax=",
    "TasksMax=512",
    "UMask=0077",
)


def test_unit_template_contains_hardening():
    unit = TEMPLATE.read_text(encoding="utf-8")
    for directive in HARDENING:
        assert directive in unit, directive


def _render(project: Path, dest: Path):
    return subprocess.run(
        [
            "/bin/bash",
            "-c",
            'source "$1"; render_unit "$2" "$3" "svc" "svcgrp" "$4"',
            "bash",
            str(COMMON),
            str(TEMPLATE),
            str(project),
            str(dest),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=os.environ,
    )


def test_render_hardens_production_path(tmp_path):
    project = tmp_path / "opt" / "decision-model"
    dest = tmp_path / "unit"
    result = _render(project, dest)
    assert result.returncode == 0, result.stderr
    unit = dest.read_text(encoding="utf-8")
    assert "ProtectHome=yes" in unit
    assert f"ReadWritePaths={project}/data {project}/.cache" in unit
    assert "__" not in unit


def test_render_relaxes_protect_home_for_checkout(tmp_path):
    project = Path("/home/alice/decision-model")
    dest = tmp_path / "unit"
    result = _render(project, dest)
    assert result.returncode == 0, result.stderr
    assert "ProtectHome=no" in dest.read_text(encoding="utf-8")


def test_installers_never_run_service_as_root(tmp_path):
    for name in ("ubuntu", "centos"):
        script = (ROOT / "deploy" / name / "install.sh").read_text(encoding="utf-8")
        assert "SUDO_USER:-root" not in script
        assert '"$SERVICE_USER" = "root"' in script
        assert "ensure_state_dirs" in script

        result = subprocess.run(
            ["/bin/bash", str(ROOT / "deploy" / name / "install.sh")],
            env={**os.environ, "DECISION_INSTALL_DIR": "/root/forbidden"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 1
        assert "/root" in result.stderr


def test_bootstrap_uses_lock_and_verified_gh():
    script = (ROOT / "scripts" / "bootstrap-user.sh").read_text(encoding="utf-8")
    assert "UV_VERSION=" in script
    assert "uv sync --frozen" in script
    assert "pyenv" not in script
    assert "checksums.txt" in script
    assert "sha256sum" in script
    # curl|sh остаётся только для установщика uv по версионному URL.
    assert "astral.sh/uv/${UV_VERSION}/install.sh" in script


def test_upgrade_rerenders_unit_and_venv_uses_lock():
    upgrade = (ROOT / "deploy" / "upgrade.sh").read_text(encoding="utf-8")
    assert "install_systemd_unit" in upgrade
    assert "ensure_state_dirs" in upgrade
    common = COMMON.read_text(encoding="utf-8")
    assert 'uv==0.13.0' in common
    assert '"$venv_bin/uv" export --locked' in common
    assert "requirements.lock.txt" in common
    assert "chown -R --reference" in common
    assert "chown -R -P" in common
    restore = (ROOT / "deploy" / "restore.sh").read_text(encoding="utf-8")
    assert "ensure_state_dirs" in restore
    assert restore.index("stop_service") < restore.index("ensure_state_dirs")
    assert upgrade.index("stop_service") < upgrade.index("ensure_state_dirs")


def test_install_lock_script_is_executable():
    script = ROOT / "scripts" / "install-lock.sh"
    assert os.access(script, os.X_OK), "workflows call it directly"


def test_release_build_does_not_use_isolation():
    for name in ("ci.yml", "pypi.yml"):
        text = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        assert "--no-build-isolation" in text, name


def test_ci_installs_from_lock_and_pins_actions():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "scripts/install-lock.sh cpu" in ci
    script = (ROOT / "scripts" / "install-lock.sh").read_text(encoding="utf-8")
    assert "--torch-backend cpu" in script
    assert "uv export --locked" in script
    assert "pip install -r requirements.txt" not in ci
    assert "uv lock --check" in ci

    # publish-mcp.yml, docker.yml и publish-jsr.yml не запускают код проекта:
    # первый публикует server.json через OIDC, второй собирает образ, третий
    # публикует TypeScript SDK в JSR; uv.lock им не нужен.
    # publish-dino.yml тоже не запускает код проекта: только загружает готовый
    # архив голов динозавра в GitHub Release.
    install_free = {
        "publish-mcp.yml",
        "docker.yml",
        "publish-jsr.yml",
        "publish-dino.yml",
        "publish-snake.yml",
    }
    for workflow in (ROOT / ".github" / "workflows").glob("*.yml"):
        text = workflow.read_text(encoding="utf-8")
        for line in text.splitlines():
            if "uses: actions/" in line:
                assert re.search(
                    r"uses: actions/[\w/-]+@[0-9a-f]{40}\b", line
                ), f"unpinned action in {workflow.name}: {line.strip()}"
        assert "pip install -r requirements.txt" not in text, workflow.name
        assert "pip install torch --index-url" not in text, workflow.name
        if workflow.name not in install_free:
            assert 'pip install "uv==0.13.0"' in text, workflow.name
            if workflow.name != "ci.yml":
                assert "scripts/install-lock.sh" in text, workflow.name
        # Секреты публикации не выдаются всему job с установкой зависимостей.
        assert "    env:\n      HF_TOKEN:" not in text, workflow.name
        assert "    env:\n      PYPI_API_TOKEN:" not in text, workflow.name
