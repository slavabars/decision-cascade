"""Бэкап не отдаёт секреты всем, restore не пишет вне проекта."""
from __future__ import annotations

import io
import os
import shlex
import stat
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "deploy" / "lib" / "common.sh"


def _run(script: str, backup_root: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["DECISION_BACKUP_ROOT"] = str(backup_root)
    return subprocess.run(
        ["bash", "-c", f"set -u; source {shlex.quote(str(COMMON))}; {script}"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("SECRET=1\n", encoding="utf-8")
    pack = project / "checkpoints" / "packs" / "demo"
    pack.mkdir(parents=True)
    (pack / "metadata.json").write_text("{}", encoding="utf-8")
    return project


def test_backup_is_private_and_restore_roundtrips(tmp_path):
    project = _project(tmp_path)
    backup_root = tmp_path / "backups"
    result = _run(f'backup_state {shlex.quote(str(project))}', backup_root)
    assert result.returncode == 0, result.stderr
    archive = Path(result.stdout.strip())
    assert archive.is_file()
    assert stat.S_IMODE(archive.stat().st_mode) == 0o600
    assert stat.S_IMODE(backup_root.stat().st_mode) == 0o700

    (project / ".env").unlink()
    restored = _run(
        f"restore_state {shlex.quote(str(project))} {shlex.quote(str(archive))}",
        backup_root,
    )
    assert restored.returncode == 0, restored.stderr
    assert (project / ".env").read_text(encoding="utf-8") == "SECRET=1\n"
    assert (project / "checkpoints" / "packs" / "demo" / "metadata.json").is_file()


def test_restore_rejects_parent_traversal(tmp_path):
    project = _project(tmp_path)
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("../evil.txt")
        data = b"pwned"
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    result = _run(
        f"restore_state {shlex.quote(str(project))} {shlex.quote(str(archive))}",
        tmp_path / "backups",
    )
    assert result.returncode != 0
    assert not (tmp_path / "evil.txt").exists()


def test_restore_rejects_fifo(tmp_path):
    project = _project(tmp_path)
    archive = tmp_path / "fifo.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("pipe")
        info.type = tarfile.FIFOTYPE
        tar.addfile(info)

    result = _run(
        f"restore_state {shlex.quote(str(project))} {shlex.quote(str(archive))}",
        tmp_path / "backups",
    )
    assert result.returncode != 0
    assert not (project / "pipe").exists()


def test_restore_rejects_symlinks(tmp_path):
    project = _project(tmp_path)
    archive = tmp_path / "link.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)

    result = _run(
        f"restore_state {shlex.quote(str(project))} {shlex.quote(str(archive))}",
        tmp_path / "backups",
    )
    assert result.returncode != 0
    assert not (project / "link").exists()
