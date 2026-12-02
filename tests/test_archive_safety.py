"""Архивы паков проверяются до распаковки в CI."""
from __future__ import annotations

import io
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_archive.py"


def _run(archive: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(archive), *args],
        text=True,
        capture_output=True,
        check=False,
    )


def _add_file(tar: tarfile.TarFile, name: str, data: bytes = b"x") -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def _archive(path: Path, build) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        build(tar)
    return path


def test_valid_archive_passes(tmp_path):
    archive = _archive(
        tmp_path / "packs.tar.gz",
        lambda tar: _add_file(tar, "v1.0.0-weights/public-gpt2/metadata.json"),
    )
    result = _run(archive)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("ok:")


def test_parent_traversal_is_rejected(tmp_path):
    archive = _archive(
        tmp_path / "evil.tar.gz",
        lambda tar: _add_file(tar, "../evil.txt"),
    )
    result = _run(archive)
    assert result.returncode == 1
    assert "unsafe" in result.stderr


def test_absolute_path_is_rejected(tmp_path):
    archive = _archive(
        tmp_path / "absolute.tar.gz",
        lambda tar: _add_file(tar, "/etc/passwd"),
    )
    result = _run(archive)
    assert result.returncode == 1


def test_symlink_is_rejected(tmp_path):
    def build(tar: tarfile.TarFile) -> None:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)

    result = _run(_archive(tmp_path / "link.tar.gz", build))
    assert result.returncode == 1
    assert "links" in result.stderr


def test_hardlink_is_rejected(tmp_path):
    def build(tar: tarfile.TarFile) -> None:
        _add_file(tar, "a")
        info = tarfile.TarInfo("b")
        info.type = tarfile.LNKTYPE
        info.linkname = "a"
        tar.addfile(info)

    result = _run(_archive(tmp_path / "hardlink.tar.gz", build))
    assert result.returncode == 1
    assert "links" in result.stderr


def test_fifo_is_rejected(tmp_path):
    def build(tar: tarfile.TarFile) -> None:
        info = tarfile.TarInfo("pipe")
        info.type = tarfile.FIFOTYPE
        tar.addfile(info)

    result = _run(_archive(tmp_path / "fifo.tar.gz", build))
    assert result.returncode == 1
    assert "special" in result.stderr


def test_truncated_archive_reports_unsafe(tmp_path):
    archive = _archive(
        tmp_path / "packs.tar.gz",
        lambda tar: _add_file(tar, "v1.0.0-weights/public-gpt2/metadata.json"),
    )
    truncated = tmp_path / "truncated.tar.gz"
    truncated.write_bytes(archive.read_bytes()[:60])

    result = _run(truncated)
    assert result.returncode == 1
    assert "unsafe" in result.stderr
    assert "Traceback" not in result.stderr


def test_size_and_member_limits(tmp_path):
    archive = _archive(
        tmp_path / "many.tar.gz",
        lambda tar: (
            _add_file(tar, "a", b"0123456789"),
            _add_file(tar, "b"),
        ),
    )
    assert _run(archive, "--max-bytes", "5").returncode == 1
    assert _run(archive, "--max-members", "1").returncode == 1
