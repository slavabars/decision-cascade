"""Менеджер паков: install/verify/list/update/rollback на локальном кэше."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from api.cli import EXIT_OK, EXIT_USAGE, main
from src import packs_hub
from src.packs_hub import (
    PackEntry,
    install,
    list_cached,
    read_current,
    rollback,
    update,
    verify,
)


def _downloader(content: bytes = b"heads", *, bad_sha: bool = False):
    def download(*, repo_id, revision, local_dir, allow_patterns=None):
        root = Path(local_dir)
        pack = root / "packs" / "public-gpt2"
        pack.mkdir(parents=True, exist_ok=True)
        (pack / "heads.pt").write_bytes(content)
        (pack / "metadata.json").write_text(
            json.dumps({"encoder": "gpt2"}), encoding="utf-8"
        )
        (pack / "temperature.json").write_text("{}", encoding="utf-8")
        digest = hashlib.sha256(content).hexdigest()
        if bad_sha:
            digest = "0" * 64
        files = {
            "heads.pt": {"sha256": digest},
            "metadata.json": {
                "sha256": hashlib.sha256(
                    (pack / "metadata.json").read_bytes()
                ).hexdigest()
            },
            "temperature.json": {
                "sha256": hashlib.sha256(
                    (pack / "temperature.json").read_bytes()
                ).hexdigest()
            },
        }
        manifest = {
            "schema_version": "1",
            "packs": [{"name": "public-gpt2", "files": files}],
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

    return download


def test_install_verifies_and_sets_current(tmp_path):
    entry = install("owner/name@v1", root=tmp_path, download=_downloader())
    assert isinstance(entry, PackEntry)
    assert entry.repo == "owner/name"
    assert entry.revision == "v1"
    assert entry.packs == ("public-gpt2",)
    assert entry.current is True
    assert (tmp_path / "owner--name" / "v1" / "manifest.json").is_file()
    assert read_current("owner/name", root=tmp_path) == "v1"
    assert (tmp_path / "owner--name" / ".current").read_text().strip() == "v1"


def test_install_rejects_bad_sha256(tmp_path):
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        install(
            "owner/name@v1", root=tmp_path, download=_downloader(bad_sha=True)
        )
    assert read_current("owner/name", root=tmp_path) is None


def test_install_reuses_valid_cache_without_download(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader())

    def fail(**kwargs):
        raise AssertionError("network must not be used for a valid cache")

    entry = install("owner/name@v1", root=tmp_path, download=fail)
    assert entry.current is True


def test_verify_is_offline_and_checks_sha256(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader())
    entry = verify("owner/name@v1", root=tmp_path)
    assert entry.current is True
    assert entry.packs == ("public-gpt2",)

    heads = tmp_path / "owner--name" / "v1" / "packs" / "public-gpt2" / "heads.pt"
    heads.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        verify("owner/name@v1", root=tmp_path)


def test_verify_missing_revision_is_error(tmp_path):
    with pytest.raises(RuntimeError, match="не установлен"):
        verify("owner/name@v1", root=tmp_path)


def test_update_moves_main_to_new_content(tmp_path):
    install("owner/name@main", root=tmp_path, download=_downloader(b"v1"))
    heads = tmp_path / "owner--name" / "main" / "packs" / "public-gpt2" / "heads.pt"
    assert heads.read_bytes() == b"v1"

    update("owner/name", root=tmp_path, download=_downloader(b"v2"))
    assert heads.read_bytes() == b"v2"
    assert read_current("owner/name", root=tmp_path) == "main"


def test_update_refuses_pinned_revision(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader())
    with pytest.raises(RuntimeError, match="закреплённая"):
        update("owner/name@v1", root=tmp_path, download=_downloader(b"v2"))


def test_rollback_switches_current_to_previous(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader(b"v1"))
    install("owner/name@v2", root=tmp_path, download=_downloader(b"v2"))
    assert read_current("owner/name", root=tmp_path) == "v2"

    entry = rollback("owner/name", root=tmp_path)
    assert entry.revision == "v1"
    assert entry.current is True
    assert read_current("owner/name", root=tmp_path) == "v1"


def test_rollback_without_previous_is_error(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader())
    with pytest.raises(RuntimeError, match="нет предыдущей установленной"):
        rollback("owner/name", root=tmp_path)


def test_rollback_without_current_is_error(tmp_path):
    (tmp_path / "owner--name" / "v1").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="нет текущей"):
        rollback("owner/name", root=tmp_path)


def test_list_cached_marks_current_and_skips_broken(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader(b"v1"))
    install("owner/name@v2", root=tmp_path, download=_downloader(b"v2"))
    broken = tmp_path / "owner--name" / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{bad", encoding="utf-8")

    entries = list_cached(root=tmp_path)
    assert [(entry.revision, entry.current) for entry in entries] == [
        ("v1", False),
        ("v2", True),
    ]
    assert entries[0].packs == ("public-gpt2",)


def test_cli_install_list_verify_rollback(
    tmp_path, monkeypatch, capsys
):
    cache = tmp_path / "cache"
    monkeypatch.setattr(
        packs_hub, "_snapshot_download", _downloader(b"v1")
    )
    assert (
        main(
            [
                "pack",
                "install",
                "owner/name@v1",
                "--cache",
                str(cache),
                "--json",
            ]
        )
        == EXIT_OK
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["pack"]["revision"] == "v1"

    assert (
        main(["pack", "list", "--cache", str(cache), "--json"]) == EXIT_OK
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["packs"][0]["current"] is True

    assert (
        main(
            [
                "pack",
                "verify",
                "owner/name@v1",
                "--cache",
                str(cache),
                "--json",
            ]
        )
        == EXIT_OK
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["pack"]["packs"] == ["public-gpt2"]


def test_cli_rollback_prints_env_hint(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"
    install("owner/name@v1", root=cache, download=_downloader(b"v1"))
    install("owner/name@v2", root=cache, download=_downloader(b"v2"))
    assert main(["pack", "rollback", "owner/name", "--cache", str(cache)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "rollback → owner/name@v1" in out
    assert "DECISION_PACK_REPO=owner/name@v1" in out


def test_cli_pack_errors_are_usage_without_traceback(tmp_path, capsys):
    assert (
        main(
            [
                "pack",
                "verify",
                "owner/name@v1",
                "--cache",
                str(tmp_path / "empty"),
                "--json",
            ]
        )
        == EXIT_USAGE
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "не установлен" in payload["error"]


def test_cli_pack_rejects_invalid_repo(capsys):
    assert main(["pack", "install", "not a repo"]) == EXIT_USAGE
    assert "owner/name" in capsys.readouterr().err


def test_cli_pack_list_empty_message(tmp_path, capsys):
    assert main(["pack", "list", "--cache", str(tmp_path)]) == EXIT_OK
    assert "паков в кэше нет" in capsys.readouterr().out


def test_rollback_walks_history_v3_v2_v1(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader(b"v1"))
    install("owner/name@v2", root=tmp_path, download=_downloader(b"v2"))
    install("owner/name@v3", root=tmp_path, download=_downloader(b"v3"))

    assert rollback("owner/name", root=tmp_path).revision == "v2"
    assert rollback("owner/name", root=tmp_path).revision == "v1"
    with pytest.raises(RuntimeError, match="нет предыдущей"):
        rollback("owner/name", root=tmp_path)


def test_failed_update_keeps_working_cache(tmp_path):
    install("owner/name@main", root=tmp_path, download=_downloader(b"v1"))

    def offline(**kwargs):
        raise OSError("network is down")

    with pytest.raises(OSError, match="network is down"):
        update("owner/name", root=tmp_path, download=offline)

    heads = tmp_path / "owner--name" / "main" / "packs" / "public-gpt2" / "heads.pt"
    assert heads.read_bytes() == b"v1"
    assert verify("owner/name@main", root=tmp_path).current is True
    assert not (tmp_path / "owner--name" / ".main.new").exists()


def test_update_refuses_symlinked_revision(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader(b"v1"))
    repo_dir = tmp_path / "owner--name"
    (repo_dir / "main").symlink_to(repo_dir / "v1", target_is_directory=True)

    with pytest.raises(RuntimeError, match="symlink"):
        update("owner/name", root=tmp_path, download=_downloader(b"v2"))
    heads = repo_dir / "v1" / "packs" / "public-gpt2" / "heads.pt"
    assert heads.read_bytes() == b"v1"


def test_branch_revision_with_slash_is_listed_and_rolled_back(tmp_path):
    install("owner/name@feature/x", root=tmp_path, download=_downloader(b"x"))
    install("owner/name@main", root=tmp_path, download=_downloader(b"main"))

    revisions = {entry.revision for entry in list_cached(root=tmp_path)}
    assert {"feature/x", "main"} <= revisions
    assert rollback("owner/name", root=tmp_path).revision == "feature/x"


def test_repo_name_with_double_dash_keeps_identity(tmp_path):
    repo = "a--b/c"
    install(f"{repo}@v1", root=tmp_path, download=_downloader())
    entries = list_cached(root=tmp_path)
    assert [entry.repo for entry in entries] == [repo]
    assert read_current(repo, root=tmp_path) == "v1"


def test_list_skips_foreign_cache_directories(tmp_path):
    (tmp_path / "weird--").mkdir()
    install("owner/name@v1", root=tmp_path, download=_downloader())
    entries = list_cached(root=tmp_path)
    assert [entry.revision for entry in entries] == ["v1"]


def test_cli_missing_huggingface_hub_is_usage_error(tmp_path, monkeypatch, capsys):
    def missing(**kwargs):
        raise ModuleNotFoundError("huggingface_hub")

    monkeypatch.setattr(packs_hub, "_snapshot_download", missing)
    assert (
        main(
            [
                "pack",
                "install",
                "owner/name@v1",
                "--cache",
                str(tmp_path),
                "--json",
            ]
        )
        == EXIT_USAGE
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "huggingface_hub" in payload["error"]


def test_resolve_does_not_write_to_valid_cache(tmp_path, monkeypatch):
    install("owner/name@v1", root=tmp_path, download=_downloader())
    marker = tmp_path / "owner--name" / packs_hub.REPO_FILE
    marker.unlink()

    def forbidden(*args, **kwargs):
        raise AssertionError("resolve must not write to a cache hit")

    monkeypatch.setattr(packs_hub, "_write_repo_marker", forbidden)
    from src.packs_hub import resolve

    assert resolve("owner/name@v1", root=tmp_path) == (
        tmp_path / "owner--name" / "v1" / "packs"
    )


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root игнорирует права на запись",
)
def test_resolve_works_with_read_only_cache(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader())
    repo = tmp_path / "owner--name"
    (repo / packs_hub.REPO_FILE).unlink()
    paths = [
        tmp_path,
        repo,
        repo / "v1",
        repo / "v1" / "packs",
        repo / "v1" / "packs" / "public-gpt2",
    ]
    for path in reversed(paths):
        path.chmod(0o555)
    try:
        from src.packs_hub import resolve

        assert resolve("owner/name@v1", root=tmp_path) == (
            repo / "v1" / "packs"
        )
    finally:
        for path in paths:
            path.chmod(0o755)


def test_verify_allows_symlinked_revision(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader())
    repo = tmp_path / "owner--name"
    (repo / "main").symlink_to(repo / "v1", target_is_directory=True)

    assert verify("owner/name@main", root=tmp_path).packs == ("public-gpt2",)


def test_rollback_skips_missing_revision(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader(b"v1"))
    install("owner/name@v2", root=tmp_path, download=_downloader(b"v2"))
    install("owner/name@v3", root=tmp_path, download=_downloader(b"v3"))
    import shutil

    shutil.rmtree(tmp_path / "owner--name" / "v2")

    assert rollback("owner/name", root=tmp_path).revision == "v1"


def test_rollback_skips_corrupted_revision(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader(b"v1"))
    install("owner/name@v2", root=tmp_path, download=_downloader(b"v2"))
    install("owner/name@v3", root=tmp_path, download=_downloader(b"v3"))
    broken = tmp_path / "owner--name" / "v2" / "manifest.json"
    broken.write_text("{bad", encoding="utf-8")

    assert rollback("owner/name", root=tmp_path).revision == "v1"


def test_update_replaces_stale_staging(tmp_path):
    install("owner/name@main", root=tmp_path, download=_downloader(b"v1"))
    staging = tmp_path / "owner--name" / ".main.new"
    staging.mkdir()
    (staging / "junk").write_text("x", encoding="utf-8")

    entry = update("owner/name", root=tmp_path, download=_downloader(b"v2"))
    assert entry.current is True
    heads = tmp_path / "owner--name" / "main" / "packs" / "public-gpt2" / "heads.pt"
    assert heads.read_bytes() == b"v2"
    assert not staging.exists()


def test_invalid_repo_marker_falls_back_to_directory_name(tmp_path):
    install("owner/name@v1", root=tmp_path, download=_downloader())
    marker = tmp_path / "owner--name" / packs_hub.REPO_FILE
    marker.write_text("not a repo\n", encoding="utf-8")

    assert [entry.repo for entry in list_cached(root=tmp_path)] == [
        "owner/name"
    ]
