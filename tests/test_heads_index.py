"""Общий индекс голов: попадания, инвалидация и безопасность путей."""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from api.server.service import DecisionService
from src.decision_head.heads import DecisionHeads
from src.heads_index import SharedHeadsIndex
from src.sampler.questions import NoulSpec, questions_signature


def _pack(tmp_path: Path) -> tuple[Path, Path, dict[str, NoulSpec]]:
    """Каталог чекпоинтов с одним паком и его ``heads.pt``."""
    specs = {"urgent": NoulSpec("Срочно?")}
    root = tmp_path / "checkpoints"
    pack = root / "demo"
    DecisionHeads(8, specs, seed=0).save_checkpoint(pack / "heads.pt")
    (pack / "metadata.json").write_text(
        json.dumps(
            {
                "feature_dim": 8,
                "questions_signature": questions_signature(specs),
            }
        ),
        encoding="utf-8",
    )
    return root, pack / "heads.pt", specs


def _key(root: Path, specs: dict, index: SharedHeadsIndex) -> str:
    return index.make_key(
        root, questions_signature(specs), 8, "linear", None
    )


def test_roundtrip_records_hit(tmp_path):
    root, chosen, specs = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    key = _key(root, specs, index)

    index.store(key, root, chosen)
    assert index.lookup(key, root) == chosen.resolve()

    stats = index.stats()
    assert stats["writes"] == 1
    assert stats["hits"] == 1
    assert stats["misses"] == 0
    assert stats["entries"] == 1


def test_changed_checkpoint_is_stale(tmp_path):
    root, chosen, specs = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    key = _key(root, specs, index)
    index.store(key, root, chosen)

    stat = chosen.stat()
    os.utime(chosen, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    assert index.lookup(key, root) is None
    assert index.stats()["stale"] == 1


def test_changed_metadata_is_stale(tmp_path):
    root, chosen, specs = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    key = _key(root, specs, index)
    index.store(key, root, chosen)

    metadata = chosen.parent / "metadata.json"
    stat = metadata.stat()
    os.utime(metadata, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    assert index.lookup(key, root) is None


def test_new_pack_invalidates_root(tmp_path):
    root, chosen, specs = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    key = _key(root, specs, index)
    index.store(key, root, chosen)

    (root / "new").mkdir()

    assert index.lookup(key, root) is None


def test_corrupted_index_is_ignored(tmp_path):
    root, _, specs = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    index.path.write_text("{not json", encoding="utf-8")

    assert index.lookup(_key(root, specs, index), root) is None
    assert index.stats()["errors"] == 1


def test_path_traversal_is_rejected(tmp_path):
    root, _, specs = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    key = _key(root, specs, index)
    index.path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": {
                    key: {
                        "checkpoint_dir": str(root.resolve()),
                        "path": "../../etc/passwd",
                        "mtime_ns": 0,
                        "size": 0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    assert index.lookup(key, root) is None


def test_concurrent_stores_keep_all_entries(tmp_path):
    root, chosen, _ = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")

    def store(number: int) -> None:
        index.store(f"key-{number}", root, chosen)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(store, range(8)))

    assert index.stats()["entries"] == 8
    for number in range(8):
        assert index.lookup(f"key-{number}", root) == chosen.resolve()


def test_max_entries_prunes_oldest(tmp_path):
    root, chosen, _ = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index", max_entries=2)

    index.store("old", root, chosen)
    index.store("middle", root, chosen)
    index.store("new", root, chosen)

    payload = json.loads(index.path.read_text(encoding="utf-8"))
    assert set(payload["entries"]) == {"middle", "new"}


def test_service_uses_shared_index(tmp_path):
    root, chosen, specs = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    service = DecisionService(dim=8, checkpoint_dir=root, heads_index=index)

    assert service._find_checkpoint(specs, 8) == chosen
    assert service.info()["heads_index"]["writes"] == 1
    assert service._find_checkpoint(specs, 8) == chosen
    assert service.info()["heads_index"]["hits"] == 1


def test_service_without_index_reports_disabled(tmp_path):
    root, _, _ = _pack(tmp_path)
    service = DecisionService(dim=8, checkpoint_dir=root)

    assert service.info()["heads_index"] == {"enabled": False}


def test_index_rejects_file_as_directory(tmp_path):
    path = tmp_path / "index"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        SharedHeadsIndex(path)


def test_env_switch_is_optional(monkeypatch, tmp_path):
    from api.server import main

    monkeypatch.delenv("DECISION_HEADS_INDEX_DIR", raising=False)
    assert main._heads_index() is None

    monkeypatch.setenv("DECISION_HEADS_INDEX_DIR", str(tmp_path / "index"))
    index = main._heads_index()
    assert isinstance(index, SharedHeadsIndex)
    assert index.directory == tmp_path / "index"


def test_env_switch_rejects_file(monkeypatch, tmp_path):
    from api.server import main

    path = tmp_path / "index"
    path.write_text("", encoding="utf-8")
    monkeypatch.setenv("DECISION_HEADS_INDEX_DIR", str(path))

    with pytest.raises(RuntimeError, match="DECISION_HEADS_INDEX_DIR"):
        main._heads_index()


def test_rejects_invalid_max_entries(tmp_path):
    with pytest.raises(ValueError):
        SharedHeadsIndex(tmp_path / "index", max_entries=0)


def test_absolute_path_is_rejected(tmp_path):
    root, _, specs = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    key = _key(root, specs, index)
    index.path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": {
                    key: {
                        "checkpoint_dir": str(root.resolve()),
                        "path": "/etc/passwd",
                        "mtime_ns": 0,
                        "size": 0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    assert index.lookup(key, root) is None


def test_missing_metadata_is_stale(tmp_path):
    root, chosen, specs = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    key = _key(root, specs, index)
    index.store(key, root, chosen)

    (chosen.parent / "metadata.json").unlink()

    assert index.lookup(key, root) is None


def test_store_outside_root_is_ignored(tmp_path):
    root, _, _ = _pack(tmp_path)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"x")
    index = SharedHeadsIndex(tmp_path / "index")

    index.store("key", root, outside)

    assert index.stats()["writes"] == 0
    assert index.stats()["entries"] == 0


def test_different_checkpoint_dir_is_stale(tmp_path):
    root, chosen, specs = _pack(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    index = SharedHeadsIndex(tmp_path / "index")
    key = _key(root, specs, index)
    index.store(key, root, chosen)

    assert index.lookup(key, other) is None


def test_write_error_is_counted(tmp_path):
    if os.geteuid() == 0:  # pragma: no cover - root игнорирует права
        pytest.skip("permissions are not enforced for root")
    root, chosen, _ = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    os.chmod(index.directory, 0o500)
    try:
        index.store("key", root, chosen)
    finally:
        os.chmod(index.directory, 0o700)

    assert index.stats()["errors"] == 1


def test_clear_removes_file_and_resets(tmp_path):
    root, chosen, _ = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    index.store("key", root, chosen)
    assert index.path.is_file()

    index.clear()

    assert not index.path.exists()
    stats = index.stats()
    assert stats["entries"] == 0
    assert stats["writes"] == 0


def test_sha_verification_detects_content_swap(tmp_path):
    root, chosen, specs = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index", verify_sha=True)
    key = _key(root, specs, index)
    index.store(key, root, chosen)
    stat = chosen.stat()

    with chosen.open("r+b") as handle:
        first = handle.read(1)
        handle.seek(0)
        handle.write(b"X" if first != b"X" else b"Y")
    os.utime(chosen, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert chosen.stat().st_mtime_ns == stat.st_mtime_ns
    assert index.lookup(key, root) is None
    assert index.stats()["stale"] == 1


def test_env_sha_verification_flag(monkeypatch, tmp_path):
    from api.server import main

    monkeypatch.setenv("DECISION_HEADS_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("DECISION_HEADS_INDEX_VERIFY_SHA", "1")
    index = main._heads_index()
    assert index is not None and index.verify_sha is True


def test_corrupted_updated_at_does_not_raise(tmp_path):
    root, chosen, _ = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index", max_entries=2)
    index.path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": {
                    "a": {"updated_at": "not-a-number"},
                    "b": {"updated_at": None},
                },
            }
        ),
        encoding="utf-8",
    )

    index.store("new", root, chosen)

    assert index.stats()["entries"] == 2


def test_symlink_outside_root_is_rejected(tmp_path):
    root, _, specs = _pack(tmp_path)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"x")
    link = root / "evil.pt"
    link.symlink_to(outside)
    index = SharedHeadsIndex(tmp_path / "index")
    key = _key(root, specs, index)
    index.path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": {
                    key: {
                        "checkpoint_dir": str(root.resolve()),
                        "path": "evil.pt",
                        "mtime_ns": link.stat().st_mtime_ns,
                        "size": link.stat().st_size,
                        "dir_mtime_ns": root.stat().st_mtime_ns,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    assert index.lookup(key, root) is None


def test_index_files_have_private_permissions(tmp_path):
    import stat

    root, chosen, _ = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    index.store("key", root, chosen)

    assert stat.S_IMODE(index.directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(index.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(index.lock_path.stat().st_mode) == 0o600


def test_wide_directory_permissions_are_reported(tmp_path, caplog):
    path = tmp_path / "index"
    path.mkdir()
    path.chmod(0o777)
    SharedHeadsIndex(path)

    assert any("expected 0700" in record.message for record in caplog.records)


def test_incompatible_version_is_ignored(tmp_path):
    root, chosen, specs = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")
    index.store(_key(root, specs, index), root, chosen)
    payload = json.loads(index.path.read_text(encoding="utf-8"))
    payload["version"] = 999
    index.path.write_text(json.dumps(payload), encoding="utf-8")

    assert index.lookup(_key(root, specs, index), root) is None
    assert index.stats()["errors"] == 1


def test_busy_lock_times_out_without_raising(tmp_path, monkeypatch):
    import src.heads_index as module

    root, chosen, _ = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")

    def busy(*_args, **_kwargs):
        raise BlockingIOError

    monkeypatch.setattr(module.fcntl, "flock", busy)
    monkeypatch.setattr(module, "LOCK_TIMEOUT_SECONDS", 0.001)

    index.store("key", root, chosen)

    assert index.stats()["errors"] == 1


def test_service_rejects_index_at_checkpoint_root(monkeypatch, tmp_path):
    from api.server import main

    root, _, _ = _pack(tmp_path)
    monkeypatch.setenv("DECISION_CHECKPOINT_DIR", str(root))
    monkeypatch.setenv("DECISION_HEADS_INDEX_DIR", str(root))
    monkeypatch.delenv("DECISION_PACK_REPO", raising=False)
    monkeypatch.delenv("DECISION_MODEL_ID", raising=False)

    with pytest.raises(RuntimeError, match="must not be the"):
        main.create_service()


def test_service_warns_on_nested_index(monkeypatch, tmp_path, caplog):
    from api.server import main

    root, _, _ = _pack(tmp_path)
    monkeypatch.setenv("DECISION_CHECKPOINT_DIR", str(root))
    monkeypatch.setenv("DECISION_HEADS_INDEX_DIR", str(root / "index"))
    monkeypatch.delenv("DECISION_PACK_REPO", raising=False)
    monkeypatch.delenv("DECISION_MODEL_ID", raising=False)
    monkeypatch.delenv("DECISION_HEADS_INDEX_VERIFY_SHA", raising=False)

    service = main.create_service()

    assert service._heads_index is not None
    assert any("inside checkpoint dir" in record.message for record in caplog.records)


def test_store_keeps_caller_dir_mtime(tmp_path):
    root, chosen, _ = _pack(tmp_path)
    index = SharedHeadsIndex(tmp_path / "index")

    index.store("key", root, chosen, dir_mtime_ns=12345)

    payload = json.loads(index.path.read_text(encoding="utf-8"))
    assert payload["entries"]["key"]["dir_mtime_ns"] == 12345


def test_service_starts_with_external_index(monkeypatch, tmp_path):
    from api.server import main

    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    index_dir = tmp_path / "index"
    monkeypatch.setenv("DECISION_CHECKPOINT_DIR", str(checkpoints))
    monkeypatch.setenv("DECISION_HEADS_INDEX_DIR", str(index_dir))
    monkeypatch.delenv("DECISION_PACK_REPO", raising=False)
    monkeypatch.delenv("DECISION_MODEL_ID", raising=False)
    monkeypatch.delenv("DECISION_HEADS_INDEX_VERIFY_SHA", raising=False)

    service = main.create_service()

    assert service._heads_index is not None
    assert service._heads_index.directory == index_dir
