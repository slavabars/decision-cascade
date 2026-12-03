"""Паки весов с Hugging Face Hub: `DECISION_PACK_REPO` и проверка кэша.

Пак на Хабе — каталог ``packs/<имя>/`` с ``heads.pt``, ``metadata.json`` и
``temperature.json`` плюс ``manifest.json`` с sha256 каждого файла. Если манифест
подписан Ed25519, проверяется и подпись (``DECISION_PACK_PUBKEY[_FILE]`` или
встроенный ключ); ``DECISION_PACK_REQUIRE_SIGNATURE=1`` запрещает неподписанные
манифесты. Здесь разрешается спецификация ``owner/name[@revision]`` в локальный
каталог паков:

- если в кэше уже есть манифест и хэши сходятся, сеть не нужна;
- иначе каталог скачивается через ``snapshot_download`` и проверяется;
- битый кэш перекачивается один раз, а не подсовывается сервису.

Модуль намеренно не импортирует ``huggingface_hub`` на уровне модуля: юнит-тесты
подставляют загрузчик, а сервис без ``DECISION_PACK_REPO`` вообще не трогает Hub.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.pack_signing import (
    SignatureError,
    require_signatures,
    verify_manifest_signature,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1"
DEFAULT_CACHE = Path.home() / ".cache" / "decision-cascade" / "packs"
# Служебные файлы каталога репозитория: текущая ревизия, стек отката и
# исходное имя ``owner/name`` (из имени каталога оно восстанавливается не всегда).
CURRENT_FILE = ".current"
HISTORY_FILE = ".history"
REPO_FILE = ".repo"
ALLOW_PATTERNS = ["manifest.json", "packs/*/*"]
_SAFE_PART = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MAX_REVISION = 128


@dataclass(frozen=True)
class PackSource:
    """Репозиторий и ревизия: ``owner/name`` и тег (по умолчанию ``main``)."""

    repo: str
    revision: str


def _safe_revision(value: str) -> bool:
    """Ревизия может быть веткой с ``/``, но не абсолютной и не с ``..``."""
    if (
        not value
        or len(value) > _MAX_REVISION
        or value.startswith("/")
        or value.endswith("/")
    ):
        return False
    return all(
        part not in {".", ".."} and _SAFE_PART.fullmatch(part) is not None
        for part in value.split("/")
    )


def parse_source(value: str) -> PackSource:
    """Разобрать ``owner/name[@revision]``; мусор — ошибка, а не догадка."""
    repo, _, revision = value.strip().partition("@")
    owner, _, name = repo.partition("/")
    if (
        repo.count("/") != 1
        or not _SAFE_PART.fullmatch(owner)
        or not _SAFE_PART.fullmatch(name)
        or owner in {".", ".."}
        or name in {".", ".."}
    ):
        raise ValueError(
            f"DECISION_PACK_REPO must look like owner/name[@revision], got {value!r}"
        )
    revision = revision or "main"
    if not _safe_revision(revision):
        raise ValueError(f"unsafe pack revision: {revision!r}")
    return PackSource(repo=repo, revision=revision)


def cache_dir() -> Path:
    """Каталог кэша: ``DECISION_PACK_CACHE`` или ``~/.cache/decision-cascade/packs``."""
    value = os.environ.get("DECISION_PACK_CACHE")
    return Path(value).expanduser() if value else DEFAULT_CACHE


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(
    root: Path, *, require_signature: bool | None = None
) -> dict[str, Any]:
    """Проверить манифест, sha256 файлов и подпись; вернуть разобранный манифест."""
    manifest_path = root / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(f"manifest.json is missing in {root}") from exc
    except ValueError as exc:
        raise RuntimeError(f"manifest.json is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise RuntimeError("manifest.json must be an object")  # noqa: TRY004
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(
            "unsupported manifest schema_version: "
            f"{manifest.get('schema_version')!r}"
        )
    packs = manifest.get("packs")
    if not isinstance(packs, list) or not packs:
        raise RuntimeError("manifest has no packs")
    for pack in packs:
        if not isinstance(pack, dict):
            raise RuntimeError(  # noqa: TRY004 - валидация манифеста
                f"pack entry must be an object: {pack!r}"
            )
        name = pack.get("name")
        if (
            not isinstance(name, str)
            or not name
            or "/" in name
            or "\\" in name
            or name in {".", ".."}
        ):
            raise RuntimeError(f"unsafe pack name in manifest: {name!r}")
        files = pack.get("files")
        if not isinstance(files, dict) or not files:
            raise RuntimeError(f"pack {name!r} has no files in manifest")
        for file_name, info in files.items():
            if (
                not isinstance(file_name, str)
                or file_name in {".", ".."}
                or not _SAFE_PART.fullmatch(file_name)
            ):
                raise RuntimeError(f"unsafe pack file name in manifest: {file_name!r}")
            if not isinstance(info, dict):
                raise RuntimeError(  # noqa: TRY004 - валидация манифеста
                    f"pack file metadata must be an object: {file_name}"
                )
            expected = info.get("sha256")
            if not isinstance(expected, str) or not _SAFE_SHA256.fullmatch(expected):
                raise RuntimeError(f"invalid sha256 in manifest: {file_name}")
            pack_root = (root / "packs" / name).resolve()
            path = (pack_root / file_name).resolve()
            if pack_root not in path.parents:
                raise RuntimeError(f"pack file escapes its directory: {file_name}")
            if not path.is_file():
                raise RuntimeError(f"pack file is missing: {file_name}")
            if sha256(path) != expected:
                raise RuntimeError(f"sha256 mismatch: {file_name}")
    if require_signature is None:
        require_signature = require_signatures()
    try:
        verify_manifest_signature(manifest, require=require_signature)
    except SignatureError as exc:
        raise RuntimeError(f"pack signature: {exc}") from exc
    return manifest


def _snapshot_download(**kwargs: Any) -> None:
    """Загрузка с Hub; импорт ленивый, чтобы не тянуть сеть в тестах."""
    from huggingface_hub import snapshot_download

    snapshot_download(**kwargs)


def _base(root: Path | None) -> Path:
    return (root or cache_dir()).expanduser().resolve()


def _repo_dir(base: Path, repo: str) -> Path:
    return base / repo.replace("/", "--")


def _raw_target(base: Path, source: PackSource) -> Path:
    return _repo_dir(base, source.repo) / source.revision


def _target(base: Path, source: PackSource) -> Path:
    """Путь ревизии; symlink допустим только для чтения кэша."""
    target = _raw_target(base, source).resolve()
    if target == base or base not in target.parents:
        raise ValueError(f"pack target escapes cache: {target}")
    return target


def _assert_destructive_safe(base: Path, source: PackSource) -> None:
    """Не удаляем и не перезаписываем кэш через symlink."""
    raw = _raw_target(base, source)
    if raw.is_symlink() or _repo_dir(base, source.repo).is_symlink():
        raise RuntimeError(f"refusing to modify symlinked cache: {raw}")


def _write_repo_marker(base: Path, repo: str) -> None:
    """Хранит исходное ``owner/name``: из имени каталога оно необратимо."""
    path = _repo_dir(base, repo) / REPO_FILE
    try:
        if path.is_file() and path.read_text(encoding="utf-8").strip() == repo:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(repo + "\n", encoding="utf-8")
    except OSError as exc:
        # Маркер нужен только ``list``: read-only кэш должен работать.
        logger.debug("packs: cannot write repo marker %s: %s", path, exc)


def _read_repo_marker(repo_dir: Path) -> str | None:
    try:
        value = (repo_dir / REPO_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not value:
        return None
    try:
        parse_source(value)
    except ValueError:
        return None
    return value


def resolve(
    value: str,
    *,
    root: Path | None = None,
    download: Callable[..., None] | None = None,
) -> Path:
    """Спецификация пака -> локальный каталог ``packs`` (сеть только при промахе)."""
    source = parse_source(value)
    base = _base(root)
    target = _target(base, source)
    downloader = download or _snapshot_download

    if (target / "manifest.json").is_file():
        try:
            verify_manifest(target)
            logger.info("packs: using cached %s@%s", source.repo, source.revision)
            return target / "packs"
        except RuntimeError as exc:
            logger.warning(
                "packs: cache %s is invalid (%s); re-downloading", target, exc
            )
            _assert_destructive_safe(base, source)
            shutil.rmtree(target)

    target.mkdir(parents=True, exist_ok=True)
    downloader(
        repo_id=source.repo,
        revision=source.revision,
        local_dir=str(target),
        allow_patterns=list(ALLOW_PATTERNS),
    )
    verify_manifest(target)
    return target / "packs"


@dataclass(frozen=True)
class PackEntry:
    """Установленная ревизия пака в локальном кэше."""

    repo: str
    revision: str
    path: Path
    packs: tuple[str, ...] = ()
    current: bool = False
    signed: bool = False
    signing_key: str | None = None


def _pack_names(manifest: dict[str, Any]) -> tuple[str, ...]:
    names = []
    for pack in manifest.get("packs", []):
        if isinstance(pack, dict) and isinstance(pack.get("name"), str):
            names.append(pack["name"])
    return tuple(names)


def _signature_info(manifest: dict[str, Any]) -> tuple[bool, str | None]:
    signature = manifest.get("signature")
    if not isinstance(signature, dict):
        return False, None
    key_id = signature.get("key_id")
    return True, key_id if isinstance(key_id, str) else None


def _entry(target: Path, source: PackSource, manifest: dict[str, Any]) -> PackEntry:
    signed, signing_key = _signature_info(manifest)
    return PackEntry(
        repo=source.repo,
        revision=source.revision,
        path=target / "packs",
        packs=_pack_names(manifest),
        signed=signed,
        signing_key=signing_key,
    )


def _current_file(base: Path, repo: str) -> Path:
    return _repo_dir(base, repo) / CURRENT_FILE


def _history_file(base: Path, repo: str) -> Path:
    return _repo_dir(base, repo) / HISTORY_FILE


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_current(value: str, *, root: Path | None = None) -> str | None:
    """Текущая ревизия репозитория из указателя ``.current`` (или ``None``)."""
    source = parse_source(value)
    return _read_text(_current_file(_base(root), source.repo))


def _read_history(base: Path, repo: str) -> list[str]:
    try:
        lines = _history_file(base, repo).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return [line.strip() for line in lines if line.strip()]


def _write_history(base: Path, repo: str, entries: list[str]) -> None:
    path = _history_file(base, repo)
    if not entries:
        path.unlink(missing_ok=True)
        return
    _write_text(path, "\n".join(entries) + "\n")


def _write_current(
    base: Path, source: PackSource, *, remember: bool = True
) -> None:
    path = _current_file(base, source.repo)
    previous = _read_text(path)
    if remember and previous and previous != source.revision:
        history = _read_history(base, source.repo)
        history.append(previous)
        _write_history(base, source.repo, history)
    _write_text(path, source.revision + "\n")


def install(
    value: str,
    *,
    root: Path | None = None,
    download: Callable[..., None] | None = None,
) -> PackEntry:
    """Скачать (или взять из кэша), проверить sha256 и сделать текущей."""
    source = parse_source(value)
    base = _base(root)
    resolve(value, root=base, download=download)
    target = _target(base, source)
    manifest = verify_manifest(target)
    _write_repo_marker(base, source.repo)
    _write_current(base, source)
    signed, signing_key = _signature_info(manifest)
    return PackEntry(
        repo=source.repo,
        revision=source.revision,
        path=target / "packs",
        packs=_pack_names(manifest),
        current=True,
        signed=signed,
        signing_key=signing_key,
    )


def verify(value: str, *, root: Path | None = None) -> PackEntry:
    """Офлайн-проверка установленной ревизии; в сеть не ходит."""
    source = parse_source(value)
    base = _base(root)
    target = _target(base, source)
    if not (target / "manifest.json").is_file():
        raise RuntimeError(
            f"{source.repo}@{source.revision} не установлен в {base}; "
            "сначала decision pack install"
        )
    manifest = verify_manifest(target)
    entry = _entry(target, source, manifest)
    return PackEntry(
        repo=entry.repo,
        revision=entry.revision,
        path=entry.path,
        packs=entry.packs,
        current=read_current(value, root=base) == source.revision,
        signed=entry.signed,
        signing_key=entry.signing_key,
    )


def list_cached(*, root: Path | None = None) -> list[PackEntry]:
    """Все ревизии в кэше; битые манифесты пропускаются, сеть не нужна."""
    base = _base(root)
    if not base.is_dir():
        return []
    entries: list[PackEntry] = []
    for repo_dir in sorted(path for path in base.iterdir() if path.is_dir()):
        repo = _read_repo_marker(repo_dir)
        if repo is None:
            if "--" not in repo_dir.name:
                continue
            candidate = repo_dir.name.replace("--", "/", 1)
            try:
                parse_source(candidate)
            except ValueError:
                continue
            repo = candidate
        current = read_current(repo, root=base)
        for manifest_path in sorted(repo_dir.rglob("manifest.json")):
            revision_dir = manifest_path.parent
            relative = revision_dir.relative_to(repo_dir)
            if relative == Path(".") or any(
                part.startswith(".") for part in relative.parts
            ):
                continue
            revision = relative.as_posix()
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(manifest, dict):
                continue
            signed, signing_key = _signature_info(manifest)
            entries.append(
                PackEntry(
                    repo=repo,
                    revision=revision,
                    path=revision_dir / "packs",
                    packs=_pack_names(manifest),
                    current=revision == current,
                    signed=signed,
                    signing_key=signing_key,
                )
            )
    return entries


def update(
    value: str,
    *,
    root: Path | None = None,
    download: Callable[..., None] | None = None,
) -> PackEntry:
    """Перекачать плавающую ветку (``main``); пин на тег не перезаписывается."""
    source = parse_source(value)
    if "@" in value and source.revision != "main":
        raise RuntimeError(
            f"{source.repo}@{source.revision} — закреплённая ревизия; "
            "обновите её через decision pack install <repo@new>"
        )
    base = _base(root)
    _assert_destructive_safe(base, source)
    target = _target(base, source)
    staging = target.with_name("." + target.name + ".new")
    if staging.is_symlink():
        raise RuntimeError(f"refusing to modify symlinked staging: {staging}")
    if staging.exists():
        shutil.rmtree(staging)
    downloader = download or _snapshot_download
    try:
        staging.mkdir(parents=True)
        downloader(
            repo_id=source.repo,
            revision=source.revision,
            local_dir=str(staging),
            allow_patterns=list(ALLOW_PATTERNS),
        )
        manifest = verify_manifest(staging)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if target.exists():
        shutil.rmtree(target)
    os.replace(staging, target)
    _write_repo_marker(base, source.repo)
    _write_current(base, source)
    return PackEntry(
        repo=source.repo,
        revision=source.revision,
        path=target / "packs",
        packs=_pack_names(manifest),
        current=True,
    )


def rollback(value: str, *, root: Path | None = None) -> PackEntry:
    """Вернуть ``current`` по стеку установок, пропуская пропавшие ревизии."""
    source = parse_source(value)
    base = _base(root)
    current = read_current(value, root=base)
    if current is None:
        raise RuntimeError(
            f"у {source.repo} нет текущей ревизии; сначала decision pack install"
        )
    history = _read_history(base, source.repo)
    while history:
        candidate = history.pop()
        if candidate == current:
            continue
        try:
            target = _target(
                base, PackSource(repo=source.repo, revision=candidate)
            )
        except (ValueError, RuntimeError):
            continue
        if not (target / "manifest.json").is_file():
            continue
        try:
            manifest = verify_manifest(target)
        except RuntimeError:
            continue
        _write_history(base, source.repo, history)
        _write_current(
            base,
            PackSource(repo=source.repo, revision=candidate),
            remember=False,
        )
        return PackEntry(
            repo=source.repo,
            revision=candidate,
            path=target / "packs",
            packs=_pack_names(manifest),
            current=True,
        )
    raise RuntimeError(
        f"у {source.repo} нет предыдущей установленной ревизии для отката"
    )
