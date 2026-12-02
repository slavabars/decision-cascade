"""Проверяет члены tar.gz перед распаковкой в CI и деплое.

Архив паков скачивается из GitHub Release и распаковывается без root, но
``tar`` всё равно не должен писать вне целевого каталога или создавать
symlink/hardlink/FIFO. Скрипт только читает оглавление и завершается кодом 1,
если архив небезопасен; саму распаковку делает ``tar`` после проверки.
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import zlib
from pathlib import Path, PurePosixPath

DEFAULT_MAX_MEMBERS = 100_000
DEFAULT_MAX_BYTES = 2_000_000_000


def inspect_archive(
    path: str | Path,
    *,
    max_members: int = DEFAULT_MAX_MEMBERS,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[int, int]:
    """Возвращает ``(members, uncompressed_bytes)`` или бросает ``ValueError``."""
    total = 0
    count = 0
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            count += 1
            if count > max_members:
                raise ValueError(f"too many members: more than {max_members}")
            name = member.name
            target = PurePosixPath(name)
            if not name or target.is_absolute() or ".." in target.parts:
                raise ValueError(f"unsafe member name: {name!r}")
            if member.issym() or member.islnk():
                raise ValueError(f"links are not allowed: {name!r}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"special file is not allowed: {name!r}")
            if member.size < 0:
                raise ValueError(f"negative size: {name!r}")
            total += member.size
            if total > max_bytes:
                raise ValueError(f"archive exceeds {max_bytes} uncompressed bytes")
    return count, total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="path to a .tar.gz file")
    parser.add_argument(
        "--max-members",
        type=int,
        default=DEFAULT_MAX_MEMBERS,
        help=f"maximum number of members (default {DEFAULT_MAX_MEMBERS})",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help=f"maximum uncompressed bytes (default {DEFAULT_MAX_BYTES})",
    )
    args = parser.parse_args(argv)
    try:
        count, total = inspect_archive(
            args.archive,
            max_members=args.max_members,
            max_bytes=args.max_bytes,
        )
    except (OSError, tarfile.TarError, ValueError, EOFError, zlib.error) as exc:
        print(f"unsafe archive: {exc}", file=sys.stderr)
        return 1
    print(f"ok: {count} members, {total} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
