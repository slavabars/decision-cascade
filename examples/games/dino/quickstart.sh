#!/usr/bin/env bash
# Быстрый старт: проверяет и при необходимости скачивает обученные головы,
# затем запускает игру в браузере. По умолчанию окно видимое; --headless —
# без окна. Остальные флаги уходят в play_browser (например, --start-speed 25).
#
#   bash examples/games/dino/quickstart.sh
set -euo pipefail

cd "$(dirname "$0")/../../.."

PYTHON="${PYTHON:-.venv/bin/python}"
PACK="${PACK:-checkpoints/packs/dino}"
headless=0
args=()
while (($#)); do
  case "$1" in
    --pack)
      PACK="${2:?нужно значение --pack}"
      shift 2
      ;;
    --pack=*)
      PACK="${1#*=}"
      shift
      ;;
    --headless)
      headless=1
      shift
      ;;
    *)
      args+=("$1")
      shift
      ;;
  esac
done

[[ -x "$PYTHON" ]] || {
  echo "не найден $PYTHON — создайте .venv и установите зависимости" >&2
  exit 1
}

PACK="$PACK" bash examples/games/dino/fetch_heads.sh

if ((headless == 0)); then
  args=(--headed "${args[@]}")
fi

exec "$PYTHON" -m examples.games.dino.play_browser --pack "$PACK" "${args[@]}"
