#!/usr/bin/env bash
# Запись демо Chrome Dinosaur Game в GIF (Playwright video -> ffmpeg).
#
# Нужны: системный Chrome (или chromium), Playwright и ffmpeg. Обученные
# головы проверяются и при отсутствии скачиваются из релиза dino-v1.
#   .venv/bin/pip install "decision-cascade[dino]"
#
# Запуск:
#   bash examples/games/dino/record.sh
set -euo pipefail

cd "$(dirname "$0")/../../.."

PYTHON="${PYTHON:-.venv/bin/python}"
PACK="${PACK:-checkpoints/packs/dino}"
OUT="${OUT:-examples/games/dino/demo.gif}"
DURATION="${DURATION:-20}"
START_SPEED="${START_SPEED:-25}"

PACK="$PACK" bash examples/games/dino/fetch_heads.sh

exec "$PYTHON" -m examples.games.dino.record_gif \
  --pack "$PACK" --out "$OUT" --duration "$DURATION" --start-speed "$START_SPEED"
