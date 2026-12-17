#!/usr/bin/env bash
# Запись демо Chrome Dinosaur Game в GIF (Playwright video -> ffmpeg).
#
# Нужны: системный Chrome (или chromium), Playwright и пак голов:
#   .venv/bin/pip install "decision-cascade[dino]"
#   .venv/bin/python -m examples.games.dino.train --data data/dino/dino.jsonl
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

[[ -f "$PACK/metadata.json" ]] || {
  echo "нет пака $PACK — сначала обучите его (см. examples/games/dino/README.md)" >&2
  exit 1
}

exec "$PYTHON" -m examples.games.dino.record_gif \
  --pack "$PACK" --out "$OUT" --duration "$DURATION" --start-speed "$START_SPEED"
