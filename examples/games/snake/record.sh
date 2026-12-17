#!/usr/bin/env bash
# Запись демо-партии в змейку: asciinema -> agg.
#
# Нужны бинарники asciinema и agg (ссылки — в README примера). Обученный пак
# checkpoints/packs/snake проверяется и при отсутствии скачивается из релиза
# snake-v1 через fetch_heads.sh.
#
# Запуск:
#   bash examples/games/snake/record.sh
# Переменные: SEED (1005 — вне датасета), THRESHOLD (0.1), STEPS (6000),
# DELAY (0.01), SPEED (4), FPS (12), OUT, CAST.
set -euo pipefail

cd "$(dirname "$0")/../../.."

PYTHON="${PYTHON:-.venv/bin/python}"
PACK="${PACK:-checkpoints/packs/snake}"
OUT="${OUT:-examples/games/snake/demo.gif}"
CAST="${CAST:-data/snake/demo.cast}"
SEED="${SEED:-1005}"
THRESHOLD="${THRESHOLD:-0.1}"
STEPS="${STEPS:-6000}"
DELAY="${DELAY:-0.01}"
SPEED="${SPEED:-4}"
FPS="${FPS:-12}"

ASCIINEMA="${ASCIINEMA:-$(command -v asciinema || echo .tools/asciinema)}"
AGG="${AGG:-$(command -v agg || echo .tools/agg)}"

for tool in "$ASCIINEMA" "$AGG"; do
  [[ -x "$tool" ]] || {
    echo "нет $tool — скачайте бинарник (см. README примера)" >&2
    exit 1
  }
done
PACK="$PACK" bash examples/games/snake/fetch_heads.sh

mkdir -p "$(dirname "$CAST")" "$(dirname "$OUT")"

"$ASCIINEMA" rec --overwrite --quiet \
  --title "decision-cascade: змейка, need_safe решает, когда идти по циклу" \
  --idle-time-limit 1 \
  --command "$PYTHON -m examples.games.snake.play --pack '$PACK' \
    --seed $SEED --threshold $THRESHOLD --demo \
    --max-steps $STEPS --delay $DELAY" \
  "$CAST"

"$AGG" --theme github-dark --font-family "DejaVu Sans Mono" --font-size 15 \
  --rows 18 --cols 96 --speed "$SPEED" --fps-cap "$FPS" \
  --idle-time-limit 1 --last-frame-duration 4 \
  "$CAST" "$OUT"

echo "GIF  -> $OUT"
echo "cast -> $CAST"
