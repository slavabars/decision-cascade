#!/usr/bin/env bash
# Живая анимация змейки на каскаде decision-cascade: очистка экрана и кадр
# на каждом шаге. По умолчанию идёт победный seed 5 с порогом 0.1.
#
# Usage: scripts/play_snake.sh [extra аргументы play.py]
#        scripts/play_snake.sh --seed 11
#        scripts/play_snake.sh --size 12x8     # другое поле (высота чётная)
#        scripts/play_snake.sh --milestone 300   # раскадровка без очистки
#        scripts/play_snake.sh --delay 0         # максимально быстро
#
# Любые аргументы пробрасываются в examples.games.snake.play; --demo включается
# автоматически, если не передан --milestone.
#
# Для нового размера поля голова должна быть обучена на нём же:
#   scripts/play_snake.sh --size 12x8
#     -> python -m examples.games.snake.dataset --size 12x8 --out data/snake/snake-12x8.jsonl
#     -> python -m examples.games.snake.train --data data/snake/snake-12x8.jsonl \
#          --out checkpoints/packs/snake-12x8
#     -> scripts/play_snake.sh --size 12x8 --pack checkpoints/packs/snake-12x8
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-}"
if [[ -z "$python_bin" && -x "$repo_root/.venv/bin/python" ]]; then
  python_bin="$repo_root/.venv/bin/python"
fi
python_bin="${python_bin:-python3}"

cd "$repo_root"

args=("$@")
has_milestone=0
has_demo=0
for a in "${args[@]}"; do
  [[ "$a" == "--milestone" || "$a" == --milestone=* ]] && has_milestone=1
  [[ "$a" == "--demo" ]] && has_demo=1
done

if [[ "$has_milestone" == "0" && "$has_demo" == "0" ]]; then
  args+=(--demo)
fi

exec "$python_bin" -m examples.games.snake.play \
  --pack checkpoints/packs/snake \
  --seed 1005 --threshold 0.1 \
  "${args[@]}"
