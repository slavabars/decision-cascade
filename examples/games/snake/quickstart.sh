#!/usr/bin/env bash
# Быстрый старт: проверяет и при необходимости скачивает обученные головы,
# затем запускает змейку в анимированном демо-режиме (очистка экрана и кадр на
# каждом шаге). По умолчанию идёт победный seed 1005 с порогом 0.1.
#
#   bash examples/games/snake/quickstart.sh
#   bash examples/games/snake/quickstart.sh --seed 11
#   bash examples/games/snake/quickstart.sh --size 12x8     # другое поле (высота чётная)
#   bash examples/games/snake/quickstart.sh --milestone 300   # раскадровка без очистки
#   bash examples/games/snake/quickstart.sh --delay 0         # максимально быстро
#
# Любые аргументы пробрасываются в examples.games.snake.play; --demo включается
# автоматически, если не передан --milestone. Головы берутся из релиза snake-v1:
# скрипт проверяет пак и скачивает его, если его ещё нет.
#
# Для нового размера поля голова должна быть обучена на нём же:
#   bash examples/games/snake/quickstart.sh --size 12x8
#     -> .venv/bin/python -m examples.games.snake.dataset --size 12x8 --out data/snake/snake-12x8.jsonl
#     -> .venv/bin/python -m examples.games.snake.train --data data/snake/snake-12x8.jsonl \
#          --out checkpoints/packs/snake-12x8
#     -> bash examples/games/snake/quickstart.sh --size 12x8 --pack checkpoints/packs/snake-12x8
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" && -x "$repo_root/.venv/bin/python" ]]; then
  PYTHON="$repo_root/.venv/bin/python"
fi
PYTHON="${PYTHON:-python3}"
command -v "$PYTHON" >/dev/null 2>&1 || [[ -x "$PYTHON" ]] || {
  echo "не найден $PYTHON — создайте .venv и установите зависимости (bash scripts/bootstrap-user.sh)" >&2
  exit 1
}

PACK="${PACK:-checkpoints/packs/snake}"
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
    *)
      args+=("$1")
      shift
      ;;
  esac
done

PACK="$PACK" bash examples/games/snake/fetch_heads.sh

has_milestone=0
has_demo=0
has_seed=0
has_threshold=0
for a in "${args[@]}"; do
  [[ "$a" == "--milestone" || "$a" == --milestone=* ]] && has_milestone=1
  [[ "$a" == "--demo" ]] && has_demo=1
  [[ "$a" == "--seed" || "$a" == --seed=* ]] && has_seed=1
  [[ "$a" == "--threshold" || "$a" == --threshold=* ]] && has_threshold=1
done

if ((has_milestone == 0 && has_demo == 0)); then
  args+=(--demo)
fi

cmd=("$PYTHON" -m examples.games.snake.play --pack "$PACK")
((has_seed)) || cmd+=(--seed 1005)
((has_threshold)) || cmd+=(--threshold 0.1)
cmd+=("${args[@]}")
exec "${cmd[@]}"
