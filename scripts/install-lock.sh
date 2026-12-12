#!/usr/bin/env bash
# Установка зависимостей из uv.lock для CI и релизных workflow.
# Использование: scripts/install-lock.sh [cpu|gpu]
# cpu — CPU-only torch (без nvidia/cuda/triton), gpu — torch из lock как есть.
set -euo pipefail

MODE="${1:-cpu}"
case "$MODE" in
    cpu|gpu) ;;
    *) echo "usage: $0 [cpu|gpu]" >&2; exit 2 ;;
esac

LOCK="$(mktemp)"
CPU_LOCK="$(mktemp)"
trap 'rm -f "$LOCK" "$CPU_LOCK"' EXIT

uv export --locked --no-hashes --no-emit-project --all-extras \
    --format requirements-txt > "$LOCK"

if [ "$MODE" = "gpu" ]; then
    uv pip install --system -r "$LOCK"
    exit 0
fi

grep -Ev '^(torch|triton|nvidia-|cuda-|cuda_)' "$LOCK" > "$CPU_LOCK"
TORCH_VERSION="$(awk '/^name = "torch"$/{f=1; next}
    f && /^version =/{gsub(/"/, "", $3); print $3; exit}' uv.lock)"
uv pip install --system --torch-backend cpu "torch==${TORCH_VERSION}"
uv pip install --system -r "$CPU_LOCK"
