#!/usr/bin/env bash
# Проверяет обученные головы для змейки и при необходимости скачивает их
# из GitHub Release. Нужны curl, tar и sha256sum.
#
#   bash examples/games/snake/fetch_heads.sh
#
# PACK — куда положить пак (по умолчанию checkpoints/packs/snake).
set -euo pipefail

cd "$(dirname "$0")/../../.."

PACK="${PACK:-checkpoints/packs/snake}"
URL="${SNAKE_PACK_URL:-https://github.com/slavabars/decision-cascade/releases/download/snake-v1/snake-v1-weights.tar.gz}"
SHA256="${SNAKE_PACK_SHA256:-028fbac2dc9c785661a57d575dee9e01dcafb203f73667ca20e5f434384f15a3}"

if [[ -f "$PACK/metadata.json" && -f "$PACK/heads.pt" ]]; then
  echo "головы на месте: $PACK"
  exit 0
fi

for tool in curl tar; do
  command -v "$tool" >/dev/null || {
    echo "нужен $tool" >&2
    exit 1
  }
done

echo "скачиваю обученные головы: $URL"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
if ! curl -fsSL --retry 3 --retry-delay 2 -o "$work/pack.tar.gz" "$URL"; then
  echo "не удалось скачать $URL" >&2
  exit 1
fi

if [[ -n "$SHA256" ]]; then
  command -v sha256sum >/dev/null || {
    echo "нужен sha256sum" >&2
    exit 1
  }
  read -r actual _ < <(sha256sum "$work/pack.tar.gz")
  if [[ "$actual" != "$SHA256" ]]; then
    echo "контрольная сумма не совпала: ожидалось $SHA256, получено $actual" >&2
    exit 1
  fi
  echo "sha256 ок"
fi

tar -xzf "$work/pack.tar.gz" -C "$work"
meta="$(find "$work" -type f -path '*/snake/metadata.json' -print -quit)"
[[ -n "$meta" ]] || {
  echo "в архиве нет snake/metadata.json" >&2
  exit 1
}
src="$(dirname "$meta")"
for file in metadata.json heads.pt; do
  [[ -f "$src/$file" ]] || {
    echo "в архиве нет snake/$file" >&2
    exit 1
  }
done
mkdir -p "$PACK"
cp -a "$src/." "$PACK/"
echo "готово: $PACK"
