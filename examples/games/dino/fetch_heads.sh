#!/usr/bin/env bash
# Проверяет обученные головы для динозавра и при необходимости скачивает их
# из GitHub Release. Нужны curl, tar и sha256sum.
#
#   bash examples/games/dino/fetch_heads.sh
#
# PACK — куда положить пак (по умолчанию checkpoints/packs/dino).
set -euo pipefail

cd "$(dirname "$0")/../../.."

PACK="${PACK:-checkpoints/packs/dino}"
URL="${DINO_PACK_URL:-https://github.com/slavabars/decision-cascade/releases/download/dino-v1/dino-v1-weights.tar.gz}"
SHA256="${DINO_PACK_SHA256:-f75cd3461f04819cac67c062c005def539a685392e69368bdd7b06a7225bcd74}"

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
curl -fsSL --retry 3 --retry-delay 2 -o "$work/pack.tar.gz" "$URL"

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
meta="$(find "$work" -type f -path '*/dino/metadata.json' -print -quit)"
[[ -n "$meta" ]] || {
  echo "в архиве нет dino/metadata.json" >&2
  exit 1
}
src="$(dirname "$meta")"
mkdir -p "$PACK"
cp -a "$src/." "$PACK/"
echo "готово: $PACK"
