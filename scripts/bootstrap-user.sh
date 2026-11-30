#!/usr/bin/env bash
# User-space setup — NO sudo required
set -euo pipefail

# Версия установщика uv фиксируется: скрипт скачивается по версионному URL,
# а uv сам сверяет sha256 бинарника из релиза.
UV_VERSION="${UV_VERSION:-0.13.0}"

echo "▶ Установка uv ${UV_VERSION} (user-space)"
if ! command -v uv >/dev/null; then
  curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "▶ Python 3.11 через uv"
uv python install 3.11

echo "▶ venv и Python-зависимости из uv.lock"
uv sync --frozen --extra games --python 3.11

echo "▶ Установка GitHub CLI (gh, user-space)"
if ! command -v gh >/dev/null; then
  gh_arch=""
  case "$(uname -m)" in
    x86_64|amd64) gh_arch="amd64" ;;
    aarch64|arm64) gh_arch="arm64" ;;
  esac
  if [ -z "$gh_arch" ]; then
    echo "   пропускаю: архитектура $(uname -m) не покрыта tarball'ом gh"
  else
    # Версия — из редиректа /releases/latest (без GitHub API и его лимитов).
    gh_version="$(curl -fsSLI -o /dev/null -w '%{url_effective}' \
      https://github.com/cli/cli/releases/latest 2>/dev/null \
      | sed -n 's#.*/v\([0-9][0-9.]*\)$#\1#p')"
    gh_version="${gh_version:-2.63.2}"
    gh_tmp="$(mktemp -d)"
    gh_tarball="gh_${gh_version}_linux_${gh_arch}.tar.gz"
    gh_base="https://github.com/cli/cli/releases/download/v${gh_version}"
    if curl -fsSL "$gh_base/$gh_tarball" -o "$gh_tmp/$gh_tarball" \
      && curl -fsSL "$gh_base/gh_${gh_version}_checksums.txt" \
        -o "$gh_tmp/checksums.txt"; then
      expected="$(awk -v name="$gh_tarball" '$2 == name { print $1; exit }' \
        "$gh_tmp/checksums.txt")"
      actual="$(sha256sum "$gh_tmp/$gh_tarball" | awk '{ print $1 }')"
      if [ -z "$expected" ] || [ "$expected" != "$actual" ]; then
        echo "   предупреждение: sha256 gh не совпал, установка пропущена"
      elif tar -xzf "$gh_tmp/$gh_tarball" -C "$gh_tmp"; then
        mkdir -p "$HOME/.local/bin"
        install -m 0755 \
          "$gh_tmp/gh_${gh_version}_linux_${gh_arch}/bin/gh" \
          "$HOME/.local/bin/gh"
        echo "   gh ${gh_version} -> $HOME/.local/bin/gh"
      else
        echo "   предупреждение: не удалось распаковать gh ${gh_version}"
      fi
    else
      echo "   предупреждение: не удалось скачать gh ${gh_version} или checksums"
    fi
    rm -rf "$gh_tmp"
  fi
fi

echo "▶ Готово. Активируйте venv: source .venv/bin/activate"
