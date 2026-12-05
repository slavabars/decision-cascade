#!/usr/bin/env bash
# Публикация одностраничного сайта на dc.dcns.ru.
# Сервер разрешает только SFTP (без shell), поэтому используем batch-режим.
# Хост и пользователь не секрет; ключ берётся из ssh-agent/конфига.
set -euo pipefail

REMOTE="${DECISION_SITE_REMOTE:-decision-cascade@77.246.145.113}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for file in site/index.html site/robots.txt site/sitemap.xml llms.txt llms-full.txt; do
    [[ -f "$file" ]] || { echo "missing $file" >&2; exit 1; }
done

{
    echo "cd web/dc.dcns.ru/public_html"
    echo "put site/index.html index.html"
    echo "put site/robots.txt robots.txt"
    echo "put site/sitemap.xml sitemap.xml"
    echo "put llms.txt llms.txt"
    echo "put llms-full.txt llms-full.txt"
    # IndexNow: ключ лежит в файле с именем <key>.txt в корне сайта.
    for keyfile in site/[0-9a-f]*.txt; do
        [[ -e "$keyfile" ]] || continue
        printf 'put %s %s\n' "$keyfile" "$(basename "$keyfile")"
    done
    echo "ls -la"
} | sftp -o BatchMode=yes "$REMOTE"

echo "site deployed: https://dc.dcns.ru/"
