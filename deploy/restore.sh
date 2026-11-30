#!/usr/bin/env bash
## Восстановление состояния decision-cascade из бэкапа и перезапуск сервиса.
## Запуск: sudo bash deploy/restore.sh <archive> [project-dir]
## Восстанавливает .env, паки голов и риск-модель; код не трогает.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

if [ "$#" -lt 1 ]; then
    echo "usage: $0 <archive> [project-dir]" >&2
    exit 2
fi

ARCHIVE="$1"
PROJECT_DIR="${2:-$(cd "$SCRIPT_DIR/.." && pwd)}"
INSTANCE="${DECISION_INSTANCE:-api}"
READY_URL="${DECISION_READY_URL:-http://127.0.0.1:8080/ready}"
READY_TIMEOUT="${DECISION_READY_TIMEOUT:-60}"

require_root
# Пользователь и каталоги состояния — как у установленного юнита: иначе
# восстановленный data/ останется root-овым и сервис не сможет писать.
unit_file="/etc/systemd/system/decision-api@.service"
if [ -f "$unit_file" ]; then
    SERVICE_USER="$(sed -n 's/^User=//p' "$unit_file" 2>/dev/null | head -n1 || true)"
    SERVICE_GROUP="$(sed -n 's/^Group=//p' "$unit_file" 2>/dev/null | head -n1 || true)"
    SERVICE_USER="${SERVICE_USER:-${DECISION_SERVICE_USER:-decision}}"
    if [ "$SERVICE_USER" = "root" ]; then
        SERVICE_USER="decision"
    fi
    SERVICE_GROUP="${SERVICE_GROUP:-$SERVICE_USER}"
    stop_service "$INSTANCE"
    ensure_service_user "$SERVICE_USER" "$SERVICE_GROUP" "$PROJECT_DIR"
    ensure_state_dirs "$PROJECT_DIR" "$SERVICE_USER" "$SERVICE_GROUP"
else
    echo "unit not installed: restoring as root into $PROJECT_DIR"
fi
restore_state "$PROJECT_DIR" "$ARCHIVE"
restart_service "$INSTANCE"
wait_ready "$READY_URL" "$READY_TIMEOUT" \
    || die "service is not ready after restore (systemctl status decision-api@${INSTANCE}.service)"
