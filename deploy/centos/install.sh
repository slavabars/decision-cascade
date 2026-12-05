#!/usr/bin/env bash
## Установка decision-cascade на CentOS/RHEL-семейство (dnf).
## Запуск: sudo bash deploy/centos/install.sh
##
## По умолчанию разворачивает закоммиченное состояние в /opt/decision-model и
## запускает сервис под системным пользователем decision. Переопределяется:
##   DECISION_INSTALL_DIR   каталог установки (по умолчанию /opt/decision-model)
##   DECISION_SERVICE_USER  пользователь сервиса (по умолчанию decision)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
# shellcheck disable=SC1091
source "$SCRIPT_DIR/../lib/common.sh"

PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
INSTALL_DIR="${DECISION_INSTALL_DIR:-/opt/decision-model}"
case "$INSTALL_DIR" in
    /root/*)
        echo "DECISION_INSTALL_DIR под /root не поддерживается: системный пользователь сервиса не сможет войти в каталог" >&2
        exit 1
        ;;
esac
if [ "$PROJECT_DIR" = "$INSTALL_DIR" ]; then
    # chekaut на месте: владелец чекаута, но не root.
    SERVICE_USER="${DECISION_SERVICE_USER:-${SUDO_USER:-decision}}"
else
    SERVICE_USER="${DECISION_SERVICE_USER:-decision}"
fi
if [ "$SERVICE_USER" = "root" ]; then
    SERVICE_USER="decision"
fi

# CentOS Stream 9: python3 — это 3.9, а пакету нужно >= 3.11.
distro_pkg_install python3.11 python3.11-pip curl git

# ffmpeg в base-репозитории RHEL нет: проверяем и печатаем инструкцию.
# Без ffmpeg сервис поднимается только с изображениями (DECISION_VIDEO=auto).
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    echo "warning: ffmpeg/ffprobe не найдены — локальное видео будет отключено." >&2
    echo "  Rocky/CentOS Stream: dnf install epel-release" >&2
    echo "    dnf install --nogpgcheck https://download1.rpmfusion.org/free/el/rpmfusion-free-release-9.noarch.rpm" >&2
    echo "    dnf install ffmpeg" >&2
    echo "  Либо задайте DECISION_VIDEO=off, чтобы убрать предупреждение." >&2
fi

ensure_project_dir "$PROJECT_DIR" "$INSTALL_DIR"
ensure_venv "$INSTALL_DIR"
stop_service api
ensure_service_user "$SERVICE_USER" "$SERVICE_USER" "$INSTALL_DIR"
ensure_state_dirs "$INSTALL_DIR" "$SERVICE_USER" "$SERVICE_USER"
install_systemd_unit \
    "$SCRIPT_DIR/../systemd/decision-api@.service" "api" \
    "$INSTALL_DIR" "$SERVICE_USER" "$SERVICE_USER"

echo "CentOS deploy done. App dir: $INSTALL_DIR"
echo "Liveness: curl -f http://127.0.0.1:8080/health"
echo "Readiness: curl -f http://127.0.0.1:8080/ready"
echo "Decision: curl -X POST http://127.0.0.1:8080/decisions"
