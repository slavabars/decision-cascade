#!/usr/bin/env bash
## Общий код деплоя для Ubuntu (apt) и CentOS/RHEL-семейства (dnf).
## Shellcheck-clean, паритет обеих дистрибутивов, гейт /etc/os-release.

die() {
    echo "ERROR: $*" >&2
    exit 1
}

## distro_from_release <os-release> — печатает ubuntu|centos, иначе падает.
## Вынесено из detect_distro, чтобы паритет дистрибутивов проверялся тестом
## на временных файлах, а не только на машине разработчика.
distro_from_release() {
    local file="$1"
    local id id_like label
    [ -r "$file" ] || die "cannot read $file"
    # shellcheck disable=SC1090
    id="$(. "$file" && printf '%s' "${ID:-}")"
    # shellcheck disable=SC1090
    id_like="$(. "$file" && printf '%s' "${ID_LIKE:-}")"
    label="$id $id_like"
    case "$label" in
        *ubuntu* | *debian*)
            echo "ubuntu"
            ;;
        *rhel* | *centos* | *rocky* | *almalinux* | *fedora*)
            echo "centos"
            ;;
        *)
            die "unsupported distro: ID=${id:-} ID_LIKE=${id_like:-} (only Ubuntu/CentOS-family)"
            ;;
    esac
}

detect_distro() {
    distro_from_release "${DECISION_OS_RELEASE:-/etc/os-release}"
}

require_root() {
    [ "$(id -u)" -eq 0 ] || die "must run as root (sudo bash $0)"
}

## distro_pkg_install <pkgs...>
distro_pkg_install() {
    local distro
    distro="$(detect_distro)"
    case "$distro" in
        ubuntu)
            export DEBIAN_FRONTEND=noninteractive
            apt-get update -qq
            apt-get install -y -qq --no-install-recommends "$@"
            ;;
        centos)
            dnf install -y "$@"
            ;;
    esac
}

## install_systemd_unit <template> <instance> [project-dir] [user] [group]
## Рендерит юнит под фактический каталог и пользователя и включает сервис.
## Раньше юнит был статическим (/opt/decision-model, User=decision), поэтому
## установка из любого другого каталога давала неработающий сервис: systemd не
## находил ни venv, ни пользователя.
install_systemd_unit() {
    local template="$1"
    local instance="$2"
    local project_dir="${3:-/opt/decision-model}"
    local user="${4:-decision}"
    local group="${5:-$user}"
    local unit="/etc/systemd/system/decision-api@.service"
    require_root
    render_unit "$template" "$project_dir" "$user" "$group" "$unit" \
        || die "cannot render unit to $unit (need root)"
    if command -v systemctl >/dev/null 2>&1; then
        systemctl daemon-reload
        systemctl enable --now "decision-api@${instance}.service" \
            || die "failed to start decision-api@${instance}.service"
        echo "service started: decision-api@${instance}.service"
    else
        echo "systemd not available; unit installed at $unit"
        echo "start manually: $project_dir/.venv/bin/uvicorn api.server.main:app --port 8080"
    fi
}

## _sed_escape <text> — экранирует символы, значимые для sed-замены.
_sed_escape() {
    printf '%s' "$1" | sed -e 's/[&|\\]/\\&/g'
}

## render_unit <template> <project-dir> <user> <group> <dest>
## Подставляет __PROJECT_DIR__/__SERVICE_USER__/__SERVICE_GROUP__ в шаблон.
## ProtectHome включается везде, кроме установки из чекаута под /home или
## /root: иначе systemd скрыл бы WorkingDirectory от сервиса.
render_unit() {
    local template="$1"
    local project_dir="$2"
    local user="$3"
    local group="$4"
    local dest="$5"
    local path user_esc group_esc protect_home="yes" real_project
    case "$project_dir" in
        *"|"* | *"&"*) die "project dir must not contain '|' or '&': $project_dir" ;;
    esac
    real_project="$(realpath -m "$project_dir" 2>/dev/null || printf '%s' "$project_dir")"
    case "$real_project" in
        /home/* | /root/*) protect_home="no" ;;
    esac
    path="$(_sed_escape "$project_dir")"
    user_esc="$(_sed_escape "$user")"
    group_esc="$(_sed_escape "$group")"
    sed -e "s|__PROJECT_DIR__|$path|g" \
        -e "s|__SERVICE_USER__|$user_esc|g" \
        -e "s|__SERVICE_GROUP__|$group_esc|g" \
        -e "s|__PROTECT_HOME__|$protect_home|g" \
        "$template" > "$dest" || return 1
    # Нераскрытый placeholder — ошибка шаблона, а не «пусть работает как есть».
    if grep -q '__[A-Z_]*__' "$dest"; then
        die "unrendered placeholders in $dest"
    fi
}

## ensure_project_dir <source-dir> <install-dir>
## Готовит каталог установки: если он отличается от чекаута, разворачивает туда
## закоммиченное состояние (git clone). Грязный чекаут — ошибка: иначе на сервер
## уедет не то, что проверено.
ensure_project_dir() {
    local src="$1"
    local dest="$2"
    if [ "$src" = "$dest" ]; then
        echo "install dir: $dest (same as checkout)"
        return 0
    fi
    if [ -e "$dest" ] && [ -n "$(ls -A "$dest" 2>/dev/null)" ]; then
        die "$dest is not empty; remove it or set DECISION_INSTALL_DIR"
    fi
    mkdir -p "$(dirname "$dest")" || die "cannot create $(dirname "$dest")"
    if [ -d "$src/.git" ]; then
        if ! git -C "$src" diff --quiet \
            || ! git -C "$src" diff --cached --quiet; then
            die "checkout $src is dirty; commit or stash before install"
        fi
        git clone --quiet "$src" "$dest" \
            || die "cannot clone $src -> $dest"
        echo "installed commit: $(git -C "$dest" rev-parse --short HEAD)"
        return 0
    fi
    mkdir -p "$dest"
    tar -C "$src" --exclude=.venv --exclude=checkpoints --exclude=data \
        --exclude=.cache --exclude=dist -cf - . | tar -C "$dest" -xf - \
        || die "cannot copy $src -> $dest"
    echo "copied from $src (no git repo)"
}

## ensure_service_user <user> <group> <project-dir>
## Создаёт системного пользователя без логина и даёт группе чтение дерева.
## Владелец остаётся root: upgrade.sh делает git pull от root, и git не
## спотыкается о смену владельца (safe.directory не нужен).
ensure_service_user() {
    local user="$1"
    local group="$2"
    local project_dir="$3"
    local owner
    require_root
    getent group "$group" >/dev/null 2>&1 || groupadd --system "$group" \
        || die "cannot create group $group"
    if ! id -u "$user" >/dev/null 2>&1; then
        useradd --system --gid "$group" --home-dir "$project_dir" \
            --shell /usr/sbin/nologin "$user" \
            || die "cannot create user $user"
    fi
    owner="$(stat -c %U "$project_dir" 2>/dev/null || echo "")"
    if [ "$owner" != "$user" ]; then
        chown -R "root:$group" "$project_dir" \
            || die "cannot chown $project_dir"
        chmod -R g+rX "$project_dir" || die "cannot chmod $project_dir"
        chmod g+rx "$project_dir"
    fi
    echo "service user: $user:$group"
}

## ensure_state_dirs <project-dir> <user> <group>
## Готовит writable-зону сервиса: состояние и кэши модели/паков. Каталоги
## должны существовать до старта: ProtectSystem=strict не даёт создать их.
ensure_state_dirs() {
    local project_dir="$1"
    local user="$2"
    local group="$3"
    local path
    for path in "$project_dir/data" "$project_dir/checkpoints" \
        "$project_dir/checkpoints/packs" "$project_dir/.cache"; do
        # Сервис владеет data/.cache и может создать там symlink. Root не должен
        # ходить по нему: install -d и cp -a иначе изменят чужую цель.
        if [ -L "$path" ]; then
            die "refusing symlinked state path: $path"
        fi
    done
    # checkpoints только читаются сервисом: владелец root, группе — rX.
    install -d -o root -g "$group" -m 0750 \
        "$project_dir/checkpoints" "$project_dir/checkpoints/packs" \
        || die "cannot prepare checkpoints in $project_dir"
    install -d -o "$user" -g "$group" -m 0750 \
        "$project_dir/data" "$project_dir/.cache" \
        || die "cannot prepare state dirs in $project_dir"
    # ensure_service_user делает chown -R root:$group на проекте; файлы
    # журнала и кэша должны снова принадлежать сервису. -P не идёт по symlink.
    chown -R -P "$user:$group" \
        "$project_dir/data" "$project_dir/.cache" \
        || die "cannot chown state dirs in $project_dir"
}

## python_bin — интерпретатор для venv: DECISION_PYTHON, иначе первый 3.11+.
## CentOS Stream 9 поставляет python3 = 3.9, поэтому «просто python3» ломает
## установку: пакет требует >= 3.11. Явная переменная нужна и для нестандартных
## сборок (pyenv, /opt/python).
python_bin() {
    local candidate
    if [ -n "${DECISION_PYTHON:-}" ]; then
        command -v "$DECISION_PYTHON" >/dev/null 2>&1 \
            || die "DECISION_PYTHON=$DECISION_PYTHON not found in PATH"
        "$DECISION_PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' \
            || die "$DECISION_PYTHON is older than 3.11"
        printf '%s' "$DECISION_PYTHON"
        return 0
    fi
    for candidate in python3.13 python3.12 python3.11 python3; do
        command -v "$candidate" >/dev/null 2>&1 || continue
        if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
            printf '%s' "$candidate"
            return 0
        fi
    done
    die "no Python >= 3.11 found; CentOS: dnf install python3.11, or set DECISION_PYTHON"
}

## ensure_venv <project-dir>  — ставит/обновляет .venv из uv.lock
ensure_venv() {
    local project_dir="$1"
    local venv_bin="$project_dir/.venv/bin"
    local locked="$project_dir/.venv/requirements.lock.txt"
    local python
    python="$(python_bin)"
    if [ ! -x "$venv_bin/python" ]; then
        "$python" -m venv "$project_dir/.venv" \
            || die "failed to create venv with $python"
    fi
    "$venv_bin/python" -m pip install --quiet --upgrade pip
    # uv ставит из lock, а не резолвит открытые диапазоны requirements.txt:
    # на сервер попадают те же версии, что прошли CI и аудит.
    "$venv_bin/python" -m pip install --quiet "uv==0.13.0" \
        || die "cannot install uv into venv"
    "$venv_bin/uv" export --locked --no-hashes --no-emit-project \
        --project "$project_dir" --format requirements-txt -o "$locked" \
        || die "uv export failed"
    "$venv_bin/python" -m pip install --quiet -r "$locked" \
        || die "pip install from lock failed"
    echo "venv ready: $venv_bin"
}

## ---------------------------------------------------------------------------
## Upgrade / rollback: состояние сервиса — .env, паки голов и риск-модель.
## Код восстанавливается через git, веса энкодера — из релиза (см. docs/deploy.md).
## ---------------------------------------------------------------------------

#: Куда складывать резервные копии; переопределяется для тестов и нестандартных схем.
BACKUP_ROOT="${DECISION_BACKUP_ROOT:-/var/backups/decision-cascade}"
#: Что входит в бэкап. Полные чекпоинты и fine-tune-веса не берём: они большие
#: и воспроизводятся из релиза/рецепта.
BACKUP_ITEMS=(".env" "checkpoints/packs" "checkpoints/risk.json" "data")

## installed_version <project-dir> — версия из .venv или "unknown".
installed_version() {
    local project_dir="$1"
    local python="$project_dir/.venv/bin/python"
    if [ -x "$python" ]; then
        "$python" -c 'import src; print(src.__version__)' 2>/dev/null || echo "unknown"
    else
        echo "unknown"
    fi
}

## _stage_backup <staging> <project-dir> — копирует состояние и версию в staging.
_stage_backup() {
    local staging="$1"
    local project_dir="$2"
    local item version
    for item in "${BACKUP_ITEMS[@]}"; do
        [ -e "$project_dir/$item" ] || continue
        mkdir -p "$staging/$(dirname "$item")" || return 1
        cp -a "$project_dir/$item" "$staging/$item" || return 1
    done
    # Секреты не должны лежать в архиве с правами 644 даже внутри 600-файла.
    if [ -f "$staging/.env" ] && [ ! -L "$staging/.env" ]; then
        chmod 600 "$staging/.env" || return 1
    fi
    version="$(installed_version "$project_dir")"
    printf '%s\n' "$version" > "$staging/.installed-version" || return 1
}

## backup_state <project-dir> — архивирует .env и паки, печатает путь к архиву.
backup_state() {
    local project_dir="$1"
    local stamp archive staging previous_umask
    [ -d "$project_dir" ] || die "no such project dir: $project_dir"
    previous_umask="$(umask)"
    umask 077
    mkdir -p "$BACKUP_ROOT" || die "cannot create backup root: $BACKUP_ROOT"
    chmod 700 "$BACKUP_ROOT" || die "cannot secure backup root: $BACKUP_ROOT"
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    archive="$BACKUP_ROOT/decision-cascade-$stamp.tar.gz"
    staging="$(mktemp -d)"
    chmod 700 "$staging" || die "cannot secure staging dir: $staging"
    if ! _stage_backup "$staging" "$project_dir"; then
        rm -rf "$staging"
        umask "$previous_umask"
        die "cannot stage backup from $project_dir"
    fi
    # --hard-dereference: в data/ могут быть hardlink'и (cp -al, rsync
    # --link-dest), но restore_state отклоняет hardlink-архивы как недоверенные.
    # Раскрываем их в обычные файлы на стороне бэкапа.
    if ! tar -czf "$archive" --hard-dereference -C "$staging" .; then
        rm -rf "$staging"
        umask "$previous_umask"
        die "cannot write backup: $archive"
    fi
    chmod 600 "$archive" || die "cannot secure backup: $archive"
    rm -rf "$staging"
    umask "$previous_umask"
    echo "$archive"
}

## _check_archive_members <archive> — запрещает абсолютные пути и "..".
_check_archive_members() {
    local archive="$1"
    local member
    while IFS= read -r member; do
        case "$member" in
            /* | .. | ../* | */.. | */../*)
                die "unsafe archive member: $member"
                ;;
        esac
    done < <(tar -tzf "$archive")
}

## restore_state <project-dir> <archive> — возвращает .env и паки из бэкапа.
restore_state() {
    local project_dir="$1"
    local archive="$2"
    local staging item
    [ -f "$archive" ] || die "no such backup: $archive"
    [ -d "$project_dir" ] || die "no such project dir: $project_dir"
    tar -tzf "$archive" >/dev/null 2>&1 || die "backup is not readable: $archive"
    _check_archive_members "$archive"
    staging="$(mktemp -d)"
    chmod 700 "$staging" || die "cannot secure staging dir: $staging"
    if ! tar -xzf "$archive" -C "$staging" \
        --no-same-owner --no-same-permissions; then
        rm -rf "$staging"
        die "cannot extract backup: $archive"
    fi
    # Восстанавливаем только обычные файлы и каталоги: symlink, device, FIFO
    # и прочие специальные entries не должны попадать в проект.
    if find "$staging" ! -type f ! -type d -print -quit | grep -q .; then
        rm -rf "$staging"
        die "backup contains non-regular entries: $archive"
    fi
    # Hardlink — тоже обычный файл для find -type f, но при restore он может
    # связать файл в проекте с чужим inode. В бэкапе состояния hardlink'ов нет.
    if find "$staging" -type f -links +1 -print -quit | grep -q .; then
        rm -rf "$staging"
        die "backup contains hardlinks: $archive"
    fi
    project_real="$(realpath -m "$project_dir")"
    for item in "${BACKUP_ITEMS[@]}" ".installed-version"; do
        [ -e "$staging/$item" ] || continue
        dest_real="$(realpath -m "$project_dir/$item")"
        case "$dest_real" in
            "$project_real"|"$project_real"/*) ;;
            *)
                rm -rf "$staging"
                die "restore target escapes project: $project_dir/$item"
                ;;
        esac
        if [ -d "$staging/$item" ]; then
            mkdir -p "$project_dir/$item" || {
                rm -rf "$staging"
                die "cannot prepare restore target: $project_dir/$item"
            }
            # data/ и checkpoints/ принадлежат сервису: внутри могли появиться
            # symlink'и, через которые root перезапишет чужой файл.
            if [ -L "$project_dir/$item" ] \
                || find "$project_dir/$item" ! -type f ! -type d \
                    -print -quit | grep -q .; then
                rm -rf "$staging"
                die "refusing to restore unsafe entry in: $project_dir/$item"
            fi
            cp -a "$staging/$item/." "$project_dir/$item/" || {
                rm -rf "$staging"
                die "cannot restore $item from $archive"
            }
            # restore идёт под root, а писать в состояние должен сервис:
            # выравниваем владельца по каталогу назначения.
            if [ "$(id -u)" = "0" ]; then
                chown -R --reference="$project_dir/$item" "$project_dir/$item" || {
                    rm -rf "$staging"
                    die "cannot chown restored $item"
                }
            fi
        else
            mkdir -p "$project_dir/$(dirname "$item")" || {
                rm -rf "$staging"
                die "cannot prepare restore target: $project_dir/$item"
            }
            if [ -L "$project_dir/$item" ] \
                || { [ -e "$project_dir/$item" ] \
                    && [ ! -f "$project_dir/$item" ]; }; then
                rm -rf "$staging"
                die "refusing to restore over special file: $project_dir/$item"
            fi
            cp -a "$staging/$item" "$project_dir/$item" || {
                rm -rf "$staging"
                die "cannot restore $item from $archive"
            }
        fi
    done
    rm -rf "$staging"
    # Архив мог быть снят с .env, у которого стояли 644: после restore
    # возвращаем секрету приватные права, не полагаясь на umask оператора.
    if [ -f "$project_dir/.env" ] && [ ! -L "$project_dir/.env" ]; then
        chmod 600 "$project_dir/.env" || die "cannot secure restored .env"
    fi
    echo "restored: $archive -> $project_dir"
    if [ -f "$project_dir/.installed-version" ]; then
        echo "version in backup: $(cat "$project_dir/.installed-version")"
    fi
}

## stop_service [instance] — останавливает юнит перед восстановлением состояния.
stop_service() {
    local instance="${1:-api}"
    if command -v systemctl >/dev/null 2>&1; then
        # Юнита может не быть (первая установка/восстановление в новый путь),
        # но если он активен и не остановился — это ошибка, а не «продолжаем».
        if systemctl stop "decision-api@${instance}.service" 2>/dev/null; then
            echo "service stopped: decision-api@${instance}.service"
        elif systemctl is-active --quiet "decision-api@${instance}.service"; then
            die "failed to stop decision-api@${instance}.service"
        fi
    fi
}

## restart_service [instance] — перезапускает systemd-юнит, если он есть.
restart_service() {
    local instance="${1:-api}"
    if command -v systemctl >/dev/null 2>&1; then
        systemctl restart "decision-api@${instance}.service" \
            || die "failed to restart decision-api@${instance}.service"
        echo "service restarted: decision-api@${instance}.service"
    else
        echo "systemd not available; restart the API process manually"
    fi
}

## wait_ready [url] [seconds] — ждёт 200 от /ready; 0 — дождались, 1 — нет.
wait_ready() {
    local url="${1:-http://127.0.0.1:8080/ready}"
    local timeout="${2:-60}"
    local waited=0
    if ! command -v curl >/dev/null 2>&1; then
        echo "curl not installed; skipping readiness wait"
        return 0
    fi
    while [ "$waited" -lt "$timeout" ]; do
        if curl -fsS "$url" >/dev/null 2>&1; then
            echo "ready: $url"
            return 0
        fi
        sleep 2
        waited=$((waited + 2))
    done
    echo "not ready after ${timeout}s: $url" >&2
    return 1
}
