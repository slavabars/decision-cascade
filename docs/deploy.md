# Деплой, обновление и откат

**Русский** · [English](en/deploy.md)

Сервис ставится в `/opt/decision-model` (переопределяется `DECISION_INSTALL_DIR`), юнит `decision-api@.service` рендерится под этот каталог и пользователя сервиса. Ubuntu и CentOS/RHEL-семейство идут одним путём: различия только в установке пакетов (`apt` против `dnf`), всё остальное — общий `deploy/lib/common.sh`.

## 1. Установка

```bash
# Ubuntu 22.04+ / Debian
sudo bash deploy/ubuntu/install.sh

# CentOS Stream 9 / Rocky 9 / AlmaLinux 9
sudo bash deploy/centos/install.sh
```

Что делает установщик:

1. ставит Python 3.11+ (Ubuntu — `python3`/`venv`, CentOS — `python3.11`), pip, curl и git;
2. разворачивает **закоммиченное** состояние в `/opt/decision-model` (`git clone` из чекаута, из которого запущен скрипт; грязное дерево — ошибка, чтобы на сервер не уехало непроверенное);
3. собирает `.venv` из `uv.lock` уже в каталоге установки;
4. создаёт системного пользователя `decision` без логина и отдаёт ему чтение дерева (владелец — `root`, чтобы `upgrade.sh` мог делать `git pull`);
5. рендерит юнит `decision-api@.service` под фактический каталог и пользователя с hardening и запускает инстанс `api` на `127.0.0.1:8080`.

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `DECISION_INSTALL_DIR` | `/opt/decision-model` | каталог установки |
| `DECISION_SERVICE_USER` | `decision` | пользователь сервиса (создаётся, если нет) |

Если ставить прямо из рабочего дерева (`DECISION_INSTALL_DIR` равен каталогу чекаута), сервис запускается под пользователем, вызвавшим `sudo`, а права на исходники не меняются — удобно для одноразовой VM, но не для продакшена. Сервис никогда не запускается под `root`: `SUDO_USER=root` заменяется на `decision`.

```bash
# проверить установку, не трогая /opt
sudo DECISION_INSTALL_DIR=/srv/decision-model bash deploy/ubuntu/install.sh
```

Юнит включает hardening: `NoNewPrivileges`, `PrivateTmp`, `ProtectSystem=strict`, `ProtectKernelTunables/Modules`, `ProtectControlGroups`, `RestrictSUIDSGID`, `RestrictRealtime`, `LockPersonality`, пустой `CapabilityBoundingSet`, `RestrictAddressFamilies` и `MemoryMax=4G`. Запись разрешена только в `data/` и `.cache/` проекта (`ReadWritePaths`); `checkpoints/` сервису доступен только на чтение; кэши модели и паков юнит сам направляет в `.cache/` (`HF_HOME`, `DECISION_PACK_CACHE`), если журнал или аудит лежат в другом месте — добавьте путь через drop-in. `ProtectHome=yes` для `/opt`, а для установки из чекаута под `/home`/`/root` рендерится `ProtectHome=no`, иначе systemd скрыл бы `WorkingDirectory`. `checkpoints/` принадлежит root и сервису только на чтение; `data/` и `.cache/` — сервису. Установщик и `restore.sh` отказываются идти по symlink в этих каталогах, а восстановление идёт при остановленном сервисе — сервисный пользователь не может подложить ссылку в `/etc` под root-операцию.

Состояние (`.env`, паки, риск-модель) установщик не создаёт: на новом сервере его привозят из бэкапа (`deploy/restore.sh`) или из релизных паков. Без `.env` сервис стартует на дефолтах — файл необязателен, поэтому «забыли скопировать» не превращается в неработающий сервис.

Проверка после установки:

```bash
curl -fsS http://127.0.0.1:8080/health   # liveness: процесс жив
curl -fsS http://127.0.0.1:8080/ready    # readiness: энкодер и головы готовы
curl -fsS http://127.0.0.1:8080/metrics  # Prometheus (см. observability.md)
journalctl -u decision-api@api -n 50 --no-pager
```

`/ready` отвечает `503`, пока сервис не готов; в теле — `reasons`. Для диагностики причин см. [`troubleshooting.md`](troubleshooting.md), метрики и логи — [`observability.md`](observability.md).

## 1a. Несколько worker-процессов

Каждый worker держит собственный LRU загруженных голов: тензоры PyTorch между процессами не разделяются. Общий `DECISION_HEADS_INDEX_DIR` убирает дублирование поиска: первый worker обходит паки и разбирает `metadata.json`, остальные читают готовый выбор из атомарно обновляемого индекса. Запись валидируется по `mtime_ns`/`size` чекпоинта и метаданных, `sha256` считается при вставке; битый или устаревший индекс игнорируется и пересобирается. `DECISION_HEADS_INDEX_VERIFY_SHA=1` дополнительно сверяет хэш на каждом попадании — защищает от подмены содержимого с сохранением `mtime`, но читает весь `heads.pt`. Обновление идёт под `flock` с таймаутом около секунды: лок ждём не дольше этого срока и только на промахе кэша голов, затем запись индекса пропускается.

Каталог индекса создаётся с правами `0700`, файл и lock — `0600`; уже существующий каталог с более широкими правами не ужесточается, но попадает в лог предупреждением. Путь из индекса обязан лежать внутри `DECISION_CHECKPOINT_DIR`, а сам индекс нельзя класть корнем в этот каталог: запись меняла бы его `mtime` на каждом обновлении; вложенный каталог допустим, но даёт разовое изменение `mtime` корня.

```bash
# .env
DECISION_HEADS_INDEX_DIR=/opt/decision-model/.cache/heads-index
```

Индекс необязателен: без переменной поведение прежнее. Он не кэширует сами головы и не экономит RAM — только обход каталогов и разбор метаданных при первом запросе подписи. Счётчики `hits`/`misses`/`stale` видны в `GET /info → heads_index`; запись из другого worker замечается при следующем поиске, перезапуск не нужен. Появление `metadata.json` в уже существующем каталоге пака меняет только `mtime` подкаталога, поэтому такой пак подхватится при другой инвалидации (новый каталог в корне, правка выбранного пака) или после удаления файла индекса; рестарт сам по себе индекс не инвалидирует.

## 2. Что считается состоянием сервиса

В бэкап входит только то, что нельзя восстановить из релиза или рецепта:

| Путь | Зачем |
| --- | --- |
| `.env` | `DECISION_*`: бэкенд, устройство, порог каскада, пути. Читается юнитом (`EnvironmentFile=-<project>/.env`), образец — `.env.example` |
| `checkpoints/packs/` | обученные паки голов (`heads.pt`, `metadata.json`, `temperature.json`) |
| `checkpoints/risk.json` | обученная риск-модель (если включён risk-aware каскад) |
| `data/` | журнал обратной связи, аудит решений и другие файлы состояния |

`data/` снимается на работающем сервисе: для JSONL это безопасно, а для SQLite-журнала (`-wal`/`-shm`) остановите сервис или сделайте `sqlite3 <db> ".backup ..."` — `cp` живого файла может дать несогласованный снимок.

Не входят: `.venv` (пересобирается), `.cache/` (кэши модели и паков, скачиваются заново), веса энкодеров (качаются из HF или релиза), `checkpoints/finetune/` (воспроизводится рецептом и весит гигабайты).

Архивы складываются в `/var/backups/decision-cascade` (переопределяется `DECISION_BACKUP_ROOT`). Имя — `decision-cascade-<UTC timestamp>.tar.gz`, внутри — `.installed-version` с версией на момент бэкапа. Архив создаётся с правами `600`, `.env` внутри него тоже `600`; `restore_state` возвращает `.env` права `600` и отклоняет архивы с symlink/hardlink/специальными файлами.

```bash
sudo bash deploy/backup.sh /opt/decision-model
# backup: /var/backups/decision-cascade/decision-cascade-20261029T091500Z.tar.gz
```

## 3. Обновление

```bash
cd /opt/decision-model
sudo bash deploy/upgrade.sh /opt/decision-model
```

Порядок шагов (всё в одном скрипте, одинаково на Ubuntu и CentOS):

1. проверяет, что рабочее дерево git чистое;
2. делает бэкап `.env` + паков + риск-модели + `data/`;
3. `git fetch --tags --prune` и `git pull --ff-only`;
4. обновляет `.venv` из `uv.lock`;
5. перерендеривает systemd-юнит под фактический каталог и пользователя (hardening доезжает до существующей установки);
6. перезапускает `decision-api@api.service`;
7. ждёт `200` от `/ready` (по умолчанию 60 с).

Если `/ready` не поднялся — скрипт **сам откатывает** данные из бэкапа, код на предыдущий коммит (`git checkout --detach <old>`), пересобирает venv, перезапускает сервис и завершается с кодом `1`. После автоматического отката репозиторий остаётся в detached HEAD на старом коммите — вернуться на ветку:

```bash
sudo git -C /opt/decision-model checkout main
```

Параметры окружения скрипта:

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `DECISION_INSTANCE` | `api` | инстанс юнита `decision-api@<instance>` |
| `DECISION_READY_URL` | `http://127.0.0.1:8080/ready` | куда стучится проверка готовности |
| `DECISION_READY_TIMEOUT` | `60` | сколько секунд ждать `/ready` |
| `DECISION_BACKUP_ROOT` | `/var/backups/decision-cascade` | каталог бэкапов |

## 4. Ручной откат

Если обновление прошло, но качество/поведение не устроило:

```bash
# 1. данные (.env, паки, риск-модель) — из бэкапа
sudo bash deploy/restore.sh /var/backups/decision-cascade/decision-cascade-<stamp>.tar.gz /opt/decision-model

# 2. код — на предыдущий тег
sudo git -C /opt/decision-model checkout v0.13.0

# 3. venv и перезапуск
sudo bash -c 'source deploy/lib/common.sh; ensure_venv /opt/decision-model; restart_service api'

# 4. проверка
curl -fsS http://127.0.0.1:8080/ready
```

`restore.sh` сам перезапускает сервис и ждёт `/ready`; если сервис не поднялся — печатает команду для `systemctl status` и выходит с ошибкой. Пользователя и группу скрипт берёт из текущего юнита, создаёт `data/`, `checkpoints/packs` и `.cache/` и выравнивает владельца восстановленных каталогов по каталогу назначения — сервис под `decision` снова может писать в журнал.

## 5. Паритет Ubuntu/CentOS

| Шаг | Ubuntu | CentOS/RHEL |
| --- | --- | --- |
| Пакеты | `apt-get install python3 python3-venv python3-pip curl git ffmpeg` | `dnf install python3.11 python3.11-pip curl git`; ffmpeg — из RPM Fusion |
| venv | `python3 -m venv .venv` | `python3.11 -m venv .venv` |
| Каталог установки | `/opt/decision-model` (`DECISION_INSTALL_DIR`) | то же |
| Пользователь сервиса | системный `decision` (`DECISION_SERVICE_USER`) | то же |
| Python | 3.11+ (Ubuntu 24.04+; на 22.04 — `python3.11`) | 3.11+ (`python3.11` из AppStream) |
| systemd | `systemctl enable --now decision-api@api` | то же |
| upgrade/rollback | `deploy/upgrade.sh`, `deploy/restore.sh` | то же |

Видео требует `ffmpeg`/`ffprobe` 4.4+. Ubuntu-установщик ставит пакет `ffmpeg`; на Rocky/CentOS Stream его нет в base-репозитории, поэтому установщик проверяет бинарники и печатает инструкцию RPM Fusion. Без ffmpeg сервис поднимается с изображениями (`DECISION_VIDEO=auto`); `DECISION_VIDEO=on` делает отсутствие ffmpeg ошибкой старта, `off` отключает видео явно.

Что проверяется автоматически (`tests/test_deploy.py`):

- `distro_from_release` распознаёт `ubuntu`/`debian` и `centos`/`rocky`/`almalinux`/`rhel`, а неизвестный дистрибутив — отклоняет;
- бэкап и восстановление `.env`, паков и риск-модели на временном каталоге;
- `shellcheck -x` для всех `deploy/**/*.sh`;
- `render_unit` подставляет в юнит фактический каталог и пользователя и отклоняет нераскрытые placeholder'ы;
- `ensure_project_dir` разворачивает только закоммиченное состояние, не копирует `.venv`/`checkpoints` и не перезаписывает непустой каталог;
- systemd-юнит: `KillSignal=SIGTERM`, `TimeoutStopSec=30`, `--timeout-graceful-shutdown 30`, hardening-директивы и `ProtectHome` под путь установки (`tests/test_systemd_unit.py`);
- CI и `ensure_venv` ставят точные версии из `uv.lock` (`uv export --locked`), GitHub Actions запинены по SHA.

Реальный прогон на VM не автоматизирован: скрипты требуют root и systemd. Перед выкаткой на новый дистрибутив прогоните `install.sh` → `upgrade.sh` → `restore.sh` на одноразовой VM и сверьте `/ready`.

Интерпретатор выбирается один раз и одинаково для install и upgrade: `DECISION_PYTHON`, иначе первый доступный `python3.13`/`python3.12`/`python3.11`/ `python3` с версией ≥ 3.11. Если подходящего нет, скрипт падает с подсказкой (`dnf install python3.11`), а не собирает venv на 3.9. На Ubuntu 22.04 `python3` — это 3.10, поэтому нужен `python3.11` (deadsnakes) или 24.04.

Проверено вживую на обоих дистрибутивах: `install.sh` → `/health`, `/ready`, `/metrics`, `X-Request-ID`, `POST /decisions` → `upgrade.sh` → `backup.sh` → порча `.env` → `restore.sh` → teardown — **PASS**. Юнит рендерится под `/opt/decision-model`, сервис работает под пользователем `decision`, после teardown не остаётся ни юнита, ни каталога, ни пользователя.

| Дата | Дистрибутив | Версия | Что проверялось |
| --- | --- | --- | --- |
| 2026-10-29 | Ubuntu 24.04.5, systemd 255 | `0.15.0` | полный цикл |
| 2026-11-10 | CentOS Stream 9 (cloud VM) | `1.0.0` (`11fe196`) | полный цикл, `python3.11` из AppStream |

CentOS-прогон закрыл реальную поломку: `python3` там — 3.9, и установка собирала venv на нём. Теперь `python_bin` требует ≥ 3.11 и подсказывает `dnf install python3.11`; на Stream 9 ставится `python3.11` (3.11.13).

## 6. Аккуратное завершение

`systemctl restart`/`stop` посылает `SIGTERM`. uvicorn перестаёт принимать новые соединения, но доводит уже принятые запросы; `TimeoutStopSec=30` — верхняя граница. Контракт закреплён тестом `tests/test_graceful_shutdown.py`: запрос, начатый до `SIGTERM`, получает `200`, а не обрыв.

## 7. Reverse-proxy, лимиты и публичный доступ

Сервис не содержит встроенной аутентификации, CORS и rate-limit (`SECURITY.md`). Публиковать порт напрямую в интернет нельзя: ставьте nginx/traefik с TLS, аутентификацией, лимитом тела и rate-limit. Встроенный `DECISION_MAX_BODY_BYTES` — вторая линия, а не замена прокси.

Минимальный nginx-контур:

```nginx
limit_req_zone $binary_remote_addr zone=decision:10m rate=10r/s;

server {
    listen 443 ssl;
    server_name decision.example.com;

    client_max_body_size 2m;
    proxy_read_timeout 60s;

    location / {
        limit_req zone=decision burst=20 nodelay;
        auth_basic "decision-cascade";
        auth_basic_user_file /etc/nginx/.htpasswd;
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header X-Request-ID $request_id;
    }
}
```

- `client_max_body_size` должен быть не больше `DECISION_MAX_BODY_BYTES`; иначе запрос доедет до приложения и получит `413`.
- Для `/v1/systemone` с медиа поднимите оба лимита согласованно и держите `DECISION_MEDIA_ROOT` на отдельном каталоге.
- `X-Request-ID` из прокси валидируется сервисом; не подставляйте туда пользовательские данные.
- `/metrics`, `/info`, `/docs` не аутентифицированы на уровне приложения: закройте их на прокси или выключите `DECISION_EXPOSE_CONFIG` (когда появится) и документацию.
