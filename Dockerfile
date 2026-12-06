# Образ сервиса decision-cascade: CPU, hash-энкодер по умолчанию, без весов.
#
# Сборка из исходников текущего коммита, чтобы тег образа совпадал с тегом git:
#   docker build -t slavabars/decision-cascade:1.16.3 .
#
# В образ не входят датасеты, чекпоинты и тесты. Веса подключаются томом
# (DECISION_CHECKPOINT_DIR) или скачиваются при старте (DECISION_PACK_REPO).
# Тренировочные и eval-зависимости не ставятся: образ нужен для сервиса и MCP.

ARG PYTHON_VERSION=3.11

FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

# CPU-сборка torch: иначе pip тянет nvidia-* и образ раздувается на гигабайты.
RUN pip install --prefix=/install \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.0"

# Runtime-зависимости сервиса. Список сознательно уже requirements.txt:
# trl/datasets/peft/accelerate/pytest/ruff в образ не нужны.
# Тест tests/test_docker_assets.py сверяет, что здесь нет пакетов вне requirements.
RUN pip install --prefix=/install \
        "transformers>=4.40" \
        "Pillow>=10" \
        "pydantic>=2.0" \
        "fastapi>=0.110" \
        "uvicorn[standard]>=0.29" \
        "prometheus-client>=0.20" \
        "httpx>=0.27" \
        "numpy>=1.26" \
        "scipy>=1.12" \
        "cryptography>=42" \
        "opentelemetry-api>=1.25" \
        "opentelemetry-sdk>=1.25"

COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
COPY api ./api
COPY eval ./eval
COPY training ./training

# --no-deps: зависимости уже стоят выше, повторно их не разрешаем.
RUN pip install --prefix=/install --no-deps .

FROM python:${PYTHON_VERSION}-slim AS runtime

ARG VERSION=0.0.0

LABEL org.opencontainers.image.title="decision-cascade" \
      org.opencontainers.image.description="Local engine for typed, calibrated decisions (Noul/Choice/Score) with the SystemOne protocol" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/slavabars/decision-cascade" \
      org.opencontainers.image.url="https://dc.dcns.ru/"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DECISION_DEVICE=cpu \
    DECISION_DTYPE=float32 \
    DECISION_CHECKPOINT_DIR=/app/checkpoints \
    DECISION_UNTRAINED=allow \
    HF_HOME=/app/.cache/huggingface \
    DECISION_PACK_CACHE=/app/.cache/packs

RUN groupadd --system decision \
 && useradd --system --gid decision --home-dir /app --shell /usr/sbin/nologin decision \
 && mkdir -p /app/checkpoints /app/data /app/.cache \
 && chown -R decision:decision /app

COPY --from=builder /install /usr/local

WORKDIR /app
USER decision

EXPOSE 8000

# Liveness без curl: в slim-образе его нет.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "api.server.main:app", "--host", "0.0.0.0", "--port", "8000"]
