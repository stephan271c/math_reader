# Math Reader backend — production API image.
#
# Used by the `backend` service in compose.prod.yaml. This is the slim,
# non-GPU image: it serves the FastAPI app and (in glmocr mode) connects to
# the separate `ocr` container over HTTP. For MinerU mode the Celery worker
# must run from Dockerfile.mineru instead, which layers MinerU on top of this
# base and reserves a GPU.

# ---------- builder ----------
# uv ships as a static binary; we copy it in rather than depending on the host.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /src

# Resolve dependencies from the lockfile first so source changes do not
# invalidate the dependency layer. `--no-dev` excludes the dev/research groups
# (pyproject [tool.uv] default-groups = "all") for a lean runtime image.
COPY backend/pyproject.toml backend/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# Install the project itself. app/ is the only runtime source the container
# needs; alembic migrations live under backend/alembic and are included so the
# `migrate` service can run them.
COPY backend/pyproject.toml ./
COPY backend/app ./app
COPY backend/alembic ./alembic
COPY backend/alembic.ini ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# ---------- runtime ----------
FROM python:3.13-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:${PATH}" \
    PYTHONPATH=/app

# Non-root user for the long-running web process.
RUN groupadd --system --gid 1001 mathreader \
    && useradd --system --uid 1001 --gid mathreader --create-home --home-dir /app mathreader

WORKDIR /app

COPY --from=builder --chown=mathreader:mathreader /app/.venv /app/.venv
COPY --from=builder --chown=mathreader:mathreader /src/app /app/app
COPY --from=builder --chown=mathreader:mathreader /src/alembic /app/alembic
COPY --from=builder --chown=mathreader:mathreader /src/alembic.ini /app/alembic.ini

USER mathreader

# The Compose healthcheck probes /docs (the backend exposes no /health route).
# The container only listens on the Compose network; the host port is published
# (or not) by the service definition in compose.prod.yaml.
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--no-access-log", "--host", "0.0.0.0", "--port", "8000"]
