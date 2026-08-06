# Math Reader backend — production API image.
#
# Used by the `backend` service in compose.prod.yaml. This is the slim,
# non-GPU image: it serves the FastAPI app and (in glmocr mode) connects to
# the separate `ocr` container over HTTP. In MinerU mode the worker runs on the
# host so it can use the host-installed MinerU executable and GPU environment.

# ---------- builder ----------
# uv ships as a static binary; we copy it in rather than depending on the host.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /src

# Resolve dependencies from the lockfile first so source changes do not
# invalidate the dependency layer. `--no-dev` excludes the dev group; the
# research-only and development groups stay outside this shared runtime image.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --no-group research

# Install the project itself. Copy the complete small runtime source trees so
# imports, prompts, JSON vocabularies, and other package assets cannot drift
# from a hand-maintained image allowlist. Alembic is included for migrations.
COPY pyproject.toml ./
COPY app ./app
COPY core ./core
COPY doc_processing ./doc_processing
COPY alembic ./alembic
COPY alembic.ini ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-group research

# ---------- runtime ----------
FROM python:3.13-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:${PATH}" \
    PYTHONPATH=/app

# Non-root user for the long-running web process.
RUN groupadd --system --gid 1001 mathreader \
    && useradd --system --uid 1001 --gid mathreader --create-home --home-dir /app mathreader \
    && install -d -o mathreader -g mathreader -m 0700 /var/lib/math-reader

WORKDIR /app

COPY --from=builder --chown=mathreader:mathreader /app/.venv /app/.venv
COPY --from=builder --chown=mathreader:mathreader /src/app /app/app
COPY --from=builder --chown=mathreader:mathreader /src/core /app/core
COPY --from=builder --chown=mathreader:mathreader /src/doc_processing /app/doc_processing
COPY --from=builder --chown=mathreader:mathreader /src/alembic /app/alembic
COPY --from=builder --chown=mathreader:mathreader /src/alembic.ini /app/alembic.ini

USER mathreader

# The Compose healthcheck probes the shallow /health liveness route.
# The container only listens on the Compose network; the host port is published
# (or not) by the service definition in compose.prod.yaml.
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--no-access-log", "--host", "0.0.0.0", "--port", "8000"]
