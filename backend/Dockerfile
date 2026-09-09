# Math Reader backend — production API image.
#
# Used by the `backend` service in deploy/compose/prod.yaml. The build selects
# exactly one CPU, CUDA, or ROCm PyTorch profile. It serves the FastAPI app and
# (in glmocr mode) connects to the separate `ocr` container over HTTP. The same
# image also runs the canonical document worker; optional MinerU and TeX process
# execution is delegated through the narrow authenticated host-tool bridge.

# ---------- builder ----------
# uv ships as a static binary; we copy it in rather than depending on the host.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

ARG PYTORCH_VARIANT=cpu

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
    uv sync --frozen --no-install-project --no-default-groups \
        --extra "$PYTORCH_VARIANT"

# Install the project itself. Copy the complete small runtime source trees so
# imports, prompts, JSON vocabularies, and other package assets cannot drift
# from a hand-maintained image allowlist. Alembic is included for migrations.
# The sibling research_pipeline is excluded from the build context and runtime.
COPY pyproject.toml ./
COPY app ./app
COPY core ./core
COPY doc_processing ./doc_processing
COPY host_tool_wire ./host_tool_wire
COPY alembic ./alembic
COPY alembic.ini ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --extra "$PYTORCH_VARIANT"

# Add GPL-licensed libzim only to the corpus worker environment. The API image
# below retains the base environment and never contains or imports this package.
FROM builder AS external-source-worker-builder

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group external-source-worker \
        --extra "$PYTORCH_VARIANT"

# ---------- runtime ----------
FROM python:3.13-slim-bookworm@sha256:c45a22ea000adfd9cda29364bbe7edd23001ce5cc2ad15857cfbf7766943b9ca AS runtime-base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:${PATH}" \
    PYTHONPATH=/app

# Non-root user for the long-running web process.
RUN groupadd --system --gid 1001 mathreader \
    && useradd --system --uid 1001 --gid mathreader --create-home --home-dir /app mathreader \
    && install -d -o mathreader -g mathreader -m 0700 /var/lib/math-reader \
    # The public corpus volume is written by UID 1001 but read by the API's
    # host-mapped UID. Its checkout contents contain no credentials.
    && install -d -o mathreader -g mathreader -m 0755 /app/.runtime/external_sources

WORKDIR /app

COPY --from=builder --chown=mathreader:mathreader /app/.venv /app/.venv
COPY --from=builder --chown=mathreader:mathreader /src/app /app/app
COPY --from=builder --chown=mathreader:mathreader /src/core /app/core
COPY --from=builder --chown=mathreader:mathreader /src/doc_processing /app/doc_processing
COPY --from=builder --chown=mathreader:mathreader /src/host_tool_wire /app/host_tool_wire
COPY --from=builder --chown=mathreader:mathreader /src/alembic /app/alembic
COPY --from=builder --chown=mathreader:mathreader /src/alembic.ini /app/alembic.ini

USER mathreader

# The Compose healthcheck probes the shallow /health liveness route.
# The container only listens on the Compose network; the host port is published
# (or not) by the service definition in deploy/compose/prod.yaml.
EXPOSE 8000

# Dedicated corpus worker: same application code and worker-only dependency set,
# plus Git for the authoritative nLab and Stacks mirrors.
FROM runtime-base AS external-source-worker

USER root

ENV CELERY_WORKER_ROLE=external_source

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        git \
    && rm -rf /var/lib/apt/lists/* \
    && command -v git >/dev/null

USER mathreader

COPY --from=external-source-worker-builder --chown=mathreader:mathreader /app/.venv /app/.venv

CMD ["celery", "-A", "app.celery_app", "worker", "--loglevel=info", "--queues=math_reader.external_sources", "--concurrency=1"]

# The final/default target is the API image.
FROM runtime-base AS runtime

CMD ["uvicorn", "app.main:app", "--no-access-log", "--host", "0.0.0.0", "--port", "8000"]
