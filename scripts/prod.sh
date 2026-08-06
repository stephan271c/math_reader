#!/usr/bin/env bash
# =============================================================================
# Math Reader — local production launcher.
#
# This is prod's counterpart to scripts/dev.sh. Like dev.sh it is NOT just a
# docker compose forwarder: it reads the saved OCR preference (config.json,
# the file the Settings UI writes), derives the matching topology, and brings
# up the right containers — mirroring how local_dev.py derives the same values
# for the dev launcher.
#
# The OCR provider is NOT chosen by .env. It is chosen by the user in
# Settings -> OCR service, persisted to config.json, and read here at startup.
# Switching in the UI + restarting prod.sh picks up the new mode.
#
# Two modes (selected by config.json):
#
#   glmocr  Fully containerized. Compose runs postgres, redis, migrate,
#           backend, ocr (GPU container), worker (slim, calls ocr over HTTP),
#           and frontend. prod.sh just runs `docker compose up`.
#
#   mineru  HYBRID. Compose runs postgres, redis, migrate, backend, frontend.
#           There is NO worker container and NO ocr container. prod.sh ALSO
#           starts the Celery worker ON THE HOST (same as dev.sh), where it
#           uses the host's already-installed `mineru` binary and the host GPU.
#           postgres/redis are published to 127.0.0.1 so the host worker can
#           reach them.
#
# config.json is stored in a named Docker volume (math-reader-prod-config)
# mounted into the backend container at /var/lib/math-reader/config.json.
# The Settings UI writes there; prod.sh reads the same file from the host via
# `docker run --rm -v ... cat`. This is the cross-boundary bridge.
#
# USAGE
#   scripts/prod.sh up       build images (if needed) + start matching stack
#   scripts/prod.sh down     stop containers and the host worker
#   scripts/prod.sh restart  down then up (re-reads config.json for the mode)
#   scripts/prod.sh logs     tail container logs
#   scripts/prod.sh ps       show status
# =============================================================================

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

COMPOSE_FILE="$ROOT/compose.prod.yaml"
ENV_FILE="$ROOT/.env"
CONFIG_VOLUME="math-reader-prod-config"
CONFIG_CONTAINER_PATH="/var/lib/math-reader/config.json"
PROD_PREFIX="[prod]"

# -----------------------------------------------------------------------------
# Load .env (LLM keys, ports, DB creds). Fail loudly if missing.
# -----------------------------------------------------------------------------
if [[ ! -f "$ENV_FILE" ]]; then
  printf '%s No .env found. Copy docker/.env.example first:\n' "$PROD_PREFIX" >&2
  printf '%s   cp docker/.env.example .env\n' "$PROD_PREFIX" >&2
  exit 1
fi
set -a
# shellcheck disable=SC1090
. "$ENV_FILE"
set +a

# Exported so Compose interpolates the same values.
export DB_NAME DB_USER DB_PASSWORD BACKEND_PORT FRONTEND_PORT
export NEXT_PUBLIC_API_URL LLM_API_KEY LLM_MODEL LLM_PROVIDER LLM_BASE_URL

# -----------------------------------------------------------------------------
# Read the saved OCR preference from config.json in the named volume.
#
# The file is written by the in-container Settings UI, so it lives inside the
# Docker volume, not on the host filesystem. We extract it with a one-shot
# `docker run --rm -v`. This is the only cross-boundary read.
#
# If the volume or file is absent, we fall back to the GLM default (matching
# OcrConfigRepository.read()'s FileNotFoundError -> DEFAULT_OCR_PREFERENCE).
# -----------------------------------------------------------------------------
ensure_config_volume() {
  if ! docker volume inspect "$CONFIG_VOLUME" >/dev/null 2>&1; then
    docker volume create "$CONFIG_VOLUME" >/dev/null
  fi
}

read_config_preference() {
  # Prints the raw config.json contents to stdout, or "MISSING" if absent.
  # Uses a throwaway alpine container with the volume mounted read-only.
  docker run --rm -v "${CONFIG_VOLUME}:/cfg:ro" alpine:3 \
    sh -c "cat '/cfg/config.json' 2>/dev/null || echo MISSING" 2>/dev/null
}

ensure_config_volume
config_raw="$(read_config_preference)"

if [[ "$config_raw" == "MISSING" ]]; then
  # First run: no preference saved yet. Use the GLM default (matches
  # OcrConfigRepository's DEFAULT_OCR_PREFERENCE) so the stack comes up and
  # the user can then switch in Settings if they want mineru.
  provider="glmocr"
  printf '%s No OCR preference saved yet; starting in glmocr mode (default).\n' "$PROD_PREFIX"
  printf '%s Switch in Settings -> OCR service and run scripts/prod.sh restart to change.\n' "$PROD_PREFIX"
else
  # Extract the provider field with grep/sed. config.json is a small,
  # single-purpose file shaped like {"schema_version":1,"ocr":{"provider":"glmocr"}}.
  # We avoid jq to keep the dependency surface at docker-only.
  provider="$(printf '%s' "$config_raw" | sed -n 's/.*"provider"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n1)"
  if [[ -z "$provider" ]]; then
    printf '%s Could not parse OCR provider from config.json:\n' "$PROD_PREFIX" >&2
    printf '%s   %s\n' "$PROD_PREFIX" "$config_raw" >&2
    exit 1
  fi
fi

# Serialize the boot preference (MATH_READER_OCR_BOOT_PREFERENCE). This must
# be the INNER preference object only — {"provider":"glmocr"} — NOT wrapped in
# the config.json envelope. This matches what serialize_ocr_boot_preference()
# produces in app/settings/ocr.py and what local_dev.py injects.
case "$provider" in
  glmocr)
    boot_preference='{"provider":"glmocr"}'
    compose_profile="glmocr"
    ;;
  mineru)
    # Preserve mineru_executable if config.json carried one; else null.
    exec_field="$(printf '%s' "$config_raw" \
      | sed -n 's/.*"mineru_executable"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n1)"
    if [[ -n "$exec_field" ]]; then
      boot_preference='{"provider":"mineru","mineru_executable":"'"$exec_field"'"}'
    else
      boot_preference='{"provider":"mineru","mineru_executable":null}'
    fi
    compose_profile=""
    ;;
  *)
    printf '%s Unknown OCR provider "%s" in config.json.\n' "$PROD_PREFIX" "$provider" >&2
    exit 1
    ;;
esac

export MATH_READER_OCR_BOOT_PREFERENCE="$boot_preference"
printf '%s OCR mode: %s\n' "$PROD_PREFIX" "$provider"

# -----------------------------------------------------------------------------
# Compose invocation helpers.
# -----------------------------------------------------------------------------
compose_cmd() {
  if [[ -n "$compose_profile" ]]; then
    COMPOSE_PROFILES="$compose_profile" docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" "$@"
  else
    docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" "$@"
  fi
}

# -----------------------------------------------------------------------------
# Host Celery worker (mineru mode only).
#
# Mirrors local_dev.py's worker command: `uv run celery -A app.celery_app worker
# --queues=math_reader.ocr --concurrency=1` from backend/, with the host
# environment pointing at the loopback-published postgres/redis and the host's
# mineru on PATH. We run it in a new session group so we can signal the whole
# tree on shutdown, same as dev.sh.
# -----------------------------------------------------------------------------
HOST_WORKER_PID=""

start_host_worker() {
  printf '%s Starting host Celery worker (mineru subprocess mode)...\n' "$PROD_PREFIX"

  # Verify mineru is reachable on the host, since this whole mode depends on it.
  if ! command -v mineru >/dev/null 2>&1 \
     && ! command -v mineru2 >/dev/null 2>&1; then
    printf '%s WARNING: no `mineru` on host PATH. OCR tasks will fail until it is installed.\n' "$PROD_PREFIX" >&2
    printf '%s          See ocr_how_to.md.\n' "$PROD_PREFIX" >&2
  fi

  # Assemble the worker env. These mirror local_dev.py's host_environment +
  # worker_defaults exactly so the host worker behaves like the dev one.
  local worker_env
  worker_env="$(
    cat <<EOF
DATABASE_URL=postgresql+asyncpg://${DB_USER:-postgres}:${DB_PASSWORD:-postgres}@localhost:5433/${DB_NAME:-math_reader}
SYNC_DATABASE_URL=postgresql+psycopg://${DB_USER:-postgres}:${DB_PASSWORD:-postgres}@localhost:5433/${DB_NAME:-math_reader}
REDIS_URL=redis://localhost:6380/0
CELERY_BROKER_URL=redis://localhost:6380/0
MATH_READER_OCR_BOOT_PREFERENCE=${boot_preference}
OCR_ENABLED=true
OCR_MANAGE_CONTAINER=false
OCR_API_HOST=127.0.0.1
OCR_API_PORT=8080
STATEMENT_TASK_SOFT_TIME_LIMIT_SECONDS=18000
STATEMENT_TASK_TIME_LIMIT_SECONDS=18300
APP_EXTRACTION_CONCURRENCY=2
APP_EXTRACTION_DELAY_SECONDS=15
APP_EXTRACTION_DELAY_AFTER_REQUEST=5
EOF
  )"

  # Merge in the LLM keys from .env so the worker can call the model.
  export LLM_API_KEY LLM_MODEL LLM_PROVIDER LLM_BASE_URL

  # Start in a new session so SIGINT/SIGTERM reach the celery tree.
  # `env` carries the worker_env file as KEY=VALUE lines.
  setsid env $worker_env uv run --project "$ROOT/backend" \
    celery -A app.celery_app worker \
    --loglevel=info --queues=math_reader.ocr --concurrency=1 \
    >/tmp/math-reader-prod-worker.log 2>&1 &
  HOST_WORKER_PID=$!
  printf '%s Host worker PID %s (logs: /tmp/math-reader-prod-worker.log).\n' "$PROD_PREFIX" "$HOST_WORKER_PID"
}

stop_host_worker() {
  if [[ -z "$HOST_WORKER_PID" ]]; then
    return
  fi
  printf '%s Stopping host worker (PID %s)...\n' "$PROD_PREFIX" "$HOST_WORKER_PID"
  # Signal the whole session group; celery spawns subprocesses.
  set +e
  if kill -TERM "-$HOST_WORKER_PID" 2>/dev/null; then
    # Wait up to 15s for graceful shutdown, matching dev's shutdown timeout.
    for _ in $(seq 1 150); do
      kill -0 "-$HOST_WORKER_PID" 2>/dev/null || break
      sleep 0.1
    done
    # Force-kill anything still alive in the group.
    kill -KILL "-$HOST_WORKER_PID" 2>/dev/null
  fi
  set -e
  HOST_WORKER_PID=""
}

# -----------------------------------------------------------------------------
# Subcommands.
# -----------------------------------------------------------------------------
cmd_up() {
  printf '%s Building images (if needed)...\n' "$PROD_PREFIX"
  compose_cmd build
  printf '%s Starting containers...\n' "$PROD_PREFIX"
  compose_cmd up -d
  printf '%s Waiting for backend health...\n' "$PROD_PREFIX"
  # Give the migrate service + backend a moment to come up. We don't do the
  # elaborate readiness polling local_dev.py does; Compose healthchecks gate
  # startup, so by the time `up -d` returns, ordering is satisfied.
  if [[ "$provider" == "mineru" ]]; then
    start_host_worker
  fi
  printf '%s Ready. Frontend: http://localhost:%s  Backend: http://localhost:%s/docs (health: /health)\n' \
    "$PROD_PREFIX" "${FRONTEND_PORT:-3000}" "${BACKEND_PORT:-8000}"
}

cmd_down() {
  if [[ "$provider" == "mineru" ]]; then
    stop_host_worker
  fi
  compose_cmd down
}

# -----------------------------------------------------------------------------
# Dispatch. We resolve the mode BEFORE dispatching so `down`/`restart` know
# whether a host worker is running (it is tracked across restarts via a pidfile).
# -----------------------------------------------------------------------------
SUBCOMMAND="${1:-up}"
shift || true

# Persist the host worker PID so `down` after a separate `up` invocation can
# still find it.
PIDFILE="/tmp/math-reader-prod-worker.pid"
if [[ -f "$PIDFILE" ]]; then
  HOST_WORKER_PID="$(cat "$PIDFILE" 2>/dev/null || echo "")"
fi

case "$SUBCOMMAND" in
  up)
    cmd_up
    if [[ -n "$HOST_WORKER_PID" ]]; then
      echo "$HOST_WORKER_PID" > "$PIDFILE"
    fi
    ;;
  down)
    cmd_down
    rm -f "$PIDFILE"
    ;;
  restart)
    cmd_down
    cmd_up
    if [[ -n "$HOST_WORKER_PID" ]]; then
      echo "$HOST_WORKER_PID" > "$PIDFILE"
    fi
    ;;
  logs)
    if [[ "$provider" == "mineru" ]]; then
      printf '%s Host worker log: /tmp/math-reader-prod-worker.log (tail -f in another terminal).\n' "$PROD_PREFIX"
    fi
    compose_cmd logs -f
    ;;
  ps|status)
    compose_cmd ps
    if [[ -n "$HOST_WORKER_PID" ]] && kill -0 "$HOST_WORKER_PID" 2>/dev/null; then
      printf '%s Host worker running (PID %s).\n' "$PROD_PREFIX" "$HOST_WORKER_PID"
    fi
    ;;
  *)
    # Forward unknown subcommands to compose (e.g. `build`, `pull`, `config`).
    compose_cmd "$SUBCOMMAND" "$@"
    ;;
esac
