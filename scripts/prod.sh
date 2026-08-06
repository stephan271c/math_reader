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
PROD_PREFIX="[prod]"
BACKEND_IMAGE="math-reader-backend:local"
RUNTIME_DIR="$ROOT/.runtime"
WORKER_OWNER_FILE="$RUNTIME_DIR/prod-worker.owner"
WORKER_LOG_FILE="$RUNTIME_DIR/prod-worker.log"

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

ensure_backend_parser_image() {
  if docker image inspect "$BACKEND_IMAGE" >/dev/null 2>&1; then
    return
  fi
  printf '%s Building backend image for canonical OCR configuration parsing...\n' "$PROD_PREFIX"
  docker build --file "$ROOT/backend/Dockerfile" --tag "$BACKEND_IMAGE" "$ROOT/backend"
}

load_ocr_preference() {
  ensure_config_volume
  local config_raw parsed
  local -a parsed_lines
  config_raw="$(read_config_preference)"

  if [[ "$config_raw" == "MISSING" ]]; then
    provider="glmocr"
    boot_preference='{"provider":"glmocr"}'
    printf '%s No OCR preference saved yet; starting in glmocr mode (default).\n' "$PROD_PREFIX"
    printf '%s Switch in Settings -> OCR service and run scripts/prod.sh restart to change.\n' "$PROD_PREFIX"
  else
    ensure_backend_parser_image
    if ! parsed="$(printf '%s' "$config_raw" | docker run --rm --interactive "$BACKEND_IMAGE" python -m app.settings.ocr_launcher)"; then
      printf '%s Could not load OCR preference from config.json.\n' "$PROD_PREFIX" >&2
      return 1
    fi
    mapfile -t parsed_lines <<<"$parsed"
    if [[ "${#parsed_lines[@]}" -ne 2 ]]; then
      printf '%s OCR configuration adapter returned an invalid response.\n' "$PROD_PREFIX" >&2
      return 1
    fi
    provider="${parsed_lines[0]}"
    boot_preference="${parsed_lines[1]}"
  fi

  if [[ "$provider" == "glmocr" ]]; then
    compose_profile="glmocr"
  else
    compose_profile=""
  fi
  export MATH_READER_OCR_BOOT_PREFERENCE="$boot_preference"
  printf '%s OCR mode: %s\n' "$PROD_PREFIX" "$provider"
}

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

compose_all_cmd() {
  COMPOSE_PROFILES="glmocr" docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" "$@"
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

process_start_time() {
  local stat remainder
  stat="$(<"/proc/$1/stat")" || return 1
  remainder="${stat#*) }"
  awk '{print $20}' <<<"$remainder"
}

worker_owner_is_valid() {
  local pid="$1" start_time="$2" token="$3" pgid current_start
  [[ "$pid" =~ ^[1-9][0-9]*$ && "$start_time" =~ ^[1-9][0-9]*$ && -n "$token" ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]')"
  [[ "$pgid" == "$pid" ]] || return 1
  current_start="$(process_start_time "$pid")" || return 1
  [[ "$current_start" == "$start_time" ]] || return 1
  tr '\0' '\n' <"/proc/$pid/environ" 2>/dev/null \
    | grep -Fqx "MATH_READER_PROD_WORKER_TOKEN=$token"
}

load_worker_owner() {
  HOST_WORKER_PID=""
  [[ -f "$WORKER_OWNER_FILE" ]] || return 1
  local pid="" start_time="" token="" key value
  while IFS='=' read -r key value; do
    case "$key" in
      pid) pid="$value" ;;
      start_time) start_time="$value" ;;
      token) token="$value" ;;
      *)
        rm -f -- "$WORKER_OWNER_FILE"
        return 1
        ;;
    esac
  done <"$WORKER_OWNER_FILE"
  if ! worker_owner_is_valid "$pid" "$start_time" "$token"; then
    printf '%s Discarding stale or unverified host worker ownership.\n' "$PROD_PREFIX" >&2
    rm -f -- "$WORKER_OWNER_FILE"
    return 1
  fi
  HOST_WORKER_PID="$pid"
  WORKER_START_TIME="$start_time"
  WORKER_TOKEN="$token"
}

persist_worker_owner() {
  mkdir -p -- "$RUNTIME_DIR"
  chmod 0700 "$RUNTIME_DIR"
  local temporary="$WORKER_OWNER_FILE.tmp.${$}"
  umask 077
  printf 'pid=%s\nstart_time=%s\ntoken=%s\n' \
    "$HOST_WORKER_PID" "$WORKER_START_TIME" "$WORKER_TOKEN" >"$temporary"
  mv -- "$temporary" "$WORKER_OWNER_FILE"
}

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
  WORKER_TOKEN="${$}-$(date +%s%N)-${RANDOM}"
  local -a worker_env=(
    "DATABASE_URL=postgresql+asyncpg://${DB_USER:-postgres}:${DB_PASSWORD:-postgres}@localhost:5433/${DB_NAME:-math_reader}"
    "SYNC_DATABASE_URL=postgresql+psycopg://${DB_USER:-postgres}:${DB_PASSWORD:-postgres}@localhost:5433/${DB_NAME:-math_reader}"
    "REDIS_URL=redis://localhost:6380/0"
    "CELERY_BROKER_URL=redis://localhost:6380/0"
    "MATH_READER_OCR_BOOT_PREFERENCE=${boot_preference}"
    "MATH_READER_PROD_WORKER_TOKEN=${WORKER_TOKEN}"
    "OCR_ENABLED=true"
    "OCR_MANAGE_CONTAINER=false"
    "OCR_API_HOST=127.0.0.1"
    "OCR_API_PORT=8080"
    "STATEMENT_TASK_SOFT_TIME_LIMIT_SECONDS=18000"
    "STATEMENT_TASK_TIME_LIMIT_SECONDS=18300"
    "APP_EXTRACTION_CONCURRENCY=2"
    "APP_EXTRACTION_DELAY_SECONDS=15"
    "APP_EXTRACTION_DELAY_AFTER_REQUEST=5"
  )

  # Merge in the LLM keys from .env so the worker can call the model.
  export LLM_API_KEY LLM_MODEL LLM_PROVIDER LLM_BASE_URL

  mkdir -p -- "$RUNTIME_DIR"
  setsid env "${worker_env[@]}" uv run --project "$ROOT/backend" \
    celery -A app.celery_app worker \
    --loglevel=info --queues=math_reader.ocr --concurrency=1 \
    >"$WORKER_LOG_FILE" 2>&1 &
  HOST_WORKER_PID=$!
  for _attempt in $(seq 1 50); do
    if [[ "$(ps -o pgid= -p "$HOST_WORKER_PID" 2>/dev/null | tr -d '[:space:]')" == "$HOST_WORKER_PID" ]]; then
      break
    fi
    sleep 0.02
  done
  WORKER_START_TIME="$(process_start_time "$HOST_WORKER_PID")"
  if ! worker_owner_is_valid "$HOST_WORKER_PID" "$WORKER_START_TIME" "$WORKER_TOKEN"; then
    printf '%s Host worker did not establish verifiable ownership.\n' "$PROD_PREFIX" >&2
    kill -TERM "-$HOST_WORKER_PID" 2>/dev/null || kill -TERM "$HOST_WORKER_PID" 2>/dev/null || true
    HOST_WORKER_PID=""
    return 1
  fi
  persist_worker_owner
  printf '%s Host worker PID %s (logs: %s).\n' "$PROD_PREFIX" "$HOST_WORKER_PID" "$WORKER_LOG_FILE"
}

stop_host_worker() {
  if ! load_worker_owner; then
    return
  fi
  printf '%s Stopping host worker (PID %s)...\n' "$PROD_PREFIX" "$HOST_WORKER_PID"
  # Signal the whole session group; celery spawns subprocesses.
  if kill -TERM "-$HOST_WORKER_PID" 2>/dev/null; then
    # Wait up to 15s for graceful shutdown, matching dev's shutdown timeout.
    for _ in $(seq 1 150); do
      kill -0 "-$HOST_WORKER_PID" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 "-$HOST_WORKER_PID" 2>/dev/null; then
      if worker_owner_is_valid "$HOST_WORKER_PID" "$WORKER_START_TIME" "$WORKER_TOKEN"; then
        kill -KILL "-$HOST_WORKER_PID" 2>/dev/null || true
      else
        printf '%s Host worker ownership changed during shutdown; refusing force signal.\n' "$PROD_PREFIX" >&2
      fi
    fi
  fi
  rm -f -- "$WORKER_OWNER_FILE"
  HOST_WORKER_PID=""
}

# -----------------------------------------------------------------------------
# Subcommands.
# -----------------------------------------------------------------------------
cmd_up() {
  load_ocr_preference
  stop_host_worker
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
  stop_host_worker
  compose_all_cmd down
}

# -----------------------------------------------------------------------------
# Dispatch. Worker ownership is settled independently of the newly selected OCR
# mode, so down never needs to parse configuration and up cannot duplicate one.
# -----------------------------------------------------------------------------
SUBCOMMAND="${1:-up}"
shift || true

case "$SUBCOMMAND" in
  up)
    cmd_up
    ;;
  down)
    cmd_down
    ;;
  restart)
    cmd_down
    cmd_up
    ;;
  logs)
    if load_worker_owner; then
      printf '%s Host worker log: %s (tail -f in another terminal).\n' "$PROD_PREFIX" "$WORKER_LOG_FILE"
    fi
    compose_all_cmd logs -f
    ;;
  ps|status)
    compose_all_cmd ps
    if load_worker_owner; then
      printf '%s Host worker running (PID %s).\n' "$PROD_PREFIX" "$HOST_WORKER_PID"
    fi
    ;;
  *)
    # Forward unknown subcommands to compose (e.g. `build`, `pull`, `config`).
    compose_all_cmd "$SUBCOMMAND" "$@"
    ;;
esac
