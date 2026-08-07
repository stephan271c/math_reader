#!/usr/bin/env bash
# Start the local production stack.
#
# GLM-OCR runs entirely in Docker. MinerU is expected to be installed on the
# host; in that mode this script starts the Celery worker on the host and the
# worker invokes the configured `mineru` executable once per PDF.
#
# Usage: scripts/prod.sh {up|down|restart|logs|ps}

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

COMPOSE_FILE="$ROOT/compose.prod.yaml"
BACKEND_IMAGE="math-reader-backend:local"
RUNTIME_DIR="$ROOT/.runtime"
WORKER_PID_FILE="$RUNTIME_DIR/prod-worker.pid"
WORKER_LOG_FILE="$RUNTIME_DIR/prod-worker.log"
PROD_PREFIX="[prod]"

# These are ordinary process-environment overrides, not a required .env file.
export DB_NAME="${DB_NAME:-math_reader}"
export DB_USER="${DB_USER:-postgres}"
export DB_PASSWORD="${DB_PASSWORD:-postgres}"
export BACKEND_PORT="${BACKEND_PORT:-8000}"
export FRONTEND_PORT="${FRONTEND_PORT:-3000}"
export MATH_READER_OCR_BOOT_PREFERENCE='{"provider":"glmocr"}'

configure_host_config() {
  local config_path config_parent

  if [[ "${MATH_READER_CONFIG_PATH+x}" == "x" ]]; then
    [[ -n "$MATH_READER_CONFIG_PATH" ]] || {
      printf '%s MATH_READER_CONFIG_PATH must be nonblank when present.\n' \
        "$PROD_PREFIX" >&2
      return 1
    }
    config_path="$MATH_READER_CONFIG_PATH"
  else
    case "$(uname -s)" in
      Darwin)
        config_path="${HOME}/Library/Application Support/Math Reader/config.json"
        ;;
      Linux*)
        if [[ -n "${XDG_CONFIG_HOME:-}" && "$XDG_CONFIG_HOME" == /* ]]; then
          config_path="${XDG_CONFIG_HOME}/math_reader/config.json"
        else
          config_path="${HOME}/.config/math_reader/config.json"
        fi
        ;;
      *)
        printf '%s Unsupported platform for OCR configuration.\n' \
          "$PROD_PREFIX" >&2
        return 1
        ;;
    esac
  fi

  config_parent="$(dirname -- "$config_path")"
  if [[ ! -d "$config_parent" ]]; then
    (umask 077 && mkdir -p -- "$config_parent")
  fi
  config_parent="$(cd "$config_parent" && pwd -P)"
  CONFIG_PATH="${config_parent}/$(basename -- "$config_path")"

  export MATH_READER_CONFIG_DIR="$config_parent"
  export MATH_READER_CONFIG_BASENAME="$(basename -- "$CONFIG_PATH")"
  export MATH_READER_HOST_UID="$(id -u)"
  export MATH_READER_HOST_GID="$(id -g)"
  export MATH_READER_HOST_USERNAME="$(id -un)"
}

configure_host_huggingface_cache() {
  local cache_dir

  if [[ "${MATH_READER_HF_CACHE_DIR+x}" == "x" ]]; then
    [[ -n "$MATH_READER_HF_CACHE_DIR" ]] || {
      printf '%s MATH_READER_HF_CACHE_DIR must be nonblank when present.\n' \
        "$PROD_PREFIX" >&2
      return 1
    }
    cache_dir="$MATH_READER_HF_CACHE_DIR"
  else
    cache_dir="${HOME}/.cache/huggingface"
  fi

  [[ "$cache_dir" == /* ]] || {
    printf '%s MATH_READER_HF_CACHE_DIR must be an absolute path.\n' \
      "$PROD_PREFIX" >&2
    return 1
  }
  mkdir -p -- "$cache_dir"
  cache_dir="$(cd "$cache_dir" && pwd -P)"
  export MATH_READER_HF_CACHE_DIR="$cache_dir"
}

read_config() {
  [[ -e "$CONFIG_PATH" ]] || return 3
  [[ -f "$CONFIG_PATH" && -r "$CONFIG_PATH" ]] || return 13
  cat -- "$CONFIG_PATH"
}

load_ocr_preference() {
  local config_raw parsed parsed_line status
  local -a parsed_lines
  parsed_lines=()
  if config_raw="$(read_config)"; then
    status=0
  else
    status=$?
  fi

  if [[ "$status" -eq 3 ]]; then
    provider="glmocr"
    boot_preference='{"provider":"glmocr"}'
    printf '%s No saved OCR setting; using GLM-OCR.\n' "$PROD_PREFIX"
  elif [[ "$status" -ne 0 ]]; then
    printf '%s Could not read the saved OCR setting.\n' "$PROD_PREFIX" >&2
    return 1
  else
    # Use the application's parser instead of duplicating its JSON schema in
    # bash. up() builds this image exactly once before reading the preference.
    if ! parsed="$(printf '%s' "$config_raw" | docker run --rm --interactive \
      "$BACKEND_IMAGE" python -m app.settings.ocr_launcher)"; then
      printf '%s The saved OCR setting is invalid.\n' "$PROD_PREFIX" >&2
      return 1
    fi
    while IFS= read -r parsed_line; do
      parsed_lines+=("$parsed_line")
    done <<<"$parsed"
    [[ "${#parsed_lines[@]}" -eq 2 ]] || return 1
    provider="${parsed_lines[0]}"
    boot_preference="${parsed_lines[1]}"
  fi

  export MATH_READER_OCR_BOOT_PREFERENCE="$boot_preference"
  printf '%s OCR mode: %s\n' "$PROD_PREFIX" "$provider"
}

compose() {
  if [[ "${provider:-}" == "glmocr" ]]; then
    COMPOSE_PROFILES=glmocr docker compose --env-file /dev/null \
      -f "$COMPOSE_FILE" "$@"
  else
    docker compose --env-file /dev/null -f "$COMPOSE_FILE" "$@"
  fi
}

compose_all() {
  COMPOSE_PROFILES=glmocr docker compose --env-file /dev/null \
    -f "$COMPOSE_FILE" "$@"
}

build_backend_image() {
  printf '%s Building shared backend image.\n' "$PROD_PREFIX"
  compose_all build backend
}

build_supporting_images() {
  local -a services=(postgres frontend)
  if [[ "$provider" == "glmocr" ]]; then
    services+=(ocr)
  fi
  compose build "${services[@]}"
}

stop_host_worker() {
  [[ -f "$WORKER_PID_FILE" ]] || return 0

  local pid
  pid="$(<"$WORKER_PID_FILE")"
  if [[ "$pid" =~ ^[1-9][0-9]*$ ]] && kill -0 "$pid" 2>/dev/null; then
    printf '%s Stopping host Celery worker (PID %s).\n' "$PROD_PREFIX" "$pid"
    kill "$pid"
  fi
  rm -f -- "$WORKER_PID_FILE"
}

start_host_worker() {
  command -v uv >/dev/null 2>&1 || {
    printf '%s MinerU mode requires uv on the host.\n' "$PROD_PREFIX" >&2
    return 1
  }

  mkdir -p -- "$RUNTIME_DIR"
  printf '%s Starting host Celery worker.\n' "$PROD_PREFIX"
  (
    cd "$ROOT/backend"
    [[ ! -f .venv/bin/activate ]] || source .venv/bin/activate
    exec env \
      "DATABASE_URL=postgresql+asyncpg://${DB_USER}:${DB_PASSWORD}@localhost:5433/${DB_NAME}" \
      "SYNC_DATABASE_URL=postgresql+psycopg://${DB_USER}:${DB_PASSWORD}@localhost:5433/${DB_NAME}" \
      "REDIS_URL=redis://localhost:6380/0" \
      "CELERY_BROKER_URL=redis://localhost:6380/0" \
      "MATH_READER_OCR_BOOT_PREFERENCE=${boot_preference}" \
      "OCR_ENABLED=true" \
      "OCR_MANAGE_CONTAINER=false" \
      "STATEMENT_TASK_SOFT_TIME_LIMIT_SECONDS=18000" \
      "STATEMENT_TASK_TIME_LIMIT_SECONDS=18300" \
      "APP_EXTRACTION_CONCURRENCY=2" \
      "APP_EXTRACTION_DELAY_SECONDS=15" \
      "APP_EXTRACTION_DELAY_AFTER_REQUEST=5" \
      uv run celery -A app.celery_app worker \
        --loglevel=info --queues=math_reader.ocr --concurrency=1
  ) >"$WORKER_LOG_FILE" 2>&1 &
  printf '%s\n' "$!" >"$WORKER_PID_FILE"
  printf '%s Worker log: %s\n' "$PROD_PREFIX" "$WORKER_LOG_FILE"
}

up() {
  stop_host_worker
  build_backend_image
  load_ocr_preference

  if [[ "$provider" == "mineru" ]]; then
    compose_all stop worker ocr >/dev/null
  fi

  build_supporting_images
  compose up --no-build -d

  if [[ "$provider" == "mineru" ]]; then
    start_host_worker
  fi

  printf '%s Ready: http://localhost:%s (API: http://localhost:%s/docs)\n' \
    "$PROD_PREFIX" "$FRONTEND_PORT" "$BACKEND_PORT"
}

down() {
  stop_host_worker
  compose_all down
}

command_name="${1:-up}"
shift || true
configure_host_config
configure_host_huggingface_cache

case "$command_name" in
  up) up ;;
  down) down ;;
  restart) down; up ;;
  logs)
    [[ ! -f "$WORKER_LOG_FILE" ]] \
      || printf '%s Host worker log: %s\n' "$PROD_PREFIX" "$WORKER_LOG_FILE"
    compose_all logs -f "$@"
    ;;
  ps|status)
    compose_all ps "$@"
    if [[ -f "$WORKER_PID_FILE" ]]; then
      printf '%s Host worker PID: %s\n' "$PROD_PREFIX" "$(<"$WORKER_PID_FILE")"
    fi
    ;;
  *) compose_all "$command_name" "$@" ;;
esac
