#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIDS=()

BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"
FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
NEXT_PUBLIC_API_URL="${NEXT_PUBLIC_API_URL:-http://localhost:${BACKEND_PORT}}"

log() {
  printf '[dev] %s\n' "$*"
}

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf '[dev] Missing required command: %s\n' "$1" >&2
    exit 1
  fi
}

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM

  if ((${#PIDS[@]})); then
    log "Stopping frontend/backend processes..."
    kill "${PIDS[@]}" >/dev/null 2>&1 || true
    wait "${PIDS[@]}" 2>/dev/null || true
  fi

  if [[ "${DEV_KEEP_COMPOSE:-0}" == "1" ]]; then
    log "Leaving Docker Compose services running because DEV_KEEP_COMPOSE=1."
  else
    log "Stopping Docker Compose services..."
    (cd "$ROOT" && docker compose down)
  fi

  exit "$exit_code"
}

wait_for_postgres() {
  log "Waiting for Postgres..."
  until (cd "$ROOT" && docker compose exec -T postgres pg_isready -U postgres -d math_reader >/dev/null 2>&1); do
    sleep 1
  done
}

wait_for_redis() {
  log "Waiting for Redis..."
  until [[ "$(cd "$ROOT" && docker compose exec -T redis redis-cli ping 2>/dev/null || true)" == "PONG" ]]; do
    sleep 1
  done
}

run_migrations() {
  log "Applying backend migrations..."
  (
    cd "$ROOT/backend"
    if [[ -f .venv/bin/activate ]]; then
      # shellcheck disable=SC1091
      source .venv/bin/activate
    else
      log "backend/.venv was not found; uv will use its configured environment."
    fi

    uv run alembic upgrade head
  )
}

wait_for_backend() {
  local timeout_seconds="${BACKEND_STARTUP_TIMEOUT_SECONDS:-360}"
  local deadline=$((SECONDS + timeout_seconds))

  log "Waiting for backend on http://127.0.0.1:${BACKEND_PORT}..."
  until curl -fsS "http://127.0.0.1:${BACKEND_PORT}/docs" >/dev/null 2>&1; do
    if ((SECONDS >= deadline)); then
      log "Backend did not become ready within ${timeout_seconds}s."
      return 1
    fi
    sleep 2
  done
}

wait_for_frontend() {
  local timeout_seconds="${FRONTEND_STARTUP_TIMEOUT_SECONDS:-180}"
  local deadline=$((SECONDS + timeout_seconds))

  log "Waiting for frontend on http://${FRONTEND_HOST}:${FRONTEND_PORT}..."
  until curl -fsS "http://${FRONTEND_HOST}:${FRONTEND_PORT}" >/dev/null 2>&1; do
    if ((SECONDS >= deadline)); then
      log "Frontend did not become ready within ${timeout_seconds}s."
      return 1
    fi
    sleep 2
  done
}

start_backend() {
  (
    cd "$ROOT/backend"
    if [[ -f .venv/bin/activate ]]; then
      # shellcheck disable=SC1091
      source .venv/bin/activate
    else
      log "backend/.venv was not found; uv will use its configured environment."
    fi

    export OCR_MANAGE_CONTAINER="${OCR_MANAGE_CONTAINER:-false}"
    uv run uvicorn app.main:app --reload --port "$BACKEND_PORT"
  ) &
  PIDS+=("$!")
}

start_frontend() {
  (
    cd "$ROOT/frontend"
    export NEXT_PUBLIC_API_URL
    pnpm dev -H "$FRONTEND_HOST" -p "$FRONTEND_PORT"
  ) &
  PIDS+=("$!")
}

start_celery_worker() {
  log "Starting Celery worker..."
  (cd "$ROOT" && docker compose up -d --no-deps celery_worker)
}

stop_celery_worker() {
  log "Ensuring Celery worker is stopped before migrations..."
  (cd "$ROOT" && docker compose stop celery_worker >/dev/null 2>&1 || true)
}

main() {
  require_command docker
  require_command pnpm
  require_command uv
  require_command curl

  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  # Stop stale workers before infra startup so they cannot process jobs before migrations.
  stop_celery_worker
  log "Starting Docker Compose infrastructure services..."
  (cd "$ROOT" && docker compose up -d postgres redis ocr)

  wait_for_postgres
  wait_for_redis
  run_migrations
  start_celery_worker

  log "Starting backend on port ${BACKEND_PORT}..."
  start_backend

  log "Starting frontend on port ${FRONTEND_PORT}..."
  start_frontend

  wait_for_backend
  wait_for_frontend

  log "Ready: frontend http://${FRONTEND_HOST}:${FRONTEND_PORT}, backend http://127.0.0.1:${BACKEND_PORT}."
  log "Press Ctrl+C to stop. Set DEV_KEEP_COMPOSE=1 to leave Compose services running."
  wait -n "${PIDS[@]}"
}

main "$@"
