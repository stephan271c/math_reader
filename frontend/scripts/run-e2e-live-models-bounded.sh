#!/usr/bin/env bash
set -euo pipefail

if [ "${MATH_READER_RUN_LIVE_MODEL_E2E:-}" != "1" ]; then
  echo "Refusing live provider tests without MATH_READER_RUN_LIVE_MODEL_E2E=1." >&2
  echo "An ordinary request to run tests does not authorize this cost-incurring lane." >&2
  exit 2
fi

if [ -n "${CI:-}" ] || [ -n "${GITHUB_ACTIONS:-}" ]; then
  echo "The live-model lane is user-invoked only and refuses CI or GitHub Actions." >&2
  exit 2
fi

for required_command in curl docker pnpm timeout uv; do
  if ! command -v "$required_command" >/dev/null 2>&1; then
    echo "Missing required live-model test command: $required_command" >&2
    exit 2
  fi
done

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
frontend_root="$repository_root/frontend"
backend_root="$repository_root/backend"
runtime_root="$repository_root/.runtime"
mkdir -p "$runtime_root"
runner_runtime="$(mktemp -d "$runtime_root/live-model-e2e.XXXXXX")"
launcher_output="$runner_runtime/launcher.log"
export LIVE_MODEL_PROJECT_MANIFEST="$runner_runtime/projects.txt"
: >"$LIVE_MODEL_PROJECT_MANIFEST"
stack_pid=""
cleaned_up=0

redact_log() {
  local source_log="$1"
  local destination_log="$2"
  sed -E \
    -e 's/(['\''"]authorization['\''"][[:space:]]*:[[:space:]]*['\''"])[^'\''"]*(['\''"])/\1[REDACTED]\2/Ig' \
    -e 's/("authorization"[[:space:]]*:[[:space:]]*")[^"]*/\1[REDACTED]/Ig' \
    -e 's/([Aa]uthorization[[:space:]]*[:=][[:space:]]*['\''"]?(Bearer|Basic)?[[:space:]]*)[^'\''",}[:space:]]+/\1[REDACTED]/g' \
    -e 's/((Bearer|Basic)[[:space:]]+)[A-Za-z0-9._~+\/=:-]+/\1[REDACTED]/g' \
    -e 's/(['\''"](api[_-]?key|access[_-]?token|token|secret|password|credential)['\''"][[:space:]]*:[[:space:]]*['\''"])[^'\''"]*(['\''"])/\1[REDACTED]\3/Ig' \
    -e 's/("(api[_-]?key|access[_-]?token|token|secret|password|credential)"[[:space:]]*:[[:space:]]*")[^"]*/\1[REDACTED]/Ig' \
    -e 's/((api[_-]?key|access[_-]?token|token|secret|password|credential)[[:space:]]*[=:][[:space:]]*['\''"]?)[^'\''",}[:space:]]+/\1[REDACTED]/Ig' \
    -e 's#(([a-zA-Z][a-zA-Z0-9+.-]*://)[^:/[:space:]]+:)[^@/[:space:]]+@#\1[REDACTED]@#g' \
    -e 's/([?&](api_key|access_token|token|key)=)[^&[:space:]]+/\1[REDACTED]/Ig' \
    "$source_log" > "$destination_log"
}

project_chat_diagnostics() {
  local destination_log="$1"
  shift
  local source_log=""
  : >"$destination_log"
  for source_log in "$@"; do
    if [ ! -f "$source_log" ]; then
      continue
    fi
    sed -n -E \
      '/diagnostic=.*"event":"chat\.(provider_retry|stream)"/ { s/^.*diagnostic=//; p; }' \
      "$source_log" >>"$destination_log"
  done
}

verify_redaction() {
  local fixture_input="$runner_runtime/redaction-fixture.input"
  local fixture_output="$runner_runtime/redaction-fixture.output"
  local diagnostic_input="$runner_runtime/diagnostic-fixture.input"
  local diagnostic_projection="$runner_runtime/diagnostic-fixture.projection"
  local leaked_secret=""
  cat >"$fixture_input" <<'EOF'
{'Authorization': 'Bearer sk-python-repr'}
{'api_key': 'sk-python-key'}
Authorization = Bearer sk-spaced-header
proxy diagnostic: Basic dXNlcjpwYXNz
DATABASE_URL=postgresql://user:db-uri-password@localhost/db
https://example.test/path?token=query-secret
EOF
  redact_log "$fixture_input" "$fixture_output"
  for leaked_secret in \
    sk-python-repr \
    sk-python-key \
    sk-spaced-header \
    dXNlcjpwYXNz \
    db-uri-password \
    query-secret; do
    if grep -Fq "$leaked_secret" "$fixture_output"; then
      echo "The live-model log redaction self-check failed closed." >&2
      exit 2
    fi
  done

  cat >"$diagnostic_input" <<'EOF'
backend diagnostic={"correlation":{"thread_id":"test-thread"},"event":"chat.provider_retry","outcome":"transient_same_route"}
backend diagnostic={"correlation":{"thread_id":"test-thread"},"event":"chat.provider_retry","outcome":"protocol_correction"}
backend diagnostic={"correlation":{"thread_id":"test-thread"},"error_type":"ProviderFailure","event":"chat.stream","outcome":"failed"}
Provider failed with raw-exception-sentinel prompt-sentinel credential-sentinel
EOF
  project_chat_diagnostics "$diagnostic_projection" "$diagnostic_input"
  if ! sed -n '1p' "$diagnostic_projection" | grep -Fq '"outcome":"transient_same_route"' || \
    ! sed -n '2p' "$diagnostic_projection" | grep -Fq '"outcome":"protocol_correction"' || \
    ! sed -n '3p' "$diagnostic_projection" | grep -Fq '"outcome":"failed"'; then
    echo "The live-model diagnostic projection self-check failed closed." >&2
    exit 2
  fi
  for leaked_secret in \
    raw-exception-sentinel \
    prompt-sentinel \
    credential-sentinel; do
    if grep -Fq "$leaked_secret" "$diagnostic_projection"; then
      echo "The live-model diagnostic projection leaked untrusted content." >&2
      exit 2
    fi
  done
}

sanitize_logs() {
  local destination="$frontend_root/test-results-live-models/server-logs"
  local diagnostic_projection="$runner_runtime/chat-diagnostics.raw"
  local log_directory=""
  mkdir -p "$destination"
  log_directory="$(sed -n 's/^\[dev\] Logs: //p' "$launcher_output" | tail -n 1)"
  if [ -z "$log_directory" ] || [ ! -d "$log_directory" ]; then
    project_chat_diagnostics "$diagnostic_projection" "$launcher_output"
    redact_log "$diagnostic_projection" "$destination/chat-diagnostics.log"
    return
  fi
  project_chat_diagnostics "$diagnostic_projection" "$log_directory"/*.log
  redact_log "$diagnostic_projection" "$destination/chat-diagnostics.log"
}

cleanup() {
  local exit_status=$?
  if [ "$cleaned_up" -eq 1 ]; then
    return
  fi
  cleaned_up=1
  # The API owns stream cancellation, document ownership, and checkpoint
  # deletion. Clean projects before stopping that API, including on test failure.
  if [ -s "$LIVE_MODEL_PROJECT_MANIFEST" ]; then
    if ! (
      cd "$backend_root"
      source .venv/bin/activate
      timeout --kill-after=10s 390s uv run python -m tests.e2e.live_model_cleanup \
        --manifest "$LIVE_MODEL_PROJECT_MANIFEST" --api-origin "$api_origin"
    ); then
      echo "Live-project cleanup failed. Retained manifest: $LIVE_MODEL_PROJECT_MANIFEST" >&2
      if [ "$exit_status" -eq 0 ]; then exit_status=1; fi
    fi
  fi
  if [ -n "$stack_pid" ] && kill -0 "$stack_pid" 2>/dev/null; then
    kill -TERM "$stack_pid" 2>/dev/null || true
    local deadline=$((SECONDS + 45))
    while kill -0 "$stack_pid" 2>/dev/null && [ "$SECONDS" -lt "$deadline" ]; do
      sleep 1
    done
    if kill -0 "$stack_pid" 2>/dev/null; then
      kill -KILL "$stack_pid" 2>/dev/null || true
    fi
    wait "$stack_pid" 2>/dev/null || true
  fi
  if [ ! -s "$LIVE_MODEL_PROJECT_MANIFEST" ]; then
    rm -rf "$runner_runtime"
  else
    # Retain only ownership metadata, not raw launcher/provider logs.
    find "$runner_runtime" -type f ! -name projects.txt -delete
  fi
  return "$exit_status"
}
on_signal() {
  sanitize_logs
  exit 130
}
trap cleanup EXIT
trap on_signal INT TERM HUP

verify_redaction

app_origin="${PLAYWRIGHT_BASE_URL:-http://127.0.0.1:3102}"
api_origin="${PLAYWRIGHT_API_ORIGIN:-http://127.0.0.1:8102}"
app_port="${app_origin##*:}"
api_port="${api_origin##*:}"

# Match the normal development launcher's host-side service coordinates so the
# preflight and post-run checkpoint verifier inspect the stack this wrapper owns.
export DATABASE_URL="postgresql+asyncpg://postgres:postgres@localhost:5433/math_reader"
export SYNC_DATABASE_URL="postgresql+psycopg://postgres:postgres@localhost:5433/math_reader"
export REDIS_URL="redis://localhost:6380/0"
export CELERY_BROKER_URL="redis://localhost:6380/0"

if [[ ! "$app_port" =~ ^[0-9]+$ ]] || [[ ! "$api_port" =~ ^[0-9]+$ ]]; then
  echo "PLAYWRIGHT_BASE_URL and PLAYWRIGHT_API_ORIGIN must use explicit numeric ports." >&2
  exit 2
fi

set +e
compose_running="$(
  docker compose \
    --project-directory "$repository_root" \
    --file "$repository_root/compose.yaml" \
    --profile '*' \
    ps --status running --quiet
)"
compose_status=$?
set -e
if [ "$compose_status" -ne 0 ]; then
  echo "Could not inspect the repository Docker Compose project; refusing live-model startup." >&2
  exit 2
fi
if [ -n "$compose_running" ]; then
  echo "The repository Docker Compose project already has running services." >&2
  echo "Stop that ambient stack before starting the test-owned live-model scenario lane." >&2
  exit 2
fi

if curl --fail --silent --show-error --max-time 1 "$app_origin" >/dev/null 2>&1 ||
  curl --fail --silent --show-error --max-time 1 "$api_origin/health" >/dev/null 2>&1; then
  echo "The dedicated live-model ports are already in use; refusing ambient server reuse." >&2
  exit 2
fi

echo "Starting the real Math Reader stack for the explicitly requested live-model scenario lane." >&2
echo "Live-model scenarios (four sequential, no whole-scenario retries; provider cost may apply):" >&2
echo "  1. zai/glm-5.3 — Search both nLab and the Stacks Project for information about category theory." >&2
echo "  2. zai/glm-5.3 — Find \"Synthetic Lantern Graph Notes\" on arXiv and read the paper to determine whether it mentions machine translation." >&2
echo "  3. openrouter/nvidia/nemotron-3-ultra-550b-a55b:free — Search both nLab and the Stacks Project for information about category theory." >&2
echo "  4. openrouter/nvidia/nemotron-3-ultra-550b-a55b:free — Find \"Synthetic Lantern Graph Notes\" on arXiv and read the paper to determine whether it mentions machine translation." >&2
(
  cd "$repository_root"
  export BACKEND_PORT="$api_port"
  export FRONTEND_HOST="127.0.0.1"
  export FRONTEND_PORT="$app_port"
  export NEXT_PUBLIC_API_URL="$api_origin"
  export MATH_READER_INTERNAL_API_URL="$api_origin"
  export NEXT_PUBLIC_LIVE_MODEL_E2E="1"
  exec bash scripts/dev.sh --no-reload
) >"$launcher_output" 2>&1 &
stack_pid=$!

startup_deadline=$((SECONDS + 600))
until curl --fail --silent --show-error --max-time 2 "$api_origin/health" >/dev/null 2>&1 &&
  curl --fail --silent --show-error --max-time 2 "$app_origin" >/dev/null 2>&1; do
  if ! kill -0 "$stack_pid" 2>/dev/null; then
    echo "The real Math Reader stack exited during live-model startup." >&2
    sanitize_logs
    exit 2
  fi
  if [ "$SECONDS" -ge "$startup_deadline" ]; then
    echo "The real Math Reader stack was not ready within 600 seconds." >&2
    sanitize_logs
    exit 2
  fi
  sleep 2
done

set +e
(
  cd "$backend_root"
  source .venv/bin/activate
  timeout --preserve-status --kill-after=30s 300s \
    uv run python -m tests.e2e.live_model_evidence preflight --api-origin "$api_origin"
)
preflight_status=$?
set -e
if [ "$preflight_status" -ne 0 ]; then
  sanitize_logs
  exit "$preflight_status"
fi

export PLAYWRIGHT_BASE_URL="$app_origin"
export PLAYWRIGHT_API_ORIGIN="$api_origin"
export TEST_TIMEOUT_SECONDS="3900s"
export TEST_KILL_AFTER="60s"
export TEST_NODE_HEAP_MAX_MB="1536"
export TEST_PLAYWRIGHT_CONFIG="playwright.live-models.config.ts"
export TEST_PLAYWRIGHT_PROJECTS="chromium"
export PLAYWRIGHT_ARTIFACT_SUFFIX="live-models"

set +e
(
  cd "$frontend_root"
  bash scripts/run-e2e-file-bounded.sh tests/live-model-tools.spec.ts
)
test_status=$?
set -e

if [ "$test_status" -ne 0 ]; then
  sanitize_logs
fi
exit "$test_status"
