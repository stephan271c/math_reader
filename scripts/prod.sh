#!/usr/bin/env bash
# Start the local production stack.
#
# Document orchestration runs in one Compose Celery worker for both OCR providers.
# Optional host-installed MinerU and TeX tools are reached through the narrow
# authenticated host-tool agent; the default GLM-OCR path is fully containerized.
#
# Usage: scripts/prod.sh {up|down|restart|logs|ps}
#
# Embedding runtime override:
#   MATH_READER_PYTORCH_VARIANT=auto|cpu|cu128|rocm72

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

COMPOSE_DIR="$ROOT/deploy/compose"
COMPOSE_FILE="$COMPOSE_DIR/prod.yaml"
readonly PRODUCTION_COMPOSE_PROJECT_NAME="math-reader-prod"
EMBEDDING_GPU_COMPOSE_FILE="$COMPOSE_DIR/embedding-nvidia.yaml"
EMBEDDING_ROCM_COMPOSE_FILE="$COMPOSE_DIR/embedding-rocm.yaml"
EMBEDDING_ROCM_SINGLE_GROUP_COMPOSE_FILE="$COMPOSE_DIR/embedding-rocm-single-group.yaml"
BACKEND_IMAGE="math-reader-backend:local"
RUNTIME_DIR="$ROOT/.runtime"
LEGACY_WORKER_PID_FILE="$RUNTIME_DIR/prod-worker.pid"
HOST_TOOL_AGENT="$ROOT/scripts/host_tool_agent.py"
HOST_TOOL_PROCESS_OWNERSHIP="$ROOT/scripts/host_tool_process_ownership.py"
HOST_TOOL_SPOOL_DIR="$RUNTIME_DIR/host-tool-jobs"
HOST_TOOL_AGENT_PID_FILE="$RUNTIME_DIR/host-tool-agent.pid"
HOST_TOOL_AGENT_LOG_FILE="$RUNTIME_DIR/host-tool-agent.log"
PROD_PREFIX="[prod]"

# These are ordinary process-environment overrides, not a required .env file.
export DB_NAME="${DB_NAME:-math_reader}"
export DB_USER="${DB_USER:-postgres}"
export DB_PASSWORD="${DB_PASSWORD:-postgres}"
export BACKEND_PORT="${BACKEND_PORT:-8000}"
export FRONTEND_PORT="${FRONTEND_PORT:-3000}"
export OCR_API_PORT="${OCR_API_PORT:-8080}"
export MATH_READER_OCR_BOOT_PREFERENCE='{"provider":"glmocr"}'
export MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE='{"device":"gpu"}'
export EMBEDDING_DEVICE="cpu"
export PYTORCH_VARIANT="cpu"
export MATH_READER_HOST_TOOL_BASE_URL=""
export MATH_READER_HOST_TOOL_TOKEN=""
export MATH_READER_HOST_TOOL_SPOOL_ROOT="/var/lib/math-reader-host-tools"
export MATH_READER_HOST_TOOL_SPOOL_DIR="$HOST_TOOL_SPOOL_DIR"

configure_embedding_runtime() {
  local requested="${MATH_READER_PYTORCH_VARIANT:-auto}"
  local platform architecture dri_device kfd_gid dri_gid
  local rocm_kfd_path="${MATH_READER_ROCM_KFD_PATH:-/dev/kfd}"
  local rocm_dri_path="${MATH_READER_ROCM_DRI_PATH:-/dev/dri}"

  platform="$(uname -s)"
  architecture="$(uname -m)"
  case "$requested" in
    auto)
      if [[ "$platform" == Linux* ]] \
        && command -v nvidia-smi >/dev/null 2>&1 \
        && nvidia-smi -L >/dev/null 2>&1; then
        embedding_profile="cu128"
      elif [[ "$platform" == Linux* && "$architecture" == "x86_64" \
        && -e "$rocm_kfd_path" && -d "$rocm_dri_path" ]]; then
        embedding_profile="rocm72"
      else
        embedding_profile="cpu"
      fi
      ;;
    cpu|cu128|rocm72)
      embedding_profile="$requested"
      ;;
    *)
      printf '%s MATH_READER_PYTORCH_VARIANT must be auto, cpu, cu128, or rocm72.\n' \
        "$PROD_PREFIX" >&2
      return 1
      ;;
  esac

  if [[ "$embedding_profile" != "cpu" && "$platform" != Linux* ]]; then
    printf '%s GPU embedding containers require Linux; using CPU.\n' \
      "$PROD_PREFIX" >&2
    embedding_profile="cpu"
  fi

  gpu_embedding_compose_file=""
  case "$embedding_profile" in
    cu128)
      if ! command -v nvidia-smi >/dev/null 2>&1 \
        || ! nvidia-smi -L >/dev/null 2>&1; then
        printf '%s NVIDIA CUDA was requested but no NVIDIA GPU is available; using CPU.\n' \
          "$PROD_PREFIX" >&2
        embedding_profile="cpu"
        gpu_embedding_device="cpu"
      else
        gpu_embedding_device="cuda"
        gpu_embedding_compose_file="$EMBEDDING_GPU_COMPOSE_FILE"
      fi
      ;;
    rocm72)
      if [[ "$architecture" != "x86_64" \
        || ! -e "$rocm_kfd_path" || ! -d "$rocm_dri_path" ]]; then
        printf '%s AMD ROCm was requested but /dev/kfd and /dev/dri are unavailable; using CPU.\n' \
          "$PROD_PREFIX" >&2
        embedding_profile="cpu"
        gpu_embedding_device="cpu"
      else
        gpu_embedding_device="cuda"
        dri_device=""
        for candidate in "$rocm_dri_path"/card* "$rocm_dri_path"/renderD*; do
          if [[ -e "$candidate" ]]; then
            dri_device="$candidate"
            break
          fi
        done
        [[ -n "$dri_device" ]] || {
          printf '%s AMD ROCm device nodes could not be resolved.\n' \
            "$PROD_PREFIX" >&2
          return 1
        }
        export MATH_READER_ROCM_KFD_PATH="$rocm_kfd_path"
        export MATH_READER_ROCM_DRI_PATH="$rocm_dri_path"
        if ! kfd_gid="$(stat -c '%g' "$rocm_kfd_path")" \
          || ! dri_gid="$(stat -c '%g' "$dri_device")" \
          || [[ ! "$kfd_gid" =~ ^[0-9]+$ || ! "$dri_gid" =~ ^[0-9]+$ ]]; then
          printf '%s AMD ROCm device groups could not be resolved.\n' \
            "$PROD_PREFIX" >&2
          return 1
        fi
        export MATH_READER_KFD_GID="$kfd_gid"
        export MATH_READER_DRI_GID="$dri_gid"
        if [[ "$dri_gid" == "$kfd_gid" ]]; then
          gpu_embedding_compose_file="$EMBEDDING_ROCM_SINGLE_GROUP_COMPOSE_FILE"
        else
          gpu_embedding_compose_file="$EMBEDDING_ROCM_COMPOSE_FILE"
        fi
      fi
      ;;
    cpu)
      gpu_embedding_device="cpu"
      ;;
  esac

  export PYTORCH_VARIANT="$embedding_profile"
}

resolve_path() {
  # Print a path canonicalized as far as the existing ancestor allows, without
  # creating anything. Lets resolve-only callers export a bind-mount path even
  # before `up` has created the directory.
  local target="$1" ancestor compiled
  ancestor="$target"
  compiled=""
  while [[ "$ancestor" != "/" && ! -d "$ancestor" ]]; do
    compiled="/$(basename -- "$ancestor")${compiled}"
    ancestor="$(dirname -- "$ancestor")"
  done
  ancestor="$(cd "$ancestor" 2>/dev/null && pwd -P)" || ancestor="$target"
  printf '%s%s' "$ancestor" "$compiled"
}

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
        printf '%s Unsupported platform for application preferences.\n' \
          "$PROD_PREFIX" >&2
        return 1
        ;;
    esac
  fi

  config_parent="$(resolve_path "$(dirname -- "$config_path")")"
  CONFIG_PATH="${config_parent}/$(basename -- "$config_path")"

  local config_basename host_uid host_gid host_username
  config_basename="$(basename -- "$CONFIG_PATH")"
  host_uid="$(id -u)"
  host_gid="$(id -g)"
  host_username="$(id -un)"
  export MATH_READER_CONFIG_DIR="$config_parent"
  export MATH_READER_CONFIG_BASENAME="$config_basename"
  export MATH_READER_HOST_UID="$host_uid"
  export MATH_READER_HOST_GID="$host_gid"
  export MATH_READER_HOST_USERNAME="$host_username"
}

ensure_host_config_dir() {
  # up-only: create the config directory the Compose file binds in. Doing it
  # here (not in configure_host_config) keeps down/logs/ps side-effect-free.
  [[ -d "$MATH_READER_CONFIG_DIR" ]] \
    || (umask 077 && mkdir -p -- "$MATH_READER_CONFIG_DIR")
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
  export MATH_READER_HF_CACHE_DIR="$cache_dir"
}

ensure_host_huggingface_cache() {
  # up-only: create the HF cache directory the Compose file binds in.
  local cache_dir
  cache_dir="$MATH_READER_HF_CACHE_DIR"
  [[ -d "$cache_dir" ]] || mkdir -p -- "$cache_dir"
  # Resolve to the real path now that it exists.
  cache_dir="$(cd "$cache_dir" && pwd -P)"
  export MATH_READER_HF_CACHE_DIR="$cache_dir"
}

ensure_host_tool_spool() {
  if [[ -L "$RUNTIME_DIR" || (-e "$RUNTIME_DIR" && ! -d "$RUNTIME_DIR") ]]; then
    printf '%s Runtime path must be a private directory owned by this installation.\n' \
      "$PROD_PREFIX" >&2
    return 1
  fi
  (umask 077 && mkdir -p -- "$RUNTIME_DIR")
  if [[ "$(cd "$RUNTIME_DIR" && pwd -P)" != "$RUNTIME_DIR" \
    || -L "$HOST_TOOL_SPOOL_DIR" \
    || (-e "$HOST_TOOL_SPOOL_DIR" && ! -d "$HOST_TOOL_SPOOL_DIR") ]]; then
    printf '%s Host-tool spool must be a private directory beneath .runtime.\n' \
      "$PROD_PREFIX" >&2
    return 1
  fi
  (umask 077 && mkdir -p -- "$HOST_TOOL_SPOOL_DIR")
  chmod 0700 "$HOST_TOOL_SPOOL_DIR"
  MATH_READER_HOST_TOOL_SPOOL_DIR="$(cd "$HOST_TOOL_SPOOL_DIR" && pwd -P)"
  export MATH_READER_HOST_TOOL_SPOOL_DIR
}

read_config() {
  [[ -e "$CONFIG_PATH" ]] || return 3
  [[ -f "$CONFIG_PATH" && -r "$CONFIG_PATH" ]] || return 13
  cat -- "$CONFIG_PATH"
}

load_preferences() {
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
    embedding_preference="gpu"
    embedding_boot_preference='{"device":"gpu"}'
    printf '%s No saved settings; using GLM-OCR and GPU embeddings.\n' \
      "$PROD_PREFIX"
  elif [[ "$status" -ne 0 ]]; then
    printf '%s Could not read the saved application settings.\n' "$PROD_PREFIX" >&2
    return 1
  else
    # Use the application's parser instead of duplicating its JSON schema in
    # bash. up() builds this image exactly once before reading the preference.
    if ! parsed="$(printf '%s' "$config_raw" | docker run --rm --interactive \
      "$BACKEND_IMAGE" python -m app.settings.application_preferences_launcher)"; then
      printf '%s The saved application settings are invalid.\n' "$PROD_PREFIX" >&2
      return 1
    fi
    while IFS= read -r parsed_line; do
      parsed_lines+=("$parsed_line")
    done <<<"$parsed"
    [[ "${#parsed_lines[@]}" -eq 4 ]] || return 1
    provider="${parsed_lines[0]}"
    boot_preference="${parsed_lines[1]}"
    embedding_preference="${parsed_lines[2]}"
    embedding_boot_preference="${parsed_lines[3]}"
  fi

  export MATH_READER_OCR_BOOT_PREFERENCE="$boot_preference"
  export MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE="$embedding_boot_preference"
  printf '%s OCR mode: %s\n' "$PROD_PREFIX" "$provider"
}

configure_host_tool_mineru_executable() {
  host_tool_mineru_executable=""
  [[ "$provider" == "mineru" ]] || return 0

  local configured_executable
  if ! configured_executable="$(printf '%s' "$boot_preference" \
    | docker run --rm --interactive "$BACKEND_IMAGE" python -c \
      'import json, sys; print(json.load(sys.stdin).get("mineru_executable") or "")')"; then
    printf '%s Could not resolve the validated MinerU startup policy.\n' \
      "$PROD_PREFIX" >&2
    return 1
  fi
  [[ -n "$configured_executable" ]] || return 0
  if [[ "$configured_executable" != /* \
    || ! -f "$configured_executable" || ! -x "$configured_executable" ]]; then
    printf '%s Configured MinerU executable is unavailable on the host; the optional agent will try PATH discovery.\n' \
      "$PROD_PREFIX" >&2
    return 0
  fi
  host_tool_mineru_executable="$configured_executable"
}

apply_embedding_preference() {
  embedding_compose_file=""
  case "$embedding_preference" in
    cpu)
      embedding_device="cpu"
      ;;
    gpu)
      embedding_device="$gpu_embedding_device"
      if [[ "$embedding_device" == "cuda" ]]; then
        embedding_compose_file="$gpu_embedding_compose_file"
      else
        printf '%s GPU embeddings are configured, but no supported GPU is available; using CPU.\n' \
          "$PROD_PREFIX" >&2
      fi
      ;;
    *)
      printf '%s The saved vector-embedding setting is invalid.\n' \
        "$PROD_PREFIX" >&2
      return 1
      ;;
  esac

  export EMBEDDING_DEVICE="$embedding_device"
  printf '%s Vector embedding runtime: %s (mode: %s, device: %s).\n' \
    "$PROD_PREFIX" "$embedding_profile" "$embedding_preference" \
    "$embedding_device"
}

compose() {
  local -a compose_files=(-f "$COMPOSE_FILE")
  if [[ -n "${embedding_compose_file:-}" ]]; then
    compose_files+=(-f "$embedding_compose_file")
  fi
  if [[ "${provider:-}" == "glmocr" ]]; then
    COMPOSE_PROFILES=glmocr docker compose --env-file /dev/null \
      --project-name "$PRODUCTION_COMPOSE_PROJECT_NAME" \
      --project-directory "$ROOT" \
      "${compose_files[@]}" "$@"
  else
    # Explicitly clear the profile: a user-exported COMPOSE_PROFILES=glmocr
    # would otherwise pull the GPU OCR service into MinerU mode.
    COMPOSE_PROFILES='' docker compose --env-file /dev/null \
      --project-name "$PRODUCTION_COMPOSE_PROJECT_NAME" \
      --project-directory "$ROOT" \
      "${compose_files[@]}" "$@"
  fi
}

compose_all() {
  COMPOSE_PROFILES=glmocr docker compose --env-file /dev/null \
    --project-name "$PRODUCTION_COMPOSE_PROJECT_NAME" \
    --project-directory "$ROOT" \
    -f "$COMPOSE_FILE" "$@"
}

remove_obsolete_worker_container() {
  # Compose cannot address a service after it has been removed from the model.
  # Select only the old document worker owned by this fixed production project.
  local container_id discovered_containers
  local -a worker_containers=()
  if ! discovered_containers="$(
    docker container ls --all --quiet \
      --filter "label=com.docker.compose.project=$PRODUCTION_COMPOSE_PROJECT_NAME" \
      --filter label=com.docker.compose.service=worker
  )"; then
    printf '%s Could not discover obsolete Compose worker containers.\n' \
      "$PROD_PREFIX" >&2
    return 1
  fi
  while IFS= read -r container_id; do
    [[ "$container_id" =~ ^[0-9a-f]{12}$ ]] \
      && worker_containers+=("$container_id")
  done <<<"$discovered_containers"
  [[ "${#worker_containers[@]}" -eq 0 ]] \
    || docker container rm --force -- "${worker_containers[@]}" >/dev/null
}

build_backend_image() {
  printf '%s Building API, document-worker, and external-source worker images.\n' \
    "$PROD_PREFIX"
  compose_all build backend external-source-worker
}

build_supporting_images() {
  local -a services=(postgres frontend)
  if [[ "$provider" == "glmocr" ]]; then
    services+=(ocr)
  fi
  compose build "${services[@]}"
}

transition_legacy_host_worker() {
  # TODO 1995 migration fence: this PID record belonged to the former host
  # math_reader.ocr consumer. Never overlap it with the Compose worker.
  [[ -f "$LEGACY_WORKER_PID_FILE" ]] || return 0

  local status
  local timeout_deciseconds="${MATH_READER_LEGACY_WORKER_STOP_TIMEOUT_DECISECONDS:-300}"
  [[ "$timeout_deciseconds" =~ ^[1-9][0-9]*$ ]] || {
    printf '%s Legacy worker stop timeout must be a positive integer.\n' \
      "$PROD_PREFIX" >&2
    return 1
  }

  printf '%s Waiting for the owned legacy host Celery worker to stop.\n' \
    "$PROD_PREFIX"
  if python3 "$HOST_TOOL_PROCESS_OWNERSHIP" stop-legacy \
    "$LEGACY_WORKER_PID_FILE" --backend "$ROOT/backend" \
    --timeout "$(awk "BEGIN { print $timeout_deciseconds / 10 }")"; then
    rm -f -- "$LEGACY_WORKER_PID_FILE"
    return 0
  else
    status=$?
  fi
  if [[ "$status" -eq 3 ]]; then
    rm -f -- "$LEGACY_WORKER_PID_FILE"
    return 0
  fi
  if [[ "$status" -eq 5 ]]; then
    printf '%s Legacy host worker is still running; startup aborted. PID record retained at %s.\n' \
      "$PROD_PREFIX" "$LEGACY_WORKER_PID_FILE" >&2
    return 1
  fi
  printf '%s Legacy worker ownership is ambiguous; startup aborted. PID record retained at %s.\n' \
    "$PROD_PREFIX" "$LEGACY_WORKER_PID_FILE" >&2
  return 1
}

stop_host_tool_agent() {
  [[ -f "$HOST_TOOL_AGENT_PID_FILE" ]] || return 0

  local status
  if python3 "$HOST_TOOL_PROCESS_OWNERSHIP" stop-agent \
    "$HOST_TOOL_AGENT_PID_FILE" --script "$HOST_TOOL_AGENT" \
    --checkout "$ROOT" --timeout 5; then
    rm -f -- "$HOST_TOOL_AGENT_PID_FILE"
    return 0
  else
    status=$?
  fi
  if [[ "$status" -eq 3 ]]; then
    rm -f -- "$HOST_TOOL_AGENT_PID_FILE"
    return 0
  fi
  if [[ "$status" -eq 5 ]]; then
    printf '%s Optional host-tool agent is still running; ownership record retained at %s.\n' \
      "$PROD_PREFIX" "$HOST_TOOL_AGENT_PID_FILE" >&2
    return 1
  fi
  printf '%s Optional host-tool agent ownership does not match; no signal was sent. Record retained at %s.\n' \
    "$PROD_PREFIX" "$HOST_TOOL_AGENT_PID_FILE" >&2
  return 1
}

host_tools_requested() {
  [[ "$provider" == "mineru" ]] \
    || command -v pdflatex >/dev/null 2>&1 \
    || command -v lualatex >/dev/null 2>&1
}

wait_for_host_tool_agent() {
  # The capability token stays in the environment: never place it in argv or
  # readiness diagnostics. Accept only the shared wire-contract health response.
  PYTHONPATH="$ROOT/backend" python3 -S -c '
import json
import os
import time
import urllib.request

from host_tool_wire import AUTH_HEADER, HEALTH_PATH, PROTOCOL_VERSION

try:
    timeout = float(os.environ.get("MATH_READER_HOST_TOOL_READY_TIMEOUT_SECONDS", "5"))
except ValueError:
    raise SystemExit(1)
if not 0 < timeout <= 30:
    raise SystemExit(1)
deadline = time.monotonic() + timeout
request = urllib.request.Request(
    f"http://127.0.0.1:8765{HEALTH_PATH}",
    headers={AUTH_HEADER: "Bearer " + os.environ["MATH_READER_HOST_TOOL_TOKEN"]},
)
while True:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SystemExit(1)
    try:
        with urllib.request.urlopen(request, timeout=min(0.25, remaining)) as response:
            payload = response.read(4097)
            if (
                response.status == 200
                and len(payload) <= 4096
                and json.loads(payload)
                == {"protocol_version": PROTOCOL_VERSION, "status": "ok"}
            ):
                raise SystemExit(0)
    except (OSError, TimeoutError, ValueError, json.JSONDecodeError):
        pass
    time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
'
}

start_optional_host_tool_agent() {
  export MATH_READER_HOST_TOOL_BASE_URL=""
  export MATH_READER_HOST_TOOL_TOKEN=""
  host_tools_requested || return 0

  if [[ ! -f "$HOST_TOOL_AGENT" ]] || ! command -v python3 >/dev/null 2>&1; then
    printf '%s Optional host-tool agent is unavailable; continuing without MinerU/TeX execution.\n' \
      "$PROD_PREFIX" >&2
    return 0
  fi

  if ! stop_host_tool_agent; then
    printf '%s Continuing without optional host tools.\n' "$PROD_PREFIX" >&2
    MATH_READER_HOST_TOOL_TOKEN=""
    return 0
  fi
  # A new capability is issued for each supported startup and is shared only
  # with the agent process and the document-worker container.
  MATH_READER_HOST_TOOL_TOKEN="$(od -An -N32 -tx1 /dev/urandom | tr -d ' \n')"
  export MATH_READER_HOST_TOOL_TOKEN
  [[ "${#MATH_READER_HOST_TOOL_TOKEN}" -eq 64 ]] || {
    printf '%s Could not generate the optional host-tool capability; continuing without it.\n' \
      "$PROD_PREFIX" >&2
    MATH_READER_HOST_TOOL_TOKEN=""
    return 0
  }

  env \
    MATH_READER_HOST_TOOL_BIND=0.0.0.0 \
    MATH_READER_HOST_TOOL_PORT=8765 \
    MATH_READER_HOST_TOOL_TOKEN="$MATH_READER_HOST_TOOL_TOKEN" \
    MATH_READER_HOST_TOOL_SPOOL_ROOT="$HOST_TOOL_SPOOL_DIR" \
    MATH_READER_HOST_TOOL_MINERU_EXECUTABLE="$host_tool_mineru_executable" \
    python3 "$HOST_TOOL_AGENT" >"$HOST_TOOL_AGENT_LOG_FILE" 2>&1 &
  local agent_pid=$!
  if ! python3 "$HOST_TOOL_PROCESS_OWNERSHIP" write-agent \
    "$HOST_TOOL_AGENT_PID_FILE" --pid "$agent_pid" \
    --script "$HOST_TOOL_AGENT" --checkout "$ROOT"; then
    printf '%s Optional host-tool agent identity could not be recorded; continuing without it.\n' \
      "$PROD_PREFIX" >&2
    if ! python3 "$HOST_TOOL_PROCESS_OWNERSHIP" stop-launched-agent \
      "$HOST_TOOL_AGENT_PID_FILE" --pid "$agent_pid" \
      --script "$HOST_TOOL_AGENT" --checkout "$ROOT" --timeout 5; then
      printf '%s Optional host-tool agent cleanup could not prove process ownership; inspect PID %s.\n' \
        "$PROD_PREFIX" "$agent_pid" >&2
    fi
    MATH_READER_HOST_TOOL_TOKEN=""
    return 0
  fi
  if ! wait_for_host_tool_agent; then
    printf '%s Optional host-tool agent failed its readiness check; continuing without MinerU/TeX execution. See %s.\n' \
      "$PROD_PREFIX" "$HOST_TOOL_AGENT_LOG_FILE" >&2
    stop_host_tool_agent || true
    MATH_READER_HOST_TOOL_TOKEN=""
    return 0
  fi
  # Readiness may span an interpreter-wrapper exec. Refresh the immutable
  # identity only after the serving process has reached its final command.
  if ! python3 "$HOST_TOOL_PROCESS_OWNERSHIP" write-agent \
    "$HOST_TOOL_AGENT_PID_FILE" --pid "$agent_pid" \
    --script "$HOST_TOOL_AGENT" --checkout "$ROOT"; then
    printf '%s Optional host-tool agent final identity could not be recorded; continuing without it.\n' \
      "$PROD_PREFIX" >&2
    stop_host_tool_agent || true
    MATH_READER_HOST_TOOL_TOKEN=""
    return 0
  fi
  export MATH_READER_HOST_TOOL_BASE_URL="http://host.docker.internal:8765"
  printf '%s Optional host-tool agent log: %s\n' \
    "$PROD_PREFIX" "$HOST_TOOL_AGENT_LOG_FILE"
}

up() {
  configure_embedding_runtime
  build_backend_image
  load_preferences
  configure_host_tool_mineru_executable
  apply_embedding_preference

  ensure_host_config_dir
  ensure_host_huggingface_cache
  ensure_host_tool_spool
  transition_legacy_host_worker

  remove_obsolete_worker_container
  if [[ "$provider" == "mineru" ]]; then
    compose_all stop ocr >/dev/null
  fi

  build_supporting_images
  start_optional_host_tool_agent
  local compose_status
  if compose up --no-build -d; then
    compose_status=0
  else
    compose_status=$?
    stop_host_tool_agent || true
    return "$compose_status"
  fi

  printf '%s Started: http://localhost:%s (API: http://localhost:%s/docs). Services may still be initializing; GLM-OCR can continue warming in the background. Use scripts/prod.sh status or scripts/prod.sh logs if needed.\n' \
    "$PROD_PREFIX" "$FRONTEND_PORT" "$BACKEND_PORT"
}

down() {
  remove_obsolete_worker_container
  compose_all down
  stop_host_tool_agent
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
    [[ ! -f "$HOST_TOOL_AGENT_PID_FILE" ]] \
      || printf '%s Optional host-tool agent log: %s\n' \
        "$PROD_PREFIX" "$HOST_TOOL_AGENT_LOG_FILE"
    compose_all logs -f "$@"
    ;;
  ps|status)
    compose_all ps "$@"
    if [[ -f "$HOST_TOOL_AGENT_PID_FILE" ]]; then
      if agent_pid="$(python3 "$HOST_TOOL_PROCESS_OWNERSHIP" show-agent-pid \
        "$HOST_TOOL_AGENT_PID_FILE")"; then
        printf '%s Optional host-tool agent PID: %s\n' \
          "$PROD_PREFIX" "$agent_pid"
      else
        printf '%s Optional host-tool agent ownership record is invalid: %s\n' \
          "$PROD_PREFIX" "$HOST_TOOL_AGENT_PID_FILE" >&2
      fi
    fi
    ;;
  *) compose_all "$command_name" "$@" ;;
esac
