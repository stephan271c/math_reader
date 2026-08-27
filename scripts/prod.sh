#!/usr/bin/env bash
# Start the local production stack.
#
# Document orchestration runs in one host Celery worker for both OCR providers.
# GLM-OCR remains a Docker HTTP service; MinerU is expected on the host and is
# invoked by the worker once per PDF.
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
WORKER_PID_FILE="$RUNTIME_DIR/prod-worker.pid"
WORKER_LOG_FILE="$RUNTIME_DIR/prod-worker.log"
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
  printf '%s Building API and external-source worker images.\n' "$PROD_PREFIX"
  compose_all build backend external-source-worker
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
    # Tolerate a race where the worker exits between kill -0 and kill; without
    # `|| true`, set -e would abort down() before it reaches compose down.
    kill "$pid" 2>/dev/null || true
  fi
  rm -f -- "$WORKER_PID_FILE"
}

start_host_worker() {
  mkdir -p -- "$RUNTIME_DIR"
  printf '%s Starting host Celery worker.\n' "$PROD_PREFIX"
  (
    cd "$ROOT/backend"
    # shellcheck disable=SC1091 # only present on hosts that use MinerU
    [[ ! -f .venv/bin/activate ]] || source .venv/bin/activate
    exec env \
      "DATABASE_URL=postgresql+asyncpg://${DB_USER}:${DB_PASSWORD}@localhost:5433/${DB_NAME}" \
      "SYNC_DATABASE_URL=postgresql+psycopg://${DB_USER}:${DB_PASSWORD}@localhost:5433/${DB_NAME}" \
      "REDIS_URL=redis://localhost:6380/0" \
      "CELERY_BROKER_URL=redis://localhost:6380/0" \
      "MATH_READER_OCR_BOOT_PREFERENCE=${boot_preference}" \
      "MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE=${embedding_boot_preference}" \
      "EMBEDDING_DEVICE=${embedding_device}" \
      "OCR_ENABLED=true" \
      "OCR_MANAGE_CONTAINER=false" \
      "OCR_API_HOST=127.0.0.1" \
      "OCR_API_PORT=${OCR_API_PORT}" \
      "STATEMENT_TASK_SOFT_TIME_LIMIT_SECONDS=18000" \
      "STATEMENT_TASK_TIME_LIMIT_SECONDS=18300" \
      "APP_EXTRACTION_CONCURRENCY=2" \
      "APP_EXTRACTION_DELAY_SECONDS=15" \
      "APP_EXTRACTION_DELAY_AFTER_REQUEST=5" \
      uv run --extra "$PYTORCH_VARIANT" celery -A app.celery_app worker \
        --loglevel=info --queues=math_reader.ocr --concurrency=1
  ) >"$WORKER_LOG_FILE" 2>&1 &
  local worker_pid=$!
  printf '%s\n' "$worker_pid" >"$WORKER_PID_FILE"

  # Forking proves the process started, not that it stayed up. Give Celery a
  # brief window to crash on a missing dependency or bad config and surface it
  # here rather than printing "Started" over a dead worker.
  sleep 0.5
  if ! kill -0 "$worker_pid" 2>/dev/null; then
    printf '%s Host Celery worker exited during startup.\n' "$PROD_PREFIX" >&2
    [[ -f "$WORKER_LOG_FILE" ]] && tail -n 50 "$WORKER_LOG_FILE" >&2
    rm -f -- "$WORKER_PID_FILE"
    return 1
  fi
  printf '%s Worker log: %s\n' "$PROD_PREFIX" "$WORKER_LOG_FILE"
}

preflight_host_worker() {
  # uv launches the host worker, so check it before disturbing a running stack.
  # MinerU executable readiness belongs to the worker: a bad saved path must not
  # prevent the application from starting so the user can correct the setting.
  command -v uv >/dev/null 2>&1 || {
    printf '%s Document processing requires uv on the host.\n' "$PROD_PREFIX" >&2
    return 1
  }
  [[ -f "$ROOT/backend/pyproject.toml" ]] || {
    printf '%s The backend Python environment is unavailable.\n' "$PROD_PREFIX" >&2
    return 1
  }
}

up() {
  configure_embedding_runtime
  build_backend_image
  load_preferences
  apply_embedding_preference

  preflight_host_worker

  ensure_host_config_dir
  ensure_host_huggingface_cache
  stop_host_worker

  remove_obsolete_worker_container
  if [[ "$provider" == "mineru" ]]; then
    compose_all stop ocr >/dev/null
  fi

  build_supporting_images
  compose up --no-build -d

  start_host_worker

  printf '%s Started: http://localhost:%s (API: http://localhost:%s/docs). Services may still be initializing; GLM-OCR can continue warming in the background. Use scripts/prod.sh status or scripts/prod.sh logs if needed.\n' \
    "$PROD_PREFIX" "$FRONTEND_PORT" "$BACKEND_PORT"
}

down() {
  stop_host_worker
  remove_obsolete_worker_container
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
