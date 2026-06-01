#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

model_id="${OCR_VLLM_MODEL:-zai-org/GLM-OCR}"
model_path="${OCR_VLLM_MODEL_PATH:-}"

if [[ -z "$model_path" && "$model_id" == "zai-org/GLM-OCR" ]]; then
  cache_root="${HF_HOME:-/root/.cache/huggingface}/hub/models--zai-org--GLM-OCR/snapshots"
  if [[ -d "$cache_root" ]]; then
    model_path="$(
      find "$cache_root" -mindepth 1 -maxdepth 1 -type d -name '*' -printf '%T@ %p\n' \
        | sort -nr \
        | head -n 1 \
        | cut -d' ' -f2-
    )"
  fi
fi

if [[ -n "$model_path" && -d "$model_path" ]]; then
  model_ref="$model_path"
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
else
  model_ref="$model_id"
fi

args=(
  "$model_ref"
  "--served-model-name" "${OCR_SERVED_MODEL_NAME:-glm-ocr}"
  "--host" "${OCR_VLLM_HOST:-0.0.0.0}"
  "--port" "${OCR_VLLM_PORT:-8080}"
  "--allowed-local-media-path" "${OCR_VLLM_ALLOWED_LOCAL_MEDIA_PATH:-/data}"
  "--max-model-len" "${OCR_VLLM_MAX_MODEL_LEN:-16384}"
  "--gpu-memory-utilization" "${OCR_VLLM_GPU_MEMORY_UTILIZATION:-0.5}"
)

if [[ -n "${OCR_VLLM_MAX_NUM_SEQS:-}" ]]; then
  args+=("--max-num-seqs" "$OCR_VLLM_MAX_NUM_SEQS")
fi

if [[ -n "${OCR_VLLM_MAX_NUM_BATCHED_TOKENS:-}" ]]; then
  args+=("--max-num-batched-tokens" "$OCR_VLLM_MAX_NUM_BATCHED_TOKENS")
fi

if [[ "${OCR_VLLM_ENFORCE_EAGER:-false}" == "true" ]]; then
  args+=("--enforce-eager")
fi

if [[ -n "${OCR_VLLM_COMPILATION_CONFIG:-}" ]]; then
  args+=("--compilation-config" "$OCR_VLLM_COMPILATION_CONFIG")
fi

if [[ -n "${OCR_VLLM_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  extra_args=($OCR_VLLM_EXTRA_ARGS)
  args+=("${extra_args[@]}")
fi

args+=("$@")

printf 'Starting GLM-OCR vLLM server:'
printf ' %q' vllm serve "${args[@]}"
printf '\n'

exec vllm serve "${args[@]}"
