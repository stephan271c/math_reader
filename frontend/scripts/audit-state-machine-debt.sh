#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

PATTERN="project-transition|project-document-load|chat-session-state|stream-provider-actions|pdf-viewer-transition-planning|registerProjectTransitionResetHandler|getProjectOwnershipToken|isProjectOwnershipTokenCurrent|PROJECT_TRANSITION_RESET_ORDER|ProjectOwnershipToken|planProjectTransition|projectSessionReducer|threadReducer|chatSessionReducer|loadActiveProjectDocuments|planLocalUpload|planAnnotation"

SEARCH_PATHS=(
  "$ROOT_DIR/frontend/src"
)

if [[ -d "$ROOT_DIR/frontend/tests" ]]; then
  SEARCH_PATHS+=("$ROOT_DIR/frontend/tests")
fi

if [[ -d "$ROOT_DIR/docs" ]]; then
  SEARCH_PATHS+=("$ROOT_DIR/docs")
fi

FAILED=0

fail_on_matches() {
  local description="$1"
  local pattern="$2"
  shift 2

  local output
  output="$(rg -n -- "$pattern" "$@" || true)"
  if [[ -n "$output" ]]; then
    echo "$description" >&2
    echo "$output" >&2
    FAILED=1
  fi
}

allow_only_matching_lines() {
  local description="$1"
  local pattern="$2"
  local allowed_line_pattern="$3"
  local rationale="$4"
  shift 4

  local output
  output="$(rg -n -- "$pattern" "$@" || true)"
  if [[ -z "$output" ]]; then
    return
  fi

  local unexpected
  unexpected="$(printf '%s\n' "$output" | rg -v -- "$allowed_line_pattern" || true)"
  if [[ -n "$unexpected" ]]; then
    echo "$description" >&2
    echo "$unexpected" >&2
    echo "Allowed pattern rationale: $rationale" >&2
    FAILED=1
  fi
}

allow_only_in_named_tests() {
  local description="$1"
  local pattern="$2"
  local allowed_test_pattern="$3"
  local rationale="$4"
  shift 4

  local unexpected=""
  local file
  for file in "$@"; do
    local file_hits
    file_hits="$(
      awk \
        -v file="$file" \
        -v pattern="$pattern" \
        -v allowed_test_pattern="$allowed_test_pattern" '
          /^test\("/ {
            current_test = $0
            sub(/^.*test\("/, "", current_test)
            sub(/".*$/, "", current_test)
          }
          $0 ~ pattern && current_test !~ allowed_test_pattern {
            test_name = current_test == "" ? "<outside test>" : current_test
            print file ":" FNR ":" $0 " (test: " test_name ")"
          }
        ' "$file"
    )"
    if [[ -n "$file_hits" ]]; then
      unexpected+="$file_hits"$'\n'
    fi
  done

  if [[ -n "$unexpected" ]]; then
    echo "$description" >&2
    printf '%s' "$unexpected" >&2
    echo "Allowed test rationale: $rationale" >&2
    FAILED=1
  fi
}

# No intentional references are currently allowlisted. If a future reference is
# intentional, add an explicit path filter here with a short rationale.
if rg -n -- "$PATTERN" "${SEARCH_PATHS[@]}"; then
  echo "State-machine debt audit failed: remove or explicitly allowlist the hits above." >&2
  FAILED=1
fi

UPLOAD_TEST_PATHS=(
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/local-upload-actions.test.ts"
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/local-upload-retry.test.ts"
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/local-upload-test-harness.ts"
)

fail_on_matches \
  "Protocol-coupled upload draft getter found; assert preview, Query cache, invalidation, request data, or derived list state instead." \
  "getLocalUploadDrafts\\(" \
  "${UPLOAD_TEST_PATHS[@]}"

fail_on_matches \
  "Protocol-coupled pending upload getter found; assert derived list-state status such as uploading/synced/error instead." \
  "getPendingUploadTempIds\\(" \
  "${UPLOAD_TEST_PATHS[@]}"

allow_only_matching_lines \
  "Unexpected retained local-upload File seam found." \
  "getRetainedRetryFile[:(]" \
  "frontend/src/sections/pdf-viewer/upload/local-upload-retry\\.test\\.ts:[0-9]+:    harness\\.getRetainedRetryFile\\(\"viewer-temp\"\\),|frontend/src/sections/pdf-viewer/upload/local-upload-test-harness\\.ts:[0-9]+:    getRetainedRetryFile: \\(viewerDocumentId = previewId\\) =>" \
  "Retry must retain the browser File outside TanStack Query; this is intentionally exposed only to the focused retry/File-retention test and its harness." \
  "${UPLOAD_TEST_PATHS[@]}"

allow_only_in_named_tests \
  "Unexpected selection abort-signal assertion found; stale selection tests should assert pending selection, highlights, toasts/logs, and latest-result behavior." \
  "signal\\.aborted" \
  "^new selection aborts previous backend resolution and applies the latest result$" \
  "Only the replacement-selection abort-contract case may assert explicit AbortController mechanics." \
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/selection/use-selection-resolution.test.ts"

allow_only_in_named_tests \
  "Unexpected autosave abort mechanics found; stale autosave tests should assert current-scope saves, no stale toasts/logs, and no stale highlight restoration." \
  "signal\\.addEventListener\\(\"abort\"|\\.aborted|uploadSignals\\.push\\(request\\.signal\\)" \
  "^unmounting autosave aborts uploads without completion side effects$" \
  "Only the unmount resource-cleanup case may assert explicit abort mechanics." \
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/annotations/pdf-viewer-autosave-contracts.test.ts"

fail_on_matches \
  "Chat stale tests should not assert private stream AbortSignal state; assert runtime snapshots, Query cache, route updates, and stale failure suppression." \
  "signal\\.aborted|streamSignal\\?\\.aborted" \
  "$ROOT_DIR/frontend/src/sections/chat/hooks/use-chat-actions-stale.test.ts"

fail_on_matches \
  "Fixed chat panel sleeps found; assert public UI/request state after user events instead." \
  "setTimeout\\(resolve, *[0-9]+\\)" \
  "$ROOT_DIR/frontend/src/sections/chat/chat-panel-submit.test.ts" \
  "$ROOT_DIR/frontend/src/sections/chat/chat-panel-stream-error.test.ts"

if (( FAILED != 0 )); then
  echo "State-machine debt audit failed: remove or explicitly allowlist the hits above." >&2
  exit 1
fi

echo "State-machine debt audit passed."
