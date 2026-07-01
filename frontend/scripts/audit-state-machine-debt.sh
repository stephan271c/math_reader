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

UPLOAD_PROTOCOL_PATHS=(
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/use-local-upload-runtime.test.ts"
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/local-upload-actions.test.ts"
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/local-upload-retry.test.ts"
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/local-upload-test-harness.ts"
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/use-local-upload-drafts.cleanup.test.ts"
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/use-local-upload-list-state.test.ts"
)

UPLOAD_ACTION_PROTOCOL_PATHS=(
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/use-local-upload-runtime.test.ts"
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/local-upload-actions.test.ts"
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/local-upload-retry.test.ts"
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/upload/local-upload-test-harness.ts"
)

fail_on_matches \
  "Protocol-coupled upload draft getter found; assert preview, Query cache, invalidation, request data, or derived list state instead." \
  "getLocalUploadDrafts\\(" \
  "${UPLOAD_PROTOCOL_PATHS[@]}"

fail_on_matches \
  "Protocol-coupled pending upload getter found; assert derived list-state status such as uploading/synced/error instead." \
  "getPendingUploadTempIds\\(" \
  "${UPLOAD_PROTOCOL_PATHS[@]}"

fail_on_matches \
  "Protocol-coupled upload backend lookup getter found; assert viewer identity resolver output rather than raw temp-to-backend lookup state." \
  "getLocalUploadBackendDocumentIds\\(" \
  "${UPLOAD_ACTION_PROTOCOL_PATHS[@]}"

allow_only_matching_lines \
  "Unexpected direct local-upload draft ref access found." \
  "localUploadDraftsRef\\.current" \
  "frontend/src/sections/pdf-viewer/upload/local-upload-test-harness\\.ts:[0-9]+:        localUploadDraftStore\\.localUploadDraftsRef\\.current,|frontend/src/sections/pdf-viewer/upload/local-upload-test-harness\\.ts:[0-9]+:      localUploadDraftStore\\.localUploadDraftsRef\\.current\\[viewerDocumentId\\]" \
  "The upload harness may read the draft ref only to derive public local-upload row state and expose the single retained retry File seam." \
  "${UPLOAD_PROTOCOL_PATHS[@]}"

allow_only_matching_lines \
  "Unexpected direct local-upload draft mutation found." \
  "\\.rememberLocalUploadDraft\\(|\\.updateLocalUploadDraft\\(" \
  "frontend/src/sections/pdf-viewer/upload/use-local-upload-drafts\\.cleanup\\.test\\.ts:" \
  "The draft cleanup tests directly own low-level draft hook behavior; broader upload tests should assert public row/query/request outcomes." \
  "${UPLOAD_PROTOCOL_PATHS[@]}"

allow_only_matching_lines \
  "Unexpected neutral local-upload draft helper name found." \
  "getDrafts\\(|rememberDraft\\(|updateDraft\\(" \
  "frontend/src/sections/pdf-viewer/upload/use-local-upload-drafts\\.cleanup\\.test\\.ts:" \
  "The draft cleanup tests may inspect draft state because they are direct low-level draft hook coverage." \
  "${UPLOAD_PROTOCOL_PATHS[@]}"

allow_only_matching_lines \
  "Unexpected retained local-upload File seam found." \
  "getRetainedRetryFile[:(]" \
  "frontend/src/sections/pdf-viewer/upload/local-upload-retry\\.test\\.ts:[0-9]+:    harness\\.getRetainedRetryFile\\(\"viewer-temp\"\\),|frontend/src/sections/pdf-viewer/upload/local-upload-test-harness\\.ts:[0-9]+:    getRetainedRetryFile: \\(viewerDocumentId = previewId\\) =>" \
  "Retry must retain the browser File outside TanStack Query; this is intentionally exposed only to the focused retry/File-retention test and its harness." \
  "${UPLOAD_ACTION_PROTOCOL_PATHS[@]}"

SELECTION_RESOLUTION_TEST_PATHS=(
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/selection/use-selection-resolution.test.ts"
  "$ROOT_DIR/frontend/src/sections/pdf-viewer/selection/use-selection-resolution-stale.test.ts"
)

fail_on_matches \
  "Selection hook tests should not assert raw AbortSignal state; assert pending selection, visible highlights, toasts/logs, and latest-result behavior." \
  "AbortSignal|signal\\.aborted" \
  "${SELECTION_RESOLUTION_TEST_PATHS[@]}"

fail_on_matches \
  "Selection hook tests should not assert backend request mechanics; backend-api.test.ts owns URL, method, payload, and signal-forwarding contracts." \
  "calls\\[[^]]+\\]\\.(url|method|bodyText|signal)|bodyText|request\\.(url|method|signal)|selection/resolve" \
  "${SELECTION_RESOLUTION_TEST_PATHS[@]}"

fail_on_matches \
  "Selection hook tests should not snapshot raw highlight events; assert final visible highlight state through the selection test harness." \
  "highlightEvents" \
  "${SELECTION_RESOLUTION_TEST_PATHS[@]}"

fail_on_matches \
  "Selection hook tests should not preserve private operation/state-machine names; assert public pending selection, visible highlights, toasts/logs, and stale suppression." \
  "ActiveSelection(Resolution|Request)|activeSelection(Resolution|Request)Ref|currentOperation|generation|cleanupCounter|controllerRef|AbortController|\\.controller|controller\\.signal" \
  "${SELECTION_RESOLUTION_TEST_PATHS[@]}"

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

allow_only_in_named_tests \
  "Unexpected chat abort-signal assertion found; stale chat tests should assert runtime snapshots, Query cache, route updates, and stale failure suppression." \
  "signal\\.aborted|streamSignal\\?\\.aborted" \
  "^stop aborts the active stream and clears loading without patching assistant output$" \
  "Only the direct public stop() contract may assert stream AbortSignal mechanics." \
  "$ROOT_DIR/frontend/src/sections/chat/hooks/use-chat-actions.test.ts" \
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
