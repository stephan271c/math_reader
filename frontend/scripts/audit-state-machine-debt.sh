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

# No intentional references are currently allowlisted. If a future reference is
# intentional, add an explicit path filter here with a short rationale.
if rg -n -- "$PATTERN" "${SEARCH_PATHS[@]}"; then
  echo "State-machine debt audit failed: remove or explicitly allowlist the hits above." >&2
  exit 1
fi

echo "State-machine debt audit passed."
