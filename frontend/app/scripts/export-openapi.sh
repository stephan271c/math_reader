#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$APP_DIR/../.." && pwd)"
OUTPUT="$APP_DIR/.openapi/backend.json"

mkdir -p "$(dirname "$OUTPUT")"

cd "$REPO_ROOT/backend"
source .venv/bin/activate

python - <<'PY' > "$OUTPUT"
import json

from app.main import create_app

print(json.dumps(create_app().openapi(), indent=2, sort_keys=True))
PY
