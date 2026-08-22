#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
run_id="${$}-$(date +%s)"
image="math-reader-backend-smoke:${run_id}"
volume="math-reader-backend-smoke-${run_id}"
container="math-reader-backend-smoke-${run_id}"
boot_preference='{"provider":"glmocr"}'

# shellcheck disable=SC2317,SC2329 # invoked via the EXIT trap below
cleanup() {
  docker rm --force "${container}" >/dev/null 2>&1 || true
  docker volume rm --force "${volume}" >/dev/null 2>&1 || true
  docker image rm --force "${image}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker build --file "${repo_root}/backend/Dockerfile" --tag "${image}" "${repo_root}/backend"

docker run --rm \
  --env "MATH_READER_OCR_BOOT_PREFERENCE=${boot_preference}" \
  "${image}" \
  python -c '
import importlib.util
import app.main
import dotenv
import litellm
import rapidfuzz
from app.celery_app import celery_app
from doc_processing.matching.content import PreparedStatementContent
assert celery_app.main == "math_reader"
assert PreparedStatementContent.preparation_version
assert importlib.util.find_spec("kagglehub") is None
'

docker run --rm "${image}" python -c '
from doc_processing.extraction.contracts import DEFAULT_EXTRACTION_PROMPT_FILE
from doc_processing.latex_utils.statements.types import STATEMENT_TYPE_PROFILE_ID
assert STATEMENT_TYPE_PROFILE_ID
assert DEFAULT_EXTRACTION_PROMPT_FILE.read_text(encoding="utf-8").strip()
'

docker run --rm "${image}" alembic heads

docker volume create "${volume}" >/dev/null
docker run --rm \
  --volume "${volume}:/var/lib/math-reader" \
  "${image}" \
  python -c '
from pathlib import Path
from app.settings.application_preferences import (
    ApplicationPreferencesRepository,
    DEFAULT_OCR_PREFERENCE,
)
path = Path("/var/lib/math-reader/config.json")
repository = ApplicationPreferencesRepository(path)
repository.write_ocr(DEFAULT_OCR_PREFERENCE)
assert repository.read_ocr() == DEFAULT_OCR_PREFERENCE
assert path.parent.stat().st_uid == 1001
assert path.stat().st_uid == 1001
assert not list(path.parent.glob(".config.json.*.tmp"))
'

docker run --detach \
  --name "${container}" \
  --env "MATH_READER_OCR_BOOT_PREFERENCE=${boot_preference}" \
  "${image}" \
  uvicorn app.main:app --host 0.0.0.0 --port 8000 --lifespan off >/dev/null

for _attempt in $(seq 1 30); do
  if docker exec "${container}" python -c '
import json
from urllib.request import urlopen
with urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
    assert response.status == 200
    assert json.load(response) == {"status": "ok"}
' 2>/dev/null; then
    exit 0
  fi
  sleep 1
done

docker logs "${container}" >&2
exit 1
