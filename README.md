# Math Reader

Math Reader is a math-paper PDF reader and processing workspace. The repository still includes the arXiv-derived research dataset and evaluation pipeline that feed the reader experience.

## Snapshot Schema (`arxiv-metadata-oai-snapshot.json`)

| Attribute | Type | Description / Sample |
| :--- | :--- | :--- |
| `id` | `str` | Unique identifier (e.g., `2012.40001`) |
| `submitter` | `str` | Submitter name |
| `authors` | `str` | Raw authors string |
| `title` | `str` | Title of the paper |
| `comments` | `str` | Comments (pages, figures, etc.) |
| `journal-ref` | `str` | Journal reference |
| `doi` | `str` | Digital Object Identifier |
| `report-no` | `str` | Report number |
| `categories` | `str` | Categories (e.g., `hep-ph`) |
| `license` | `str` | License information (nullable) |
| `abstract` | `str` | Paper abstract |
| `versions` | `list` | Version history (`[{'version': 'v1', ...}]`) |
| `update_date` | `str` | Last update date (`YYYY-MM-DD`) |
| `authors_parsed` | `list` | Structured authors list (`[['Surname', 'Initials', ''], ...]`) |

## Pipeline Layout

- `backend/doc_processing/research_pipeline/s01_ingest`: paper selection and download
- `backend/doc_processing/research_pipeline/s02_tex_extract`: source `.tex` extraction + gold statement generation
- `backend/doc_processing/research_pipeline/s03_ocr_prep`: OCR handoff contract + markdown splitting
- `backend/doc_processing/research_pipeline/s04_llm_inference`: LLM runners and audit entrypoints
- `backend/doc_processing/research_pipeline/s05_postprocess`: parse/repair/resolve/migrate LLM outputs
- `backend/doc_processing/research_pipeline/s06_analysis`: verification, comparison, reporting utilities

## Runtime Chat LLM Configuration

The LangGraph PDF chat backend reads server-side LLM defaults from the root `.env`.
Reasoning controls are provider-aware: OpenRouter routes `LLM_REASONING_EFFORT=low|medium|high`
as `reasoning={"effort": ...}`, while native LiteLLM routes use `reasoning_effort`.
`LLM_THINKING_ENABLED=true` explicitly opts into provider-specific `thinking`.
Advanced LiteLLM kwargs can be merged last with `LLM_MODEL_KWARGS_JSON`, for example:

```bash
LLM_MODEL_KWARGS_JSON='{"reasoning":{"effort":"high","summary":"auto"}}'
```

## End-to-End Runbook

### 1) Ingest: Select + Sample + Download

```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s01_ingest.select_open_license_math_papers
uv run python -m doc_processing.research_pipeline.s01_ingest.sample_papers_csv
uv run python -m doc_processing.research_pipeline.s01_ingest.download_arxiv_papers ../math_papers_sample_1000.csv --data-dir ../data
```

### 2) TeX Extraction (gold statements from source)

Run extraction:

```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s02_tex_extract.extract_statements_from_tex --all --data-dir ../data --reference-profile gold
```

Useful variants:

```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s02_tex_extract.extract_statements_from_tex --all --data-dir ../data --reference-scope math
uv run python -m doc_processing.research_pipeline.s02_tex_extract.extract_statements_from_tex --all --data-dir ../data --reference-scope all
uv run python -m doc_processing.research_pipeline.s02_tex_extract.extract_statements_from_tex --all --data-dir ../data --reference-profile legacy
```

Verify extracted statement counts against source environments:

```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s02_tex_extract.verify_extracted_statements --all --data-dir ../data
```

### 3) OCR Handoff + Markdown Split

OCR is external to this repository. Contract is documented in:

- `backend/doc_processing/research_pipeline/s03_ocr_prep/OCR_HANDOFF.md`

After OCR markdown files are produced, split them into <=30k chunks:

```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.markdown.splitting ../processed_data/1-100
```

### 4) LLM Inference

LiteLLM-based runner:

```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_inference ../processed_data/1-100 --prompt doc_processing/prompts/extract_statements.md
```

NVIDIA runner:

```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s04_llm_inference.run_nvidia_inference ../processed_data/1-100 --prompt doc_processing/prompts/extract_statements.md
```

Gemini CLI runner:

```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s04_llm_inference.run_gemini_inference ../processed_data/1-100
```

### 5) Postprocess LLM Output

`run_llm_inference` now writes normalized JSON directly, so there is no separate parse/repair step in the active pipeline.

Resolve references across part files for one paper/model directory:

```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s05_postprocess.resolve_statement_references \
  --input ../processed_output/1-100/<paper>/<paper>/<paper>/llm_output/<model>
```

Optional legacy migration/format utilities:

```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s05_postprocess.migrate_llm_output_layout --dry-run
uv run python -m doc_processing.research_pipeline.s05_postprocess.convert_glm5_output_format --dry-run
```

### 6) Analysis + Verification

Verify against gold set (policy settings):

```bash
cd backend
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run python -m doc_processing.research_pipeline.s06_analysis.statement_verifier \
  --all \
  --data-dir ../data/1-100 \
  --processed-dir ../processed_output/1-100 \
  --accept-covered \
  --reorder-recovery \
  --min-partial 75
```

Enable reference-aware analysis (uses `<model>/resolved_statements.json` produced by stage `s05`):

```bash
cd backend
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run python -m doc_processing.research_pipeline.s06_analysis.statement_verifier \
  --all \
  --data-dir ../data/1-100 \
  --processed-dir ../processed_output/1-100 \
  --model GLM-5 \
  --reference-analysis
```

Notes:
- Reference analysis is additive: statement pass/fail behavior is unchanged.
- If `resolved_statements.json` is missing/unparseable (or multiple model dirs are scanned without `--model`), verification still runs and `reference_analysis.status` is set to `unavailable` with a reason.
- Override resolved filename with `--resolved-report-name <name>.json` when needed.

Equivalent helper:

```bash
cd backend
./doc_processing/research_pipeline/s06_analysis/run_verify_gold_set_1_100.sh
```

Generate policy evaluation report:

```bash
cd backend
source .venv/bin/activate
UV_CACHE_DIR=/tmp/uv-cache uv run python -m doc_processing.research_pipeline.s06_analysis.statement_verifier.policy_eval \
  --data-dir ../data/1-100 \
  --processed-dir ../processed_output/1-100 \
  --output-json ../reports/statement_verifier/1-100/policy_evaluation.json
```

Other analysis scripts:

```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s06_analysis.analyze_reference_quality --data-dir ../data
uv run python -m doc_processing.research_pipeline.s06_analysis.analyze_resolved_reference_mismatches --processed-dir ../processed_output --model GLM-5
uv run python -m doc_processing.research_pipeline.s06_analysis.compare_llm_outputs --llm1 GLM-4.7 --llm2 kimi-2.5 --all --processed-dir ../processed_data/1-100
uv run python -m doc_processing.research_pipeline.s06_analysis.migrate_gold_proof_schema --data-dir ../data/1-100 --dry-run --rewrite-content --ensure-statement
```

## `statements.json` Output Schema

Top-level fields include `paper_id`, `source_files` (basename list), and `source_files_rel` (path-from-source-root list).

Each statement entry contains:

- `type`, `label`, `source_file`, `source_file_rel`, `line_number`
- `statement`: canonical statement text (proof removed)
- `proof`: extracted proof text or `null`
- `content`: legacy alias, equal to `statement`

Each `references[]` entry may contain:

- `resolution_status`: `linked`, `unlinked`, or `out_of_scope`
- `ref_scope`: `math` or `non_math`
- `out_of_scope_reason`: `figure`, `table`, `section`, `item`, or `null`
- `confidence_tier`: `high`, `medium`, `low` (textual absolute refs)


---
for the references:
```bash
cd backend
source .venv/bin/activate
uv run python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_reference_audit \
  ../processed_output/401-500 \
  --prompt doc_processing/prompts/extract_refs.md

```


# Full stack app setup
From the top level directory:

```bash
./scripts/dev.sh
```

This script is the canonical local startup and migration path. It stops any
existing Celery worker first, starts Postgres, Redis, and OCR, applies backend
migrations from `backend/` with `uv run alembic upgrade head`, and only then
starts the Celery worker, backend, and frontend.

Press `Ctrl+C` to stop the frontend, backend, and Docker Compose services. To leave
the Docker Compose services running after the frontend/backend stop:

```bash
DEV_KEEP_COMPOSE=1 ./scripts/dev.sh
```

Manual startup is available for targeted debugging, but keep migrations
host-owned and current before starting workers:

```bash
docker compose up -d postgres redis ocr
cd backend
source .venv/bin/activate
uv run alembic upgrade head
```

The Compose `migrate` service remains a manual safety net for developers who
directly run Compose-managed Celery. It is not the primary local startup path.
Do not start `celery_worker` directly unless migrations are known to be current.

frontend:
```
cd frontend
pnpm dev
```

Backend:
```
cd backend
uv run uvicorn app.main:app --reload --port 8000
```

Chat generation is owned by one process-local retained producer after canonical
preparation commits. The frontend's assistant-ui runtime reads the AI SDK UI
Message Stream from `POST /api/v1/chat/threads/{thread_id}/stream`; the response
header identifies the opaque stream that a refreshed runtime can resume with
`GET /api/v1/chat/threads/{thread_id}/streams/{stream_id}`. Navigation and
reader disconnect do not cancel provider work. Explicit Stop uses `DELETE` on
that same stream URL and awaits the addressed producer before local reader
detach.

Thread/project deletion fences and settles matching producers before SQL
deletion, then attempts namespaced checkpoint cleanup after commit. Fork
rejects an active source instead of copying partial output. Keep chat serving
to one Uvicorn process: replay is bounded memory, API restart loses active
streams, other tabs/devices cannot discover them, and multiple workers require
a shared execution/stream store plus distributed mutation fencing. Canonical
messages and exact checkpoint references remain the only durable conversation
history and are reloaded after each stream settles.

Observability retention:

- `OBSERVABILITY_LOG_RETENTION_DAYS` defaults to `30`.
- Set `OBSERVABILITY_LOG_RETENTION_DAYS` to an empty value, `none`, or `null`
  to disable pruning.
- Pruning deletes old rows from `observability_events` and `llm_usage_events`;
  rows exactly at the cutoff are kept.
- Pruning still runs when `DB_LOGGING_ENABLED=false`; that flag only disables new
  DB-backed log writes.
- The app schedules best-effort pruning and extraction config cleanup in the
  background on startup, at most once per day per process, so API readiness does
  not wait on retention deletes.
- Manual pruning can be run from `backend/` with
  `uv run python -m app.observability.maintenance`.
- Manual `--now` cutoffs must include a timezone offset, for example
  `--now 2026-02-01T12:00:00+00:00`.
