# Math Reader

Math Reader is a math-paper PDF reader and processing workspace. The repository includes the manifests and offline evaluation pipeline used to build the arXiv-derived research corpus; the bulk corpus and generated results remain external.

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

The research pipeline uses the gitignored `data/`, `processed_data/`,
`processed_output/`, and `reports/` directories as local defaults. These
directories are not part of a source checkout. Pipeline commands either create
their outputs or accept explicit input/output paths through their CLI options.

## Runtime Chat LLM Configuration

The LangGraph PDF chat backend reads server-side LLM defaults from the root `.env`.
Reasoning controls are provider-aware: OpenRouter routes `LLM_REASONING_EFFORT=low|medium|high`
as `reasoning={"effort": ...}`, while native LiteLLM routes use `reasoning_effort`.
`LLM_THINKING_ENABLED=true` explicitly opts into provider-specific `thinking`.
Advanced LiteLLM kwargs can be merged last with `LLM_MODEL_KWARGS_JSON`, for example:

```bash
LLM_MODEL_KWARGS_JSON='{"reasoning":{"effort":"high","summary":"auto"}}'
```

## Document Ingestion Overrides

The backend owns the effective statement-extraction defaults. Fields under
**Settings → Language models → Extraction Pipeline** are optional request
overrides: leaving a field blank omits it from upload, arXiv import, and retry
requests, while changing one field sends only that field. Uploaded documents
take their initial title from the normalized PDF filename; arXiv imports use
the acquired canonical title or the arXiv reference fallback.

OCR settings responses expose the configured and currently active preferences.
The frontend compares those canonical values to decide whether a restart is
needed; the backend does not transport a separate derived restart flag.

The managed GLM-OCR container uses `.runtime/ocr` as its ignored local mount by
default. Set `OCR_ARTIFACTS_MOUNT_DIR` to use a different host directory.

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

The canonical local launcher reads the saved OCR provider once, applies a fresh
database migration, and starts FastAPI and Next.js as host processes. It starts
the Celery pipeline worker immediately for MinerU or after GLM-OCR becomes
ready. PostgreSQL, Redis, migrations, and the optional GLM-OCR runtime remain
Docker Compose services.

The supported local and production-shaped PostgreSQL service is the
repository-built `math-reader-postgres:18-pgvector-pg-textsearch-1.3.1` image.
It contains PostgreSQL 18, pgvector, and pinned pg_textsearch 1.3.1, and starts
PostgreSQL with `shared_preload_libraries=pg_textsearch`. Alembic, not an image
init script, creates the normal database extensions and retrieval indexes.

The supported launcher platforms are Linux, macOS, and WSL2. WSL2 follows the
same Linux process and command path. Run from the top-level directory:

```bash
./scripts/dev.sh
```

After pulling the pg_textsearch image change, recreate PostgreSQL before
running the migration; restarting only FastAPI or the worker cannot load a
PostgreSQL preload library. This keeps the existing PostgreSQL 18 data volume:

```bash
docker compose build postgres
docker compose up -d --force-recreate postgres
docker compose run --rm migrate
```

Do not add `--volumes` to that recreation command. The Compose healthcheck
accepts the database only after both `pg_isready` succeeds and pg_textsearch is
present in `shared_preload_libraries`; the migration then installs the
extension and creates the BM25 index.

GLM-OCR selection starts the `glmocr` Compose profile. Once PostgreSQL and Redis
are ready, the launcher runs a fresh blocking
`docker compose run --rm migrate`, then starts the backend and frontend without
waiting for the GLM model to load. OCR jobs remain queued in Redis until the
launcher observes a healthy served model and starts the worker. If the configured
OCR startup timeout elapses, the launcher warns and keeps probing without taking
the web application offline. MinerU selection explicitly stops an old GLM-OCR
service and starts only PostgreSQL and Redis. Backend and worker receive the same
immutable boot OCR snapshot and use `localhost:5433`, `localhost:6380`, and
`127.0.0.1:8080` rather than Compose DNS names.

The current GLM-OCR Compose runtime requires NVIDIA and is not supported on
macOS. Select a host MinerU configuration before launching on macOS; the
launcher reports an actionable error instead of attempting the GLM container.

Native Windows and Cygwin are unsupported. Windows users should use WSL2 with
Math Reader and MinerU installed in the same WSL distribution:

```console
wsl --distribution Ubuntu
```

Then, inside WSL:

```bash
cd /path/to/math_reader
./scripts/dev.sh
```

## OCR provider configuration

Use **Settings → OCR service** to save either GLM-OCR or MinerU. A save changes
only the configured preference. The active provider shown in the modal remains
unchanged until the entire launcher is stopped and started again; reloading the
browser is not a restart.

See the [OCR provider how-to](ocr_how_to.md) for the configuration schema,
platform support, troubleshooting, and GLM-OCR reuse details.

Inspect the POSIX configuration location on Linux or WSL2:

```bash
printf '%s\n' "${XDG_CONFIG_HOME:-$HOME/.config}/math_reader/config.json"
```

On macOS:

```bash
printf '%s\n' "$HOME/Library/Application Support/Math Reader/config.json"
```

MinerU must be installed independently. Check `PATH` discovery on Linux,
macOS, or inside WSL2 with:

```bash
command -v mineru
mineru --version
```

If MinerU is in an unactivated virtual environment, select **Use an executable
path** and save its full POSIX executable path. Do not require developers to
activate that environment before every Math Reader launch.

MinerU runs as one trusted synchronous host CLI per OCR request. Math Reader
awaits the fixed shell-free command, then eagerly reads `source.md` and
`source_content_list_v2.json` from their deterministic output location before
deleting the per-call temporary directory. Generated MinerU images are not
persisted. The adapter strips NULs and temporary image-only links, omits empty
members, orders compound text by its actual Markdown position, and verifies
that every emitted textual block aligns monotonically with the stored Markdown.

The supported runtime boundaries are:

- Linux supports host MinerU and the NVIDIA GLM-OCR Compose runtime when Docker,
  the NVIDIA driver, Container Toolkit, and GPU prerequisites are present.
- macOS supports host MinerU. The current NVIDIA GLM-OCR container is not
  supported there.
- WSL2 uses the Linux launcher and worker path. Math Reader and MinerU must be
  installed in the same WSL distribution for executable discovery.
- Native Windows and Cygwin are unsupported; run `scripts/dev.sh` inside WSL2.

### Manual OCR smoke checks

On a supported NVIDIA Linux host, select GLM-OCR, fully restart with
`./scripts/dev.sh`, confirm the settings modal reports GLM-OCR as active, upload
a small PDF, and confirm OCR reaches `ocr_ready` with rendered/aligned text. The
launcher should start and probe the `glmocr` Compose profile before the worker.

For externally installed MinerU, first run the appropriate discovery and
version commands above, select MinerU (or its full executable path), fully
restart, and confirm the settings modal reports MinerU as active and available
with its detected version. Upload a small PDF and confirm it reaches `ocr_ready`;
the GLM-OCR container should not be started or called.

Press `Ctrl+C` to terminate and reap the exact host worker, backend, and frontend
process groups owned by the launcher, then stop its repository-scoped Compose
services. To leave the selected Compose services running after host processes
stop:

```bash
DEV_KEEP_COMPOSE=1 ./scripts/dev.sh
```

Manual Compose commands are portable across the supported POSIX hosts. For
GLM-OCR infrastructure:

```bash
docker compose --profile glmocr up -d --remove-orphans postgres redis ocr
docker compose run --rm migrate
```

For MinerU infrastructure, explicitly stop stale GLM-OCR before starting shared
services and applying the same one-shot migration:

```bash
docker compose --profile glmocr stop ocr
docker compose up -d --remove-orphans postgres redis
docker compose run --rm migrate
```

The pipeline worker is host-owned; Compose no longer defines a `celery_worker`
service. Do not start a worker before the one-shot migration succeeds. Use the
shared launcher for the supported frontend, backend, and worker startup flow;
it is the sole reader of configured OCR preference for that launch. Advanced
direct API or worker starts must explicitly provide the same serialized
`MATH_READER_OCR_BOOT_PREFERENCE` environment value to both processes. Neither
process reads the live configuration file to invent an active provider.

Chat generation is owned by one process-local retained producer after canonical
preparation commits. The frontend's assistant-ui runtime reads the AI SDK UI
Message Stream from `POST /api/v1/chat/threads/{thread_id}/stream`; the response
header identifies the opaque stream that a refreshed runtime can resume with
`GET /api/v1/chat/threads/{thread_id}/streams/{stream_id}?cursor={boundary}`,
where `boundary` is the confirmed byte offset immediately after a complete SSE
event. Navigation and reader disconnect do not cancel provider work. Explicit
Stop uses the thread-addressed
`DELETE /api/v1/chat/threads/{thread_id}/active-stream` endpoint and awaits the
addressed producer before local reader detach.

Thread/project deletion fences and settles matching producers before SQL
deletion, then attempts namespaced checkpoint cleanup after commit. Fork
rejects an active source instead of copying partial output. Keep chat serving
to one Uvicorn process: replay is bounded memory, API restart loses active
streams, other tabs/devices cannot discover them, and multiple workers require
a shared execution/stream store plus distributed mutation fencing. Canonical
messages and exact checkpoint references remain the only durable conversation
history and are reloaded after each stream settles.

Developer diagnostics and LLM accounting:

- `PIPELINE_DIAGNOSTIC_DETAIL` defaults to `standard`. Use `off` for the optional
  pipeline-diagnostic fast path, or `verbose` for started-stage, per-chunk,
  matcher, embedding-memory, and other document-pipeline detail.
- `DIAGNOSTIC_EVENT_PERSISTENCE_ENABLED` defaults to `false`; every emitted
  diagnostic appears once in developer logs, and this switch optionally also
  stores generic rows.
- `LLM_USAGE_LOGGING_ENABLED` defaults to `true` and controls LLM usage and cost
  persistence independently of pipeline diagnostic detail.
- `DIAGNOSTIC_EVENT_RETENTION_DAYS` defaults to `30`. Set it to an empty
  value, `none`, or `null` to disable pruning.
- Pruning runs only when diagnostic persistence is enabled and deletes
  `observability_events` rows older than the cutoff. Rows exactly at the cutoff
  are kept. Normalized `llm_usage_events` rows are retained indefinitely.
- The app schedules best-effort pruning and extraction config cleanup in the
  background on startup, at most once per day per process, so API readiness does
  not wait on retention deletes.
- Inspect the optional diagnostic rows and normalized accounting directly with
  read-only SQL, for example:

  ```sql
  SELECT created_at, level, event_type, message, correlation_json, payload_json
  FROM observability_events ORDER BY created_at DESC LIMIT 50;

  SELECT created_at, operation, provider, model, success,
         input_tokens, output_tokens, total_tokens, duration_ms, cost, cost_source
  FROM llm_usage_events ORDER BY created_at DESC LIMIT 50;
  ```

- Diagnostic fields are an allowlisted developer contract. Never put prompts,
  model responses, HTTP headers, application settings, API keys, tokens, or
  other credentials in messages or diagnostic fields. LLM accounting stores
  normalized numbers and bounded, explicitly selected failure text only; it
  does not store raw provider payloads or arbitrary metadata.
- OpenTelemetry and Langfuse are possible future integrations. There is no
  exporter, adapter, or compatibility contract for either today.
