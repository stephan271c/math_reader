# Math Reader Backend

The backend serves Math Reader's APIs, persists application state, runs source-fenced
background processing, and contains the reusable algorithms that turn papers into
structured statements, layout evidence, and retrieval chunks.

The frontend owns presentation and browser state. PostgreSQL, Redis, OCR/model
providers, and arXiv are external dependencies; the backend owns their application
adapters and failure boundaries, not the services themselves.

## Structure

- [`app/`](app/README.md) contains the deployable FastAPI and Celery entry points,
  HTTP contracts, application services, SQLAlchemy models and repositories, chat,
  ingestion, retrieval, configuration, and observability.
- [`doc_processing/`](doc_processing/README.md) contains framework-neutral source,
  Markdown, TeX, extraction, reconciliation, layout, selection, reference, and RAG
  contracts. Its `research_pipeline/` is an offline, file-backed workflow rather
  than part of the serving path.
- `alembic/` owns the append-only database revision history and
  migration environment. `alembic.ini` is its CLI configuration.
- [`tests/`](tests/README.md) mirrors the domain and application boundaries and owns
  hermetic fixtures, execution tiers, and PostgreSQL safety policy.
- [`scripts/`](scripts/README.md) provides the bounded test runner and offline RAG
  evaluation tools. It is not an alternate application service layer.
- `ocr_runtime/` is the container boundary for the optional GPU-backed GLM-OCR
  server. `core/` contains the small shared canonical-digest contract.
- `pyproject.toml` and `uv.lock` define the Python 3.13 environment; repository-level
  `compose.yaml` supplies PostgreSQL, Redis, migrations, and optional OCR.

## How it works

```text
client -> FastAPI routes -> services/repositories -> PostgreSQL
                              |
                              +-> commit -> Celery/Redis
                                             |
                  OCR -> statements -> RAG indexing
                    \________ source-fenced writes ________/
doc_processing algorithms <-> app adapters <-> durable application state
```

`app.main` composes one web-process lifespan and its process-local resources.
Document admission commits worker-visible state before publishing a stable task ID.
`app.celery_app` runs the OCR, statement-extraction, and RAG phases with independent
database sessions and provider resources. Each phase rechecks current document and
execution authority before publishing results or advancing the pipeline.

The application adapters call `doc_processing` for evidence transformations, then
validate, version, and persist the detached results. Chat and retrieval consume the
resulting project-scoped documents, statements, layout data, and chunks; they do not
bypass project membership or source-version boundaries.

## Usage

The supported full-stack launcher is run from the repository root:

```sh
./scripts/dev.sh
```

For individual backend processes, work from this directory with its environment:

```sh
source .venv/bin/activate
uv run alembic upgrade head
uv run uvicorn app.main:app --port 8000
uv run celery -A app.celery_app worker --queues=math_reader.ocr --concurrency=1
```

Runtime settings are environment-backed through `app.core.config.Settings` and the
repository-root `.env`. For tests, prefer a bounded lane such as
`bash scripts/run-tests-bounded.sh fast`; see the tests README for wider lanes and
their opt-ins.

## Key invariants

- Alembic upgrades are an explicit deployment step. Application startup does not
  create or silently repair the schema.
- The API and worker are separate process boundaries. Cross-process state must be
  committed before publication, and task messages carry stable identifiers and safe
  configuration references rather than credentials or resolved provider payloads.
- PDF, OCR, statement, alignment, and RAG outputs are tied to source hashes, policy
  versions, task generations, or leases. Stale work must not overwrite newer state.
- Application transaction boundaries own commit and rollback. Repositories generally
  flush, while reusable `doc_processing` code owns neither sessions nor task status.
- Project membership scopes documents, retrieval, tools, chat context, and cleanup.
  Public payloads are validated app-owned schemas, not raw persisted JSON.
- Chat mutation currently assumes one trusted local user and one chat-serving API
  process; its locks and retained stream buffers are not distributed coordination.
- PostgreSQL-specific migrations, vector search, and lexical search require the
  guarded PostgreSQL 18 test lanes; no alternate application database substitutes
  for those contracts.
