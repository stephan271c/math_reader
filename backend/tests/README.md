# Backend Tests

This directory verifies the Python backend from framework-neutral document algorithms
through FastAPI, services, repositories, workers, and durable application state. It
also owns the hermetic test environment, execution-tier policy, shared fixture
builders, and checked-in evidence used across backend subsystems.

Frontend rendering and browser behavior live in the frontend test suites. Live model
quality and production infrastructure are outside ordinary backend tests; focused
network, PostgreSQL, compiler, or subprocess contracts run only in explicit lanes.

## Structure

- `doc_processing/` covers parsing, matching, extraction, reconciliation, references,
  layout, selection, and retrieval. Test modules mirror the production packages
  and name the contract they own.
- `research_pipeline/` covers offline corpus stages, artifact compatibility, and
  historical evaluation. Its research markers and explicit test lane are unchanged.
- `app/` covers FastAPI composition, application services and repositories,
  PostgreSQL state, ingestion and worker handoffs, documents, chat, statement indexing,
  RAG, observability, settings, migrations, and PostgreSQL-only contracts.
- `fixtures/` contains synthetic document text, provider responses, wire samples,
  and deterministic goldens. Fixture families document non-obvious generation or
  compatibility contracts. See [fixture provenance](../../TEST_FIXTURES.md) before
  adding document examples.
- `conftest.py` installs process-wide safety before application imports, provides the
  PostgreSQL fixtures, denies unregistered network access, and assigns every test to
  an execution tier.
- `safety.py` and `postgres_support.py` own sanitized settings/subprocess environments
  and guarded, schema-isolated PostgreSQL access. Their top-level tests protect the
  test infrastructure itself.
- OCR, alignment, RAG, selection, and statement helper modules build legal typed
  domain states shared by multiple suites. Application-wide HTTP and database
  fixtures remain in `app/conftest.py` and `app/factories.py`.
- `scripts/` tests backend maintenance/evaluation commands; top-level local-dev,
  alignment-fixture, safety, and PostgreSQL-support tests cover repository-wide
  contracts that do not belong to one product subsystem.
- `TESTING_GUIDELINES.md` defines test-quality, hermeticity, lane, and PostgreSQL
  rules.

## How it works

```text
pytest collection
    -> sanitize credentials and force offline/CPU-only defaults
    -> assign domain, component, PostgreSQL, concurrency, migration, or opt-in markers
    -> build isolated typed, filesystem, or PostgreSQL state
    -> call the owning production boundary
    -> assert exact behavior, durable state, or serialized evidence
    -> drain resources and remove isolated state
```

Most tests retain production validation and composition while replacing only remote
providers, brokers, clocks, or process boundaries with narrow controlled fakes.
Cross-layer scenarios should reuse the same production contracts as focused tests,
not a parallel test-only implementation.

## Usage

From `backend`, activate the project environment and use the bounded runner:

```sh
source .venv/bin/activate
bash scripts/run-tests-bounded.sh fast
bash scripts/run-tests-bounded.sh domain
bash scripts/run-tests-bounded.sh component
POSTGRES_TEST_DATABASE_URL=postgresql+asyncpg://... \
  bash scripts/run-tests-bounded.sh postgres
```

`fast` is the union of cheap domain and component feedback. `domain` owns pure and
filesystem behavior, while `component` owns in-process application behavior without
production persistence. PostgreSQL, concurrency, migration, toolchain, research, and
network contracts use their named lanes; pass paths after the lane to focus a run.

Admission-controller and full worker/provider tests use `redis_support.py`, which
starts a disposable `redis-server` on a temporary Unix socket. Install the Redis
server executable to run these contracts; they never connect to the app's broker.

## Key invariants

- Host credentials and selector files are unavailable before test modules import.
  Settings use invalid sentinels or explicit test overrides and never depend on the
  repository `.env`.
- Ordinary tests cannot resolve DNS or open INET sockets. Loopback, external network,
  PostgreSQL, migrations, research, slow work, and real toolchains require their
  explicit marker or automatically assigned path tier.
- The bounded runner is serial by default, applies the configured per-test timeout,
  adds an aggregate timeout when GNU `timeout` is available, requests a memory bound
  when available, and permits only bounded parallelism. Automation can require both
  aggregate bounds; PostgreSQL remains serial.
- Persistence tests require an explicit URL naming an unambiguous disposable test
  database and use the repository PostgreSQL 18/pgvector/pg_textsearch stack. Ordinary
  tests share a worker schema that is truncated and canonically reseeded after every
  test; concurrency and migrations own dedicated connections or databases.
- Shared builders produce coherent production-shaped values and must not bypass the
  validation being tested. Fakes capture external delegation; assertions still target
  the response, state, ownership fence, or failure behavior owned by production code.
- Checked-in fixtures and generated schemas, hashes, SSE bytes, aliases, and goldens
  are compatibility contracts. Update every consumer with an intentional contract
  change rather than weakening exact expectations.
- Async tasks, sessions, engines, subprocesses, temporary trees, and app lifespan
  resources must settle before a test returns so state cannot leak into later cases.
