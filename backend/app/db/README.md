# Database Infrastructure

This package defines the application's shared SQLAlchemy persistence boundary. It owns
the declarative base and common mixins, complete ORM metadata registration,
async engine and session factories, dialect-aware column types, and a few narrowly
scoped DML helpers.

Domain models, repositories, and transaction decisions remain in packages such as
`documents`, `chat`, `rag`, and `statement_index`. Database URLs and vector settings
come from `app.core.config`; Alembic revisions under `backend/alembic/versions` own
schema evolution rather than this package creating or upgrading production tables.

## Pre-release schema policy

The repository currently supports one bootstrap revision,
`0001_current_schema`. Until a data-bearing release explicitly establishes a durable
upgrade boundary, schema changes update that baseline in place instead of adding a
new revision. Historical local databases are not a supported compatibility surface;
preserve needed data with an explicit export and recreate or validate-and-restamp the
database against the current exact schema.

Add a new Alembic revision only after identifying a supported deployed revision and
stating which durable data must survive the upgrade. Unshipped JSON shapes and
migration-only adapters should be removed rather than retained speculatively. This
does not apply to versions that invalidate checkpoints, caches, exported artifacts,
or other data that legitimately outlives one process run.

## Pre-release internal format policy

Application-owned persisted formats begin at version `1`. Before a supported release
or deployment exists, change the version-1 contract in place and rewrite or regenerate
local data instead of incrementing a historical development counter. Keep one version
at each durable boundary: do not duplicate a relational row version inside its JSON
payload.

Use a schema version for serialized shape, a descriptive policy or algorithm identifier
for provenance, and an input fingerprint for cache identity. A behavior-only change does
not require a schema bump. Increment a version only when identified existing data must
remain distinguishable or readable. Third-party protocol versions and research formats
with retained historical records are outside this policy.

## Structure

- `base.py`: `Base`, database-managed timestamp columns, and app-generated UUID
  primary keys shared by ORM models.
- `models.py`: explicit registry of every app-owned mapped class. Importing it
  populates `Base.metadata` for Alembic, startup, CLI utilities, and tests.
- `session.py`: cached async engine/sessionmaker for the web process and a disposable
  `NullPool` sessionmaker context for worker tasks.
- `types.py`: pgvector/JSON vector storage plus NUL-stripping string, text, JSON,
  string-list, and integer-list decorators with PostgreSQL and SQLite variants.
- `sanitization.py`: recursive NUL removal used at bind time by the shared types.
- `upsert.py`: selects PostgreSQL or SQLite insert builders that expose conflict
  update methods.
- `results.py`: validates that a DML result has a sane, known row count before a
  caller uses it for ownership or concurrency decisions.

The package `__init__.py` does not import models or re-export a facade; use the concrete owning module.

## How it works

```text
process startup -> import app.db.models -> populate Base.metadata
                -> get cached async engine from Settings.database_url
                -> build expire_on_commit=False sessionmaker
                -> inject factory into API services and repositories

worker task     -> create NullPool engine and sessionmaker
                -> perform task-owned transactions
                -> dispose engine on context exit
```

FastAPI stores the cached session factory on `app.state`; its request dependency
yields one `AsyncSession`. Services and routes decide when to flush, commit, or roll
back. Celery document-pipeline tasks use `task_session_factory_context()` so each
task closes the engine it creates rather than retaining a process-global pool.

At persistence time, custom types remove unsupported NUL characters and select the
native PostgreSQL representation where available. SQLite representations exist for
the bounded application test harness and do not redefine the production schema.

## Usage

Application composition normally obtains the shared factory once:

```python
from app.db.session import get_session_factory

session_factory = get_session_factory()
async with session_factory() as session:
    ...
```

Pass sessions or session factories into repositories and services instead of
creating engines inside domain code. Use `task_session_factory_context()` only at
standalone task boundaries. Import `app.db.models` before inspecting
`Base.metadata`; importing `Base` alone does not register domain tables.

Use `dialect_upsert_insert()` only when the operation intentionally supports both
PostgreSQL and SQLite, and use `dml_rowcount()` when correctness depends on the
database confirming the number of affected rows.

## Key invariants

- Production persistence is asynchronous. The web engine and sessionmaker are
  process-cached and created from the current settings on first access.
- Sessions retain ORM state after commit, but the session context does not own a
  successful transaction boundary; callers commit or roll back explicitly.
- Task-scoped engines use `NullPool` and are always disposed when their context
  exits.
- `models.py` must explicitly import every app-owned ORM class before metadata is
  used. Relationships and Alembic autogeneration depend on a complete registry.
- UUID mixin values are generated in the application and round-trip as `UUID`
  objects; timestamp mixins use database defaults and SQLAlchemy updates.
- NUL sanitization preserves supported container shape and non-NUL content. It is a
  storage compatibility guard, not input validation or arbitrary coercion.
- PostgreSQL uses JSONB, arrays, and configured pgvector dimensions where defined;
  SQLite uses JSON compatibility variants for tests.
- Upsert helpers reject unknown dialects, and row-count helpers fail rather than
  treating an unsupported or unknown count as success.
