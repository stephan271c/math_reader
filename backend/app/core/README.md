# Application Core

This directory defines the small set of application-wide contracts shared by the
FastAPI process, Celery workers, migrations, scripts, and domain packages. It owns
environment-backed settings, request correlation, the public API error envelope,
process-local daily-run coordination, and the base for ORM-backed response schemas.

It does not own application construction or lifespan resources (`app.main`), logging
and timing (`app.observability`), persistence (`app.db`), or domain-specific errors
and schemas. Those packages consume the primitives defined here.

## Structure

- `config.py`: the `Settings` environment contract, validated defaults, derived
  database/broker URLs, OCR paths, diagnostic detail policy, and the cached
  `get_settings()` accessor.
- `exceptions.py`: safe-to-expose `AppError` plus common HTTP-status subclasses.
  Domain packages subclass these types to provide stable machine codes and messages.
- `exception_handlers.py`: FastAPI handlers for application, validation, framework
  HTTP, and unexpected exceptions, registered by `register_exception_handlers()`.
- `error_responses.py`: the Pydantic `ErrorResponse` envelope and OpenAPI response
  metadata used by the top-level and route-specific routers.
- `request_id.py`: `X-Request-ID` middleware and accessors that keep response
  headers, error bodies, route work, and observability correlated.
- `daily_run.py`: `DailyRunGate`, an async, process-local single-flight gate that
  remembers the latest caller-supplied date completed successfully. The extraction
  cleanup adapter supplies a date normalized to UTC.
- `schemas.py`: `ORMModel`, the shared Pydantic base for response objects populated
  from ORM attributes. The package `__init__.py` intentionally adds no facade API.

## How it works

At process composition time:

```text
environment + repository .env + validated defaults
    -> Settings / get_settings()
    -> app, worker, migration, and service configuration
```

At the HTTP boundary:

```text
incoming X-Request-ID or generated req_* ID
    -> request.state.request_id
    -> route result or raised exception
    -> standardized ErrorResponse + echoed X-Request-ID
```

`app.main.create_app()` installs the request-ID middleware and exception handlers,
stores settings in application state, and includes routers that advertise the same
error model. `DailyRunGate` is separately composed into startup maintenance; it is
not a scheduler or a distributed lock.

Chat checkpoint maintenance retains each live conversation's whole thread.
`langgraph_checkpoint_cleanup_batch_size` (default 100, maximum 1,000) bounds
orphan thread candidates per startup sweep; there is no chat checkpoint age
setting. `checkpoint_retention.py` lists only thread IDs from the saver tables,
rechecks missing conversation ownership under `ChatMutationAuthority`, and calls
the lifespan saver's `adelete_thread()` once per candidate. It does not inspect
checkpoint payloads, prune branches, or remove delta ancestors from live chats.
Failed candidates are logged and leave other candidates eligible for cleanup;
a later startup can retry remaining orphans. Normal deletion commits the
conversation lifecycle independently of this best-effort checkpoint cleanup.

The sweep starts in the cancellable background maintenance task after saver
startup, and is skipped when the saver is unavailable. SQL history reads never
wait for it. Document-ingestion processing checkpoints keep their separate
`processing_checkpoint_retention_hours` policy and maintenance service.

## Usage

Import the concrete contract from its module. Use `Settings` when explicitly
constructing or testing a configured component, and `get_settings()` when the
process-wide cached snapshot is appropriate. Services should receive the resolved
settings object rather than repeatedly reinterpret environment variables.

`LlmTaskRouter.resolve_route()` is the task-selection and LLM routing boundary.
Persisted selections and current model rows remain authoritative; safe environment
metadata is considered only for a genuinely rowless legacy route, so a broken
registry selection never silently falls back. Agent chat reads `LLM_MODEL`,
`LLM_API_KEY`, `LLM_PROVIDER`, `LLM_BASE_URL`, and optional
`LLM_REASONING_EFFORT`; statement extraction reads their `APP_EXTRACTION_LLM_*`
counterparts. Both paths read `LLM_RETRIES_AFTER_INITIAL` (default `2`, allowed
range `0` through `10`) for ordinary library retries and the chat stream's bounded
pre-output retry gate. Registry connection API keys are encrypted at
rest using the required Fernet key in `LLM_SECRET_ENCRYPTION_KEY`. Provision the
same key for API, workers, and Alembic migrations, and rotate provider API keys via
the connection endpoint rather than changing that storage-encryption key.

Define a domain API failure by subclassing the closest `AppError` status family and
setting a stable `code` and default `message`. Routes should advertise shared errors
with `error_response_metadata`; runtime translation remains centralized in the
registered handlers. Use `require_request_id()` only after middleware execution and
`get_request_id()` at boundaries that may run earlier.

## Key invariants

- `Settings` field names are the environment-variable contract. Values load from the
  repository-root `.env` by default, unknown keys are ignored, and validation must
  reject inconsistent values such as an OCR hard limit not exceeding its soft limit.
- `get_settings()` is cached for the process lifetime. Tests or tools that mutate
  configuration after first access must explicitly clear that cache; tests commonly
  pass `_env_file=None` to avoid reading the developer's `.env`.
- `AppError` is reserved for client-safe messages and JSON-serializable details.
  Unexpected exceptions are logged but return only the generic internal-error body.
- Every handler-generated error contains the same request ID in the JSON body and
  `X-Request-ID` response header. Validation failures expose bounded issue metadata,
  not FastAPI's default `detail` envelope.
- Middleware trims a nonblank incoming request ID and otherwise creates a `req_*`
  identifier. `require_request_id()` fails if middleware did not establish the
  request state instead of silently breaking correlation.
- `DailyRunGate` records only the latest supplied date, and only after the guarded
  operation returns a non-`None` result. Failures and unsuccessful `None` results
  remain retryable, and callers own calendar semantics; coordination applies only
  within one process.
- `ORMModel` changes only Pydantic attribute loading; ownership and validation of
  concrete API fields remain in each domain schema.
