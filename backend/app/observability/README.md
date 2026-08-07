# Observability

This package provides the shared telemetry boundary for the API process,
Celery document-pipeline tasks, fine-grained pipeline stages, and LLM calls. It
standardizes correlation, structured diagnostic events, timing, log rendering,
optional diagnostic persistence, and normalized usage accounting.

Domain modules still own the meaning of their events and the fields safe to
record. This package does not own application state, pipeline decisions,
provider response payloads, analytics queries, or a public observability API.
Telemetry records refer to domain objects by stable identifiers rather than
duplicating domain data.

## Structure

- `contracts.py`: immutable correlation, diagnostic, and LLM-usage contracts,
  including JSON and numeric validation.
- `logging.py`: idempotent first-party logging setup and correlation formatting
  for `app` and `doc_processing` loggers.
- `diagnostics.py`: log-first `DiagnosticRecorder` with optional direct or
  caller-session persistence.
- `models.py`: ORM rows for ephemeral generic diagnostics and normalized LLM
  token, cost, latency, outcome, and correlation data.
- `middleware.py`: HTTP duration headers/logs and diagnostic recording for slow
  or failed requests.
- `pipeline.py`: Celery enqueue and task-lifecycle correlation, detail policy,
  and outcome-preserving wrappers.
- `stage_recorder.py`: reusable stage event naming, detail filtering, timing,
  field ownership, and exception-status policy.
- `llm_usage.py`: best-effort persistence of normalized LLM usage without raw
  provider payloads.
- `maintenance.py`: retention pruning for persisted diagnostic rows only.
- `timing.py`: the canonical elapsed-millisecond conversion.

## How it works

```text
domain emitter -> typed contract + CorrelationSnapshot
               -> policy wrapper / recorder
               -> structured first-party log
               -> optional diagnostic or LLM-usage row
```

`DiagnosticRecorder` always emits the diagnostic log, then persists the same
event only when configured. Request middleware, task lifecycle helpers, and
stage recorders decide which events to create and add duration or execution
context before calling it. LLM integrations use `LlmUsageTelemetry` observers
and `NormalizedLlmUsageRecorder` so accounting stays separate from generic
diagnostic payloads.

The FastAPI factory configures logging, installs one `DiagnosticRecorder` on
app state, and registers request timing middleware. Celery process setup also
configures logging; task helpers open task-safe sessions when diagnostic rows
are enabled. When diagnostic persistence and retention are enabled, startup
maintenance removes expired `ObservabilityEvent` rows.

## Usage

Construct `CorrelationSnapshot` at request, task, or domain boundaries and
propagate it rather than rebuilding identifiers at each nested call. Emit
generic events as `DiagnosticEvent` through `DiagnosticRecorder`; request code
can obtain the app-owned recorder with `require_diagnostic_recorder`.

Use `run_pipeline_task_lifecycle` for whole Celery tasks and
`PipelineStageRecorder` or `run_observed_stage` for finer pipeline operations.
Use `NormalizedLlmUsageRecorder` for token/cost accounting. Application code
should not insert `ObservabilityEvent` or `LlmUsageEvent` directly.

## Key invariants

- `CORRELATION_FIELDS` is the shared vocabulary across logs, diagnostic JSON,
  and normalized usage columns. UUID and string identities are validated.
- Diagnostic field trees must contain detached, finite, JSON-compatible values;
  stage callers cannot override reserved identity/status fields.
- Diagnostics are log-first. Disabled persistence must not open a database
  session, and a persistence failure must not replace the observed domain
  outcome.
- In-session diagnostics flush caller state before their nested transaction so
  domain flush errors remain domain errors; telemetry SQL failures are isolated.
- Pipeline detail `off` preserves the wrapped operation without lifecycle
  events, `standard` omits attempted/started events, and `verbose` includes
  them. Wrappers return or re-raise the operation's original result.
- Celery lifecycle diagnostics require a task ID and propagate the parent HTTP
  request ID from the publication header.
- Ordinary HTTP requests receive timing and a process-time header; only slow or
  failed requests become generic diagnostic events.
- LLM token counts, duration, and cost are non-negative and internally
  consistent. Raw provider responses are not retained, and error text is
  bounded before persistence.
- Diagnostic retention requires a timezone-aware cutoff, deletes only expired
  generic diagnostics, and never prunes normalized LLM usage.
