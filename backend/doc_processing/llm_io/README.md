# Shared LLM I/O

This package is the provider-facing LLM boundary shared by production statement
extraction and research inference. It turns caller-supplied provider settings into a
LiteLLM request, schedules independent jobs, normalizes completion envelopes, and
projects usage and cost data into provider-neutral telemetry shapes.

It does not validate extracted statement fields, own chunking or cache files, choose
research artifact paths, or persist accounting records. Those responsibilities live
in `doc_processing.extraction`, the research pipeline, and application observability
adapters respectively.

## Structure

- `client_config.py` validates credentials and reasoning effort, then produces the
  explicit provider, endpoint, timeout, request-body, and model-kwargs contract used
  by the transport.
- `litellm_client.py` lazily loads LiteLLM, sends one system/user request, applies the
  retry policy, converts the completion to a dictionary, and reports best-effort
  success or failure telemetry through an async usage observer.
- `jobs.py` loads required prompts and runs independent async workers with bounded
  concurrency, optional start/success delays, cooperative stop checks, ordered
  results, and orchestration-critical result callbacks.
- `payloads.py` extracts JSON from provider message text and normalizes either an
  explicit raw completion or an already-canonical artifact into the common envelope
  whose `response` field is a list.
- `usage.py` reads known provider and SDK token shapes, selects reported or calculated
  cost evidence, allowlists safe response metadata, and adapts complete usage totals
  to LangChain metadata.
- `__init__.py` lazily re-exports common client and payload helpers so importing the
  package root does not eagerly import provider runtimes.

## How it works

```text
provider settings + API key
    -> LiteLLMClientConfig
prompt + content + model
    -> send_llm_request -> completion dictionary
                         -> async usage telemetry callback
completion or canonical artifact
    -> payload normalization -> metadata + response list
```

`run_llm_jobs` wraps this flow for chunked extraction and reference-audit batches.
Worker exceptions become per-item `LLMJobResult` failures so callers can retain
partial work. A required result callback is part of orchestration instead: if it
fails, unscheduled or unfinished work is stopped and the callback exception escapes.

## Usage

Use `get_client` followed by `send_llm_request` for a live request. Production
extraction and research runners import `load_prompt_file` and `run_llm_jobs` directly
from `jobs`. Use `normalize_llm_payload` when admitting a generic serialized
completion envelope and the functions in `usage` only at provider/accounting adapter
boundaries.

The package root exposes the common transport and payload helpers, but scheduling and
usage utilities remain module-level APIs. `doc_processing.extraction.normalization`
adds the stricter statement schema after this package has parsed the provider
completion; callers must not treat generic payload normalization as statement
validation.

## Key invariants

- Credentials are supplied by the caller. Missing API keys and unsupported reasoning
  efforts fail before provider work begins.
- Z.AI routes receive `thinking` controls in `extra_body`; other supported routes use
  LiteLLM model kwargs only for enabled, non-default reasoning effort.
- Only rate limits, connection failures, and HTTP 5xx API errors receive exponential
  backoff. Non-retryable provider errors and local completion-conversion failures
  preserve their original exception.
- A usage observer must expose an async callback and is validated before the request.
  Accounting construction or storage failure is logged without changing provider
  success or replacing a provider exception; task cancellation still propagates.
- Raw provider completions are admitted only under `raw_completion`. Canonical
  artifacts require a list-valued `response`, so a bare provider completion with
  `choices` is not canonical. Current fields are projected directly; normalization
  does not maintain a denylist of historical wrapper names.
- Payload parsing may repair common invalid JSON escapes, but it does not repair the
  semantic response schema. Downstream owners remain responsible for entry fields.
- Job concurrency is clamped to at least one, result order follows input order, and
  callbacks run after releasing the worker semaphore. Callers needing serialized
  callbacks must provide that serialization themselves.
- Usage normalization preserves unavailable values as `None`; only complete required
  totals become LangChain `UsageMetadata`, and safe metadata projections exclude
  non-allowlisted provider fields.
