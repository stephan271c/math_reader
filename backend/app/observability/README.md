# Observability

This package is the application boundary for structured operational logs.
Product SQL does not retain diagnostic or LLM-usage events.

`DiagnosticRecorder` projects one bounded diagnostic intent into one structured
log containing the event, correlation, outcome, and duration when available.
Free-form messages and arbitrary diagnostic field bags are not part of the
contract. Unexpected
internal defects include their ordinary traceback and causal chain; expected
application, validation, stale-resource, unavailable-provider, cancellation,
and policy outcomes remain stack-free. User-facing pipeline progress remains
in pipeline state.

The local-development launcher adds its validated `run_id` and a bounded
process component to the outer first-party log context. Those process values
are formatter-only context: they are not diagnostic event fields or product
records.

`NormalizedLlmUsageRecorder` emits one safe `llm.usage` log per call, containing
the operation, outcome, correlation, and all available normalized usage fields:
`input_tokens`, `cached_input_tokens`, `output_tokens`, `reasoning_tokens`,
`total_tokens`, `duration_ms`, and `cost`. Token counts and durations are JSON
numbers; cost is an exact decimal string. Missing values are omitted and explicit
zeros are preserved. Provider/model names, prompts, outputs, and raw provider
payloads are never log values.

Diagnostic events never carry prompts, assistant or reasoning text, document
text, tool-result bodies, request/response payloads, credentials, database URLs,
or local-variable frame dumps.

The same structured events reach terminal output and retained log files. Separate
`metric=` counter increments and duration observations are no longer emitted.
Consumers of the old metric records must instead count the corresponding events,
aggregate their `duration_ms` values, and sum the LLM usage fields. Count events by
event/operation and outcome, keeping correlation IDs out of aggregate dimensions.
Stage counts include retries and do not represent unique document counts.

Derived aggregates cover only emitted, collected events: log levels, pipeline
detail settings, retention, and collection loss affect completeness. This package
does not maintain or export independent aggregate metrics.

All telemetry emission is best effort. Sink failures are reported and swallowed
so diagnostics cannot replace a domain operation's result or exception.

Provider-neutral LLM usage metrics and observer contracts live in
`doc_processing.llm_io.telemetry`. This package adds application correlation and
records diagnostics and usage logs. The shared elapsed-time helper lives
in `doc_processing.timing`.
