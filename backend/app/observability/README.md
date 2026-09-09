# Observability

This package is the application boundary for structured operational logs and
aggregate metrics. Product SQL does not retain diagnostic or LLM-usage events.

`DiagnosticRecorder` projects one bounded diagnostic intent into a structured
log and low-cardinality operation and duration metrics. Free-form messages and
arbitrary diagnostic field bags are not part of the contract. Unexpected
internal defects include their ordinary traceback and causal chain; expected
application, validation, stale-resource, unavailable-provider, cancellation,
and policy outcomes remain stack-free. Correlation values are present only in
logs and never become metric labels. User-facing pipeline progress remains in pipeline state;
it is not repeatedly projected as misleading cumulative histograms.

The local-development launcher adds its validated `run_id` and a bounded
process component to the outer first-party log context. Those process values
are formatter-only context: they are not diagnostic event fields, metric
labels, or product records.

`NormalizedLlmUsageRecorder` emits one safe usage log plus call, duration,
token, and cost metrics. Its only labels are the bounded operation and outcome;
provider/model names, request and domain identifiers, prompts, outputs, and raw
provider payloads are never labels or log values.

Diagnostic events never carry prompts, assistant or reasoning text, document
text, tool-result bodies, request/response payloads, credentials, database URLs,
or local-variable frame dumps.

Validated metric samples are rendered directly as structured first-party logs
for collection by the runtime log pipeline. This is the single metric authority
for both API and worker processes.

All telemetry emission is best effort. Sink failures are reported and swallowed
so diagnostics cannot replace a domain operation's result or exception.

Provider-neutral LLM usage metrics and observer contracts live in
`doc_processing.llm_io.telemetry`. This package adds application correlation and
records diagnostics and aggregate metrics. The shared elapsed-time helper lives
in `doc_processing.timing`.
