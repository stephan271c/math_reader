# Observability

This package is the application boundary for structured operational logs and
aggregate metrics. Product SQL does not retain diagnostic or LLM-usage events.

`DiagnosticRecorder` projects one bounded diagnostic intent into a structured
log and low-cardinality operation and duration metrics. Free-form messages,
arbitrary diagnostic field bags, exception messages, and tracebacks are not
part of the contract. Correlation values are present only in logs and never
become metric labels. User-facing pipeline progress remains in pipeline state;
it is not repeatedly projected as misleading cumulative histograms.

`NormalizedLlmUsageRecorder` emits one safe usage log plus call, duration,
token, and cost metrics. Its only labels are the bounded operation and outcome;
provider/model names, request and domain identifiers, prompts, outputs, and raw
provider payloads are never labels or log values.

Validated metric samples are rendered directly as structured first-party logs
for collection by the runtime log pipeline. This is the single metric authority
for both API and worker processes.

All telemetry emission is best effort. Sink failures are reported and swallowed
so diagnostics cannot replace a domain operation's result or exception.
