# Observability

This package is the application boundary for structured operational logs and
aggregate metrics. Product SQL does not retain diagnostic or LLM-usage events.

`DiagnosticRecorder` projects one bounded diagnostic intent into a structured
log and low-cardinality operation, duration, and aggregate-safe completed/total
pipeline-progress histogram observations
metrics. Free-form messages, diagnostic field values, exception messages, and
tracebacks are deliberately excluded from diagnostic logs. Correlation values
are present only in logs and never become metric labels.

`NormalizedLlmUsageRecorder` emits one safe usage log plus call, duration,
token, and cost metrics. Its only labels are the bounded operation and outcome;
provider/model names, request and domain identifiers, prompts, outputs, and raw
provider payloads are never labels or log values.

`MetricSink` is the minimal deployment adapter. The default sink renders
validated metric samples as structured first-party logs for collection by the
runtime log pipeline. A deployment can inject another sink without changing
domain emitters.

All telemetry emission is best effort. Sink failures are reported and swallowed
so diagnostics cannot replace a domain operation's result or exception.
