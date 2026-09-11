# LLM routing ownership

The registry keeps routing facts explicit and separate:

- a provider connection owns the protocol-neutral base API URL and encrypted key;
- one revisioned capability snapshot owns supported protocols, the preferred current
  protocol, reasoning controls, and the exact source revisions that contributed them;
- the model row's `api_protocol` and `capability_hints` columns are an atomically
  synchronized cache of that snapshot, not independent authorities;
- a task selection owns which configured model a task uses; and
- the chat model factory owns construction of the matching provider adapter.

`title_generation` is an optional task selection. When absent, initial conversation
titles inherit the exact route admitted for that chat turn, including its resolved
protocol and reasoning controls. When configured, the title route is attempted first
and the admitted chat route is the one fallback; identical provider/model identities
are deduplicated. Unlike chat and statement extraction, title generation has no
environment-default route of its own. Deleting its task selection is idempotent and
restores inheritance. The settings UI keeps a now-unavailable configured route visible
so it can still be reset, and discloses that up to the first 5,000 characters of the
initial message may be sent to a different provider when an override is selected.

Runtime code never infers a model protocol from its URL, provider hostname, display
name, or model ID. `ChatLiteLLM` remains the Chat Completions path. `ChatOpenAI`
owns the OpenAI Responses request, message, tool, and stream translation; application
code consumes only its standardized LangChain messages and chunks.

Live discovery publishes one complete bounded membership observation independently
of capability enrichment. Display names are retained with those identities, while
protocol, reasoning, pricing, modality, and context facts may remain sparse. A
failure to enrich one identity cannot add, remove, or retain membership, and a
successful empty membership is distinct from no successful observation. Protocol
resolution is a separate application boundary: exact provider-specific metadata,
explicit remote facts, provider policy, and safe bundled metadata contribute positive
support evidence. Support is a set, so a model can support both Chat Completions and
Responses while one deterministic preference resolves each new run. Only after those
sources are exhausted does an OpenAI-compatible route receive a provisional Chat
Completions preference. Discovery does not send generation requests per listed model.
One pure resolver owns that precedence across discovery publication, catalog
projection, and configured and environment routing. A connection-scoped
manual validation wins for a manual row; otherwise live or published facts precede
provider policy, bundled facts, and the provisional fallback. Membership is checked
before this capability resolution and is never inferred from its result.
Supported enrichment contributes normal capability facts. Missing, omitted, or
failed enrichment remains unknown and may reach the bounded provisional Chat
fallback, while an explicit unsupported-adapter result remains visible membership
with no fabricated execution capability and fails at capability-dependent admission.
Recognized non-generation entries in LiteLLM's bundled metadata are likewise terminal
negative evidence; complete absence from that metadata remains unknown. A saved
connection's current observation is checked before live-only enrichment or fallback,
so an explicit negative survives process-cache loss. A genuinely environment-only
route has no such saved authority and retains best-effort live enrichment plus the
bounded unknown-model fallback.

The API protocol is also part of checkpoint-history compatibility. A continuation
that changes between Chat Completions and Responses is lowered to portable
LangChain text, reasoning summaries, tool calls, and tool results before invocation;
provider-native response items and continuation IDs are never reused across that
boundary. Version-one execution references without a protocol mean
`chat_completions`, the only protocol supported when that metadata was introduced.

Statement extraction and agent chat admit either protocol and delegate invocation to
the shared protocol-neutral execution boundary. Environment defaults use the same
current capability resolver as configured models; safe published metadata and explicit
provider policy precede the bounded provisional Chat fallback. An unsupported rowless
default must be configured through model settings instead of guessing a protocol.

Non-streaming requests outside queued statement extraction receive the bounded `LLM_RETRIES_AFTER_INITIAL`
setting (default `2`) and delegates failure classification and backoff to its one
owning library. OpenAI-client-backed LiteLLM adapters receive SDK-owned `max_retries`;
custom-HTTP adapters receive wrapper-owned `num_retries` with the provider-client
layer disabled. No application retry-policy mapping overrides LiteLLM's decision.
The Responses adapter configures the OpenAI client directly. Queued statement
extraction disables both library retry layers and uses Redis-coordinated admission
and application-owned retries; see `app/ingestion/README.md` for recovery policy.
Streaming disables both
LiteLLM retry layers and retains only the application-owned pre-output gate,
which may retry setup or iteration failure before any text, reasoning, tool call, or
other usable chunk is exposed. A structured protocol correction starts one alternate
leg with its own full policy; it does not share an attempt budget with the first leg.
After alternate success, chat installs the corrected model and execution provenance
for later rounds in that run. Extraction updates its shared run-local client so later
chunks start with the working protocol; concurrent chunks already in flight may
finish through either protocol. A later run starts again from configured or published
authority.

Queued statement-extraction identity includes the admitted API protocol, reasoning-
control kind, and effort alongside the symbolic provider/model pair and chunk limit.
Workers resolve current credentials but invoke those captured execution semantics
without consulting current capability defaults or supported-option lists. Already
admitted work therefore remains unchanged if the current model row changes or is
deleted. Only the current closed payload shape is supported; obsolete queued work
without the complete capture fails at task admission and is repaired by retrying
extraction under the current application version.

Successful statement publication projects the actual protocol set from all completed
chunks into the document's bounded `statement_extraction_protocol` provenance field
before temporary checkpoints and the captured reference are cleared. The values are
Chat Completions, Responses, or an explicit mixed result; legacy incomplete checkpoint
sets make no claim.

LangGraph checkpoints retain the framework messages required for replay. The
independent durable product transcript is the versioned ordered parts document in
`app.chat.message_parts`; SQL does not store raw provider responses, LangChain
objects, or frontend runtime parts. The model factory feeds either adapter's
LangChain output through that same product-part boundary.

## Catalog and selection ownership

- `LlmRegistryService` owns provider presentation, connection and catalog
  publication, model CRUD, and model-context configuration;
- `LlmTaskRouter` owns task-selection reads and writes plus current, rowless
  environment, captured-worker, and chat-context route resolution, including
  lazy context-preference materialization for admitted routes;
- route authority is selected once: a captured concrete protocol wins for admitted
  work, otherwise current revisioned capabilities choose the preferred protocol;
- the discovery-overlay V1 codec stores complete connection-scoped membership, a
  sparse positive capability list, bounded explicitly unsupported model IDs, and the
  latest successful refresh time in one document and one publish transaction; `NULL`
  means no successful observation while an encoded empty membership is authoritative;
  reads decode that observation once per operation and reuse its membership,
  capabilities, and unsupported identities. Earlier observation versions are unsupported;
- application provider descriptors are the sole configuration-policy authority:
  they own catalog strategy, live-discovery and manual-model admission,
  credential fields, default URL, adapter family, and presentation order;
- `catalog_strategy` alone decides whether a provider participates in the bundled
  LiteLLM projection; `litellm_provider` only maps the provider name after that
  strategy selects LiteLLM ownership;
- before a connection's first successful live observation, the installed LiteLLM
  version supplies the quiet bundled fallback: identity, protocol, output limit,
  estimated per-token costs, and modalities;
- OpenCode Zen publishes its complete live `/models` membership even when the
  independently ETag-revalidated models.dev projection is missing or unavailable;
  exact model IDs join the two sources only for optional adapter and bounded effort
  enrichment. Muse Spark therefore prefers Responses and exposes its published effort
  choices when that metadata is available without making it membership authority;
- endpoint-specific presentation priorities promote the expected plan models without
  changing authoritative live membership. Z.ai's Coding Plan models therefore appear
  first while every identity returned by its `/models` endpoint remains selectable;
  its separate general endpoint retains ordinary alphabetical presentation;
- after a complete successful observation, its exact IDs own current membership for
  every non-manual live-discovery connection. LiteLLM and provider-specific catalogs
  enrich intersecting IDs but cannot restore an ID absent for that connection. The
  observation remains one bounded versioned document rather than materializing a
  database row per remote model;
- manual model entries own explicit user identity and display name; their capabilities
  are validated against a secret-safe identity of the normalized effective invocation
  URL and sealed credential. Stored overrides and descriptor defaults use the same
  trailing-slash-normalized URL rule, so a spelling-only slash edit retains discovery
  and capability authority while a host, port, scheme, or meaningful path change
  revalidates before publishing a changed enabled route;
- sparse model enablement owns picker inclusion, while connection state and current
  live membership gate every catalog, route-option, and new-admission read. Models,
  selections, and context preferences missing from current membership remain durable
  for history but are unavailable to new work;
- enabling a model snapshots synchronized revisioned capabilities into the durable
  cache; successful catalog publication replaces protocol and reasoning facts together;
- exact structured endpoint mismatches may select the alternate protocol once before
  usable output, but that successful correction remains execution state for the
  current run and never rewrites catalog observations or model-row capability caches;
- task selections retain their symbolic provider/model identity independently of
  current availability; and
- route resolution captures the immutable invocation snapshot used by a run.

The frontend discovery and model-toggle mutations own cache publication. After
connection persistence, the frontend refreshes models once. It also refreshes a
selected connected provider automatically when its observation is absent, predates
refresh timestamps, or is more than 24 hours old. A discovery failure leaves the
saved connection and its prior complete observation intact. Discovery and
model-toggle mutations use their captured provider identity for canonical provider,
connection, model, route-option, and task-selection cache convergence; discovery
never publishes the returned page-zero catalog directly into a filtered or paginated
key.

The `llm_providers` row remains a durable relational identity. Its historical
adapter, default-URL, and discovery-capability columns are legacy seed data and are
not read as current policy. Live-discovery descriptors are bound to their adapters
once at process import, so a missing static registration fails before requests are
served. Aggregate route options use one enabled-model read, one provider-identity
read, and one enabled-connection read; each distinct provider credential is opened
once and reused for every enabled model under that provider.

Catalog reads never create context-preference rows. Context lookup and explicit
context overrides remain a separate sparse runtime concern. Estimated catalog costs
are informative LiteLLM metadata, not account-specific or billing-authoritative.

For a retained database with obsolete discovery cache documents, explicitly invalidate
those caches once before running the current application, then refresh the affected
providers through Settings. The current schema is V1 with `membership`, `admissions`,
and `unsupported_model_ids`; `refreshed_at` is optional for observations without a
known refresh timestamp. This is a cache rebuild, not a normal-read compatibility path:

```sql
UPDATE llm_provider_connections
SET discovery_overlay_json = NULL
WHERE discovery_overlay_json IS NOT NULL
  AND (discovery_overlay_json->>'schema_version' IS DISTINCT FROM '1'
       OR NOT (discovery_overlay_json::jsonb ? 'unsupported_model_ids'));
```
