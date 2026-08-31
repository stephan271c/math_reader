# LLM routing ownership

The registry keeps routing facts explicit and separate:

- a provider connection owns the protocol-neutral base API URL and encrypted key;
- a provider model owns the admitted `chat_completions` or `responses` API protocol;
- a task selection owns which configured model a task uses; and
- the chat model factory owns construction of the matching provider adapter.

Runtime code never infers a model protocol from its URL, provider hostname, display
name, or model ID. `ChatLiteLLM` remains the Chat Completions path. `ChatOpenAI`
owns the OpenAI Responses request, message, tool, and stream translation; application
code consumes only its standardized LangChain messages and chunks.

The API protocol is also part of checkpoint-history compatibility. A continuation
that changes between Chat Completions and Responses is lowered to portable
LangChain text, reasoning summaries, tool calls, and tool results before invocation;
provider-native response items and continuation IDs are never reused across that
boundary. Version-one execution references without a protocol mean
`chat_completions`, the only protocol supported when that metadata was introduced.

Statement extraction currently invokes LiteLLM Chat Completions directly. Its task
selection admits only `chat_completions` models, and resolution rejects a stale
stored Responses selection with a validation error. Responses models remain valid
chat routes because chat delegates their invocation to `ChatOpenAI`.

Queued statement-extraction identity includes the admitted API protocol alongside
the symbolic provider/model pair, reasoning effort, and chunk limit. Workers require
that captured protocol to agree with any current matching model row. If the row was
deleted, the captured protocol still decides whether execution is supported; it is
never reinterpreted from provider or URL metadata. Only the current closed payload
shape is supported; obsolete queued work without a protocol fails at task admission
and is repaired by retrying extraction under the current application version.

LangGraph checkpoints retain the framework messages required for replay. The
independent durable product transcript is the versioned ordered parts document in
`app.chat.message_parts`; SQL does not store raw provider responses, LangChain
objects, or frontend runtime parts. The model factory feeds either adapter's
LangChain output through that same product-part boundary.

## Catalog and selection ownership

- application provider descriptors are the sole configuration-policy authority:
  they own catalog strategy, live-discovery and manual-model admission,
  credential fields, default URL, adapter family, and presentation order;
- `catalog_strategy` alone decides whether a provider participates in the bundled
  LiteLLM projection; `litellm_provider` only maps the provider name after that
  strategy selects LiteLLM ownership;
- the installed LiteLLM version owns the immutable bundled baseline facts shown
  after a credential is saved: identity, protocol, output limit, estimated
  per-token costs, and modalities;
- the backend provider connection owns optional live discovery's one bounded,
  versioned observation, which never replaces the bundled baseline or materializes
  a database row per remote model;
- manual model entries own explicit user identity, display name, and protocol;
- sparse model enablement owns picker inclusion, while connection state gates every
  catalog and route-option read;
- enabling a bundled model snapshots its protocol into the durable model row;
  migrations explicitly refresh that authority when the pinned baseline changes;
- task selections retain their symbolic provider/model identity independently of
  current availability; and
- route resolution captures the immutable invocation snapshot used by a run.

The frontend discovery and model-toggle mutations own cache publication. After
success each uses its captured provider identity to refresh that provider's complete
model-query family plus aggregate registry data. Discovery never publishes the
returned page-zero catalog directly into a filtered or paginated key. A later
provider selection cannot redirect the request or its explicit success target;
provider-root invalidation may harmlessly refresh other related provider queries as
part of eventual canonical cache convergence.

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
