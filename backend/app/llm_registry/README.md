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

LangGraph checkpoints retain the framework messages required for replay. The
independent durable product transcript is the versioned ordered parts document in
`app.chat.message_parts`; SQL does not store raw provider responses, LangChain
objects, or frontend runtime parts. The model factory feeds either adapter's
LangChain output through that same product-part boundary.

## Catalog and selection ownership

- application provider descriptors own the admitted configuration shape,
  credential fields, default URL, adapter family, and presentation order;
- the installed LiteLLM version owns the immutable bundled baseline facts shown
  after a credential is saved: identity, protocol, output limit, estimated
  per-token costs, and modalities;
- optional live discovery owns one bounded, versioned observation on the provider
  connection and never replaces the bundled baseline or materializes a database
  row per remote model;
- manual model entries own explicit user identity, display name, and protocol;
- sparse model enablement owns picker inclusion, while connection state gates every
  catalog and route-option read;
- enabling a bundled model snapshots its protocol into the durable model row;
  migrations explicitly refresh that authority when the pinned baseline changes;
- task selections retain their symbolic provider/model identity independently of
  current availability; and
- route resolution captures the immutable invocation snapshot used by a run.

Catalog reads never create context-preference rows. Context lookup and explicit
context overrides remain a separate sparse runtime concern. Estimated catalog costs
are informative LiteLLM metadata, not account-specific or billing-authoritative.
