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
