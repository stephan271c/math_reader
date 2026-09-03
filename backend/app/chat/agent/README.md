# PDF Chat Agent

This package owns the application boundary around the checkpointed LangGraph agent
that answers questions about project PDFs. It turns prepared turns into graph
inputs, selects a model, registers tools and safety middleware, and exposes
validated checkpoint history for replay and forking.

Chat request admission, SQL transcript persistence, retained stream lifecycle, and
UI stream mapping live in `chat.runs`, `chat.streaming`, and the parent `chat`
package. Context preparation, document ingestion, retrieval, and statement
indexes are dependencies, not responsibilities of this package.

## Structure

- `pdf_chat.py` is the graph-construction boundary. Its narrow `PdfChatAgent`
  protocol installs the run-owned model, tools, safety middleware, checkpoint
  saver, and model-call observability.
- `runtime.py` starts one agent, checkpoint-history reader, and checkpoint
  forker for the FastAPI lifespan. `checkpointer.py` owns the PostgreSQL-backed
  runtime saver and an explicit process-local memory saver used by focused tests.
- `turn_input.py`, `input_types.py`, and `prompt.py` convert prepared chat
  context into the message shape accepted by the graph and define only the
  cross-tool evidence and citation policy.
- `chat_model.py`, `zai_chat_model.py`, and `provider_retry.py` resolve per-run
  provider settings, adapt LiteLLM/OpenRouter/Z.ai differences, preserve tool
  and reasoning messages, and bound transient retries.
- `tool_call_safety.py` limits model and tool rounds, returns bounded correction
  messages for unavailable tool names, canonicalizes effective call arguments,
  repairs interrupted tool-call history, and stops repeated-call loops.
- `runtime_config.py` defines the versioned checkpoint namespace and constructs
  LangGraph configuration with application thread, turn, and assistant IDs.
- The `checkpoint_*` modules validate canonical chains, select replay bases,
  delete thread history, and copy a validated ancestry prefix into a fork while
  remapping message IDs.
- `tool/` owns the model-visible, project-scoped document tools and their source
  artifacts; see its README for the tool boundary and extension rules.

## How it works

1. FastAPI startup calls `start_pdf_chat_agent()`, which opens the configured
   saver, compiles the graph, and stores the agent and checkpoint adapters on
   `app.state` for the same lifespan.
2. `ChatRunService` prepares a normalized `PdfTurnAgentInput`. The initial turn
   stores the base PDF prompt in checkpointed messages; later turns append only
   generated context and the current human message.
3. The streaming layer invokes `PdfChatAgent.astream()` with a namespaced
   `pdf_chat_agent_config()` and required `PdfChatModelCallContext`. The adapter
   resolves one model for that run before LangGraph begins model/tool rounds.
4. Middleware selects that model on every round, exposes only application
   tools, repairs recoverable tool history, applies run limits, and records
   correlated model-call observability. Tool implementations authorize and
   query project documents through the `tool` package.
5. After successful streaming, SQL persistence records the assistant and its
   exact canonical checkpoint reference. Replay, regeneration, deletion, and
   forking then use the checkpoint adapters here rather than treating the
   saver's raw latest checkpoint as canonical truth.

## Usage

Production routes should obtain the lifespan-owned interfaces through
`get_pdf_chat_agent()`, `get_pdf_chat_checkpoint_history()`, and
`get_pdf_chat_checkpoint_forker()` in `runtime.py`. Run preparation uses
`build_pdf_turn_agent_input()`; streaming uses `pdf_chat_agent_config()` to
choose a clean root or an exact canonical base.

`create_pdf_chat_agent()` is the explicit infrastructure-level builder used by
the runtime and focused tests. Provider adapters, middleware helpers, ancestry
parsers, and the internal graph compiler are implementation details rather than
alternate route-level entry points. The package root intentionally exports
nothing.

## Key invariants

- Every invocation requires admitted model-call context, including project and
  correlation identities. A concrete model is resolved once per invocation and
  reused across that run's model/tool rounds; credentials remain run-owned.
- The base system prompt is inserted only on the initial checkpoint branch.
  Generated context for later turns is a separate system message so replay does
  not duplicate the base prompt.
- Checkpoints are isolated by the versioned PDF-chat namespace. Canonical heads
  must match the SQL-selected checkpoint, turn, and producing assistant IDs and
  must end in an assistant message; malformed or cyclic ancestry fails closed.
- The all-zero checkpoint ID is a reserved clean-root selector, not a stored
  canonical checkpoint. Omitting a checkpoint ID means LangGraph's raw latest
  state and must not substitute for SQL-selected canonical history.
- Provider streams retry transient failures only before usable content,
  reasoning, or tool-call output is emitted. Once output begins, retrying could
  duplicate a logical model round and is therefore forbidden.
- Safety tools are registered for internal recovery but hidden from the model.
  Repeated-call tracking is process-local and relies on chat runs being
  serialized per thread by the retained-run manager.
