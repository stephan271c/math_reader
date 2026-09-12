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
- `checkpoint_retention.py` owns bounded PostgreSQL-table retention for expired
  abandoned execution branches and delayed orphan-namespace reconciliation.
- The `checkpoint_*` modules validate canonical chains, select replay bases,
  delete thread history, and copy a validated ancestry prefix into a fork while
  remapping message IDs.
- `tool/` owns the model-visible, project-scoped document tools and their source
  artifacts; see its README for the tool boundary and extension rules.
- `project_files/` implements Deep Agents backends over application data. The
  composite backend routes `/documents/` to read-only PDF Markdown,
  `/notes/` to durable project Markdown artifacts, and `/external/` to enabled
  source readers. Its default `StateBackend` keeps framework working files and
  offloaded tool results in checkpoints, outside the visible artifact collection.

## How it works

1. FastAPI startup calls `start_pdf_chat_agent()`, which opens the configured
   saver, compiles the graph, and stores the agent and checkpoint adapters on
   `app.state` for the same lifespan.
2. `ChatRunService` prepares a normalized `PdfTurnAgentInput`. Admission applies
   it at LangGraph `START` with `aupdate_state`; new and unanswered humans record
   the returned checkpoint ID before provider work, while successful structural
   replacements select their winning input checkpoint during settlement.
3. The streaming layer invokes `PdfChatAgent.astream(None, ...)` from that exact
   input checkpoint with a fresh assistant-run identity. The adapter resolves one
   model for that run before LangGraph begins model/tool rounds.
4. `create_deep_agent` provides `ls`, `read_file`, `write_file`, `edit_file`,
   `grep`, and subagent delegation alongside application retrieval and discovery
   tools. Middleware selects the admitted model on every round, repairs tool
   history, applies run limits, and records correlated model-call observability.
   Document and external backends authorize reads at execution time; note writes
   commit independently of chat completion.
5. After successful streaming, SQL persistence records the assistant and its
   exact canonical checkpoint reference. Replay, regeneration, deletion, and
   forking then use the checkpoint adapters here rather than treating the
   saver's raw latest checkpoint as canonical truth.

## Usage

Production routes should obtain the lifespan-owned interfaces through
`get_pdf_chat_agent()`, `get_pdf_chat_checkpoint_history()`, and
`get_pdf_chat_checkpoint_forker()` in `runtime.py`. Run preparation uses
   `build_pdf_turn_agent_input()`; admission uses
   `pdf_chat_turn_input_config()` to create the pre-model boundary, and streaming
   uses `pdf_chat_agent_config()` to invoke that exact checkpoint.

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
  `checkpoint_state.py` retains full message and working-file snapshots instead
  of the framework's default delta channels, preserving the existing replay and
  fork readers and compatibility with already stored conversations.
- Every attempt starts from an input checkpoint containing its exact
  model-visible messages. The human row selects the current canonical input;
  explicit retries reuse that checkpoint and become sibling branches rather
  than descendants of a failed attempt. Historical unanswered humans without
  this native pointer fail closed on Retry and Edit.
- The all-zero checkpoint ID is a reserved clean-root selector, not a stored
  canonical checkpoint. Omitting a checkpoint ID means LangGraph's raw latest
  state and must not substitute for SQL-selected canonical history.
- LangGraph persistence has no implicit TTL. Every SQL-selected assistant head
  and its replay ancestry remain durable, as do all attempts descended from the
  current unanswered human turn. Execution branches that become unreachable
  after a successful retry, regeneration, or edit receive a configurable 30-day
  investigation window before bounded best-effort cleanup.
- Chat and project deletion still attempt immediate namespace removal. The daily
  retention sweep reconciles old namespaces left when that cleanup failed, while
  forked chats remain independent live histories and never expire their source.
- Provider streams retry transient failures only before usable content,
  reasoning, or tool-call output is emitted. Once output begins, retrying could
  duplicate a logical model round and is therefore forbidden.
- Safety tools are registered for internal recovery but hidden from the model.
  Repeated-call tracking is process-local and relies on chat runs being
  serialized per thread by the retained-run manager.
- Deep Agents 0.7.13 was selected against current Context7 documentation and the
  published package, and is locked with the existing LangChain dependencies.
  Its middleware replacement-by-name keeps a single tool-call repair handler.
  The framework summarization slot is disabled so application compaction still
  runs after model routing and external-source authorization. The explicit
  general-purpose subagent receives the same model routing, filesystem tool
  allowlist, compaction, and service restrictions. No host filesystem backend,
  execution, deletion, or glob tool is installed.
