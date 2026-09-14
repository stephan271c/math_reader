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
- `checkpoint_history.py` validates SQL-selected references and reads native
  reconstructed state. `checkpoint_forking.py` seeds independent destination
  state while remapping copied SQL message identities.
- `compaction.py` configures a request-local Deep Agents summarizer for the
  admitted model. Native summary events select the model-visible history,
  while the raw message log and archived history files remain checkpointed.
- `checkpoint_retention.py` lists a bounded batch of orphan thread IDs and uses
  the saver to delete each whole thread after rechecking SQL ownership.
- `tool/` owns the model-visible, project-scoped document tools and their source
  artifacts; see its README for the tool boundary and extension rules.
- `project_files/` implements Deep Agents backends over application data. The
  composite backend routes `/documents/` to read-only PDF Markdown,
  `/notes/` to durable project Markdown artifacts, and `/external/` to enabled
  source readers. Its default `StateBackend` keeps framework working files and
  offloaded conversation context in checkpoints, outside the visible artifact
  collection. Automatic tool-result eviction is disabled to preserve structured
  results and evidence identity.

## How it works

1. FastAPI startup calls `start_pdf_chat_agent()`, which opens the configured
   saver, compiles the graph, and stores the agent and checkpoint adapters on
   `app.state` for the same lifespan.
2. `ChatRunService` prepares a normalized `PdfTurnAgentInput`. Admission creates
   an empty native `START` staging checkpoint before applying the input at
   `START`. This gives sibling attempts separate delta-write parents while
   preserving native snapshot cadence. New and unanswered humans record the
   returned input checkpoint ID before provider work; successful structural
   replacements select their winning input checkpoint during settlement.
3. The streaming layer invokes `PdfChatAgent.astream(None, ...)` from that exact
   input checkpoint with a fresh assistant-run identity. The adapter resolves one
   model for that run before LangGraph begins model/tool rounds.
4. `create_deep_agent` provides `ls`, `read_file`, `write_file`, `edit_file`,
   alongside the four application search tools. `tool_contract.py` centralizes
   model-facing descriptions and input guidance; the application harness profile
   disables default subagents. Typed locations resolve PDF pages and headings.
   Middleware selects the admitted model on every round, repairs tool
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
the runtime and focused tests. Provider adapters, middleware helpers, and the
internal graph compiler are implementation details rather than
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
  must end in an assistant message. SQL selects the preceding accepted assistant
  as the replay base; an explicit absent base means a clean root. No application
  parent traversal or raw checkpoint reconstruction is used.
- Messages and internal files use the framework's default
  delta channels. Exact `aget_state` reads reconstruct intermediate checkpoints;
  existing full-value conversations reopen through built-in compatibility.
  Snapshot cadence, writes, and serialization remain framework-owned.
- Every attempt starts from an input checkpoint containing its exact
  model-visible messages. The human row selects the current canonical input;
  retries and answered regeneration reuse that checkpoint and become sibling
  branches. Older answered turns without an input pointer reconstruct their
  input from the completed history; success saves a pointer for future replay.
  Historical unanswered humans without this native pointer fail closed on Retry
  and Edit.
- The all-zero checkpoint ID is a reserved clean-root selector, not a stored
  canonical checkpoint. Omitting a checkpoint ID means LangGraph's raw latest
  state and must not substitute for SQL-selected canonical history.
- Live SQL conversations retain their complete checkpoint namespaces, including
  abandoned attempts. There is no live-history TTL or per-checkpoint pruning.
  Chat and project deletion attempt whole-thread saver removal after the existing
  execution/mutation boundary. The daily bounded sweep retries orphan namespaces
  left by failed cleanup; it never changes live history or ingestion maintenance.
- Forks seed the selected reconstructed conversation state and working files in
  a distinct namespace. Source deletion and saver restart leave them usable.
  Native summary events and their archive-file identity are copied through the
  model writer because the input writer excludes private state fields.
  Copied turns are inherited context without local replay pointers; the final
  seed supports another fork, and new destination turns support normal editing,
  retries, and regeneration. Project `/notes/` artifacts remain independent of
  both source and destination checkpoint lifetimes.
- Provider streams retry transient failures only before usable content,
  reasoning, or tool-call output is emitted. Once output begins, retrying could
  duplicate a logical model round and is therefore forbidden.
- Safety tools are registered for internal recovery but hidden from the model.
  Repeated-call accounting derives from the current invocation's messages, so
  retries start fresh.
- Deep Agents 0.7.13 was selected against current Context7 documentation and the
  published package, and is locked with the existing LangChain dependencies.
  Its middleware replacement-by-name keeps a single tool-call repair handler.
  The default fixed-model summarization slot is reserved; a request-local native
  `SummarizationMiddleware` runs after routing and external-source authorization.
  It uses `keep=("tokens", 8000)` for recent user, assistant, and tool messages,
  preceded by the summary and the unchanged application base instructions.
  Complete oversized tool groups are summarized together; generated PDF context
  stays with its human message. The configured compaction threshold remains
  application-owned, with native model-profile defaults when it is unavailable.
  Summary generation uses the admitted model, a 4096-token output bound and a
  60-second timeout. Native history offloading writes to the composite backend's
  internal `StateBackend`. Raw tool results and citation artifacts remain intact
  for UI/history consumers; overflow clipping changes only the model projection.
  No host filesystem backend, execution, deletion, or glob tool is installed.
  Model-visible writes and edits are limited to user-requested `/notes/` artifacts.
  Ordinary answers stay in chat; PDF questions start with semantic retrieval, and
  contiguous reading follows only when more context is useful. See `tool/README.md`
  for the full routing and typed-location contract.


## Development data after contract changes

Chat payload discriminators and the unused delegation model setting were removed
in place; payload versions and the current database baseline were not incremented.
Frontend API artifacts were regenerated from the current backend schema. There is
no compatibility reader for obsolete local chat data.

This repository has no dedicated development reset wrapper. If an existing local
database contains obsolete chat/tool settings, stop the development application
and recreate only its database through the existing Compose PostgreSQL service,
then apply the current bootstrap. These manual commands **delete all local Math
Reader database contents**; they are never run automatically:

```sh
docker compose exec postgres dropdb --force -U postgres math_reader
docker compose exec postgres createdb -U postgres math_reader
cd backend
source .venv/bin/activate
uv run alembic upgrade head
```

Use the configured development database connection for the bootstrap; do not run
this against a database whose contents need to be retained.
