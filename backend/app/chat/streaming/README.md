# Chat Streaming

This package turns one prepared PDF-chat run into typed AI SDK UI Message Stream
events and a canonical persisted assistant message. It is the boundary between
LangGraph's provider-facing stream shapes, application-owned tool and message
contracts, browser-visible SSE chunks, and the durable transcript.

Run admission, replay buffering, Stop, destructive gating, and process lifecycle
belong to `app.chat.runs.retained`. HTTP request validation and response routing
belong to `app.chat.routes`; agent construction, tools, and checkpoint production
belong to `app.chat.agent`. This package consumes those services but does not
choose a model or prepare a user turn.

## Structure

- `response.py` is the orchestration entry point. `stream_chat_run` invokes the
  prepared agent, maps its events, resolves the completed checkpoint, commits
  the assistant, and emits final metadata. `ReaderStreamingResponse` owns
  cleanup of a disposable retained-stream reader.
- `langchain_adapter.py` normalizes supported LangGraph `messages` and `updates`
  shapes into application text/reasoning parts and LangChain messages. It keeps
  internal system and tool-step content out of the user-visible text stream.
- `mapper.py` merges token deltas and tool updates into one ordered sequence of
  typed chunks while assembling the replayable assistant UI parts.
- `tool_parts.py` validates tool input/output pairing and known source artifacts,
  tracks each tool-call lifecycle, and projects admitted results into transport
  chunks and durable data parts.
- `protocol.py` defines the discriminated chunk models and their exact
  camelCase SSE serialization, including the terminal `[DONE]` encoding used by
  the retained-run layer.
- `persistence.py` atomically applies any replacement plan, appends statement
  mention annotations, writes the assistant with its canonical checkpoint, and
  advances the thread revision.

The package root intentionally exports nothing; callers import the owning
module explicitly.

## How it works

1. `app.chat.routes.stream_chat_response` prepares a run and gives
   `stream_chat_run` to the process-owned retained-run manager as its producer.
2. The producer emits a `start` chunk, invokes the agent with both `updates` and
   `messages` stream modes, and passes every raw event through
   `StreamEventMapper`.
3. Message deltas open, extend, and close text or reasoning parts. Update
   messages register tool calls, validate outputs and artifacts, emit structured
   source chunks, and update the shared live/durable UI-part order.
4. Once all live parts are closed, the mapper seals a `CompletedAssistant`.
   Checkpoint history must then return the canonical checkpoint produced by
   that same turn and assistant run.
5. Persistence commits the assistant and any annotations. Only afterward does
   the producer emit post-commit metadata and a successful finish chunk; the
   retained manager serializes and buffers the chunks for initial or resumed
   readers.

## Usage

Route code should call `stream_chat_run` through `RetainedChatRunManager.start`
and return its reader with `ReaderStreamingResponse` and
`ui_message_stream_headers()`. The initial reader begins at cursor zero. Resume
routes create another `ReaderStreamingResponse` around the manager-owned replay
reader and expose suffix-only continuation after the last confirmed complete
SSE-event boundary.

`StreamChunk` models and `encode_ui_sse_chunk()` are the supported transport
contract used by the retained-run layer. The adapter, mapper state, tool ledger,
and persistence helpers are internal stages; callers should not assemble a
parallel streaming pipeline from them.

## Key invariants

- Every emitted SSE payload originates from a typed `StreamChunk`; extra fields,
  Python field spellings for aliased inputs, and malformed source geometry fail
  at the protocol boundary.
- Text and reasoning lifecycles are balanced and ordered with tool and durable
  data parts. Live assembly and SQL persistence use the same meaningful part
  sequence; a completed assistant is immutable and contains only finalized,
  non-empty content parts.
- A tool-call ID is admitted once, and its output must match the registered tool
  name. Tool inputs, known outputs, and citation artifacts are validated before
  they are streamed or persisted; unsupported tool inputs are rejected.
- `read_source` admits one compact output and a source-specific artifact:
  `kind: project` retains PDF geometry and line-range display data, while
  `kind: external` retains article evidence and arXiv acquisition provenance.
  Both use the sole `tool-read_source` lifecycle part. Existing project and
  external data-part types preserve navigation, citation previews, and snapshot
  references through storage and Fork without retaining a second reader schema.
- The assistant message ID is shared by the start chunk, stream metadata,
  correlation context, checkpoint producer identity, and durable SQL row.
- Canonical persistence requires checkpoint, turn, and producing assistant IDs
  to agree. The assistant write, annotations, replacement, revision advance,
  and thread touch share one database transaction.
- Cancellation before the durable commit leaves no partial assistant. Once the
  shielded commit wins, the run settles as completed even if reader delivery or
  terminal-byte publication is interrupted.
- Closing an HTTP response detaches only its reader; producer ownership and
  replay retention remain with `RetainedChatRunManager`.
