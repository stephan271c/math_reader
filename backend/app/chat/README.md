# PDF Chat

This package implements project-scoped PDF conversations from HTTP admission to
durable history. It owns chat threads and messages, per-thread PDF workspace
state, context preparation, checkpointed agent execution, resumable UI
streaming, edit/regeneration semantics, and conversation forks.

Project membership, ingestion/alignment, retrieval indexes, and the browser UI
belong elsewhere. Chat consumes them for grounding without owning their
pipelines or exposing provider/LangGraph details in the HTTP contract.

## Structure

- `routes.py`, `schemas.py`, `exceptions.py`, and `correlation.py` define the
  FastAPI boundary for thread CRUD, history, observation, streaming, resume,
  stop, edit/regeneration, and fork requests.
- `models.py`, `repository.py`, `thread_workspace_state.py`, and
  `checkpoints.py` own SQL rows, transactions, canonical workspace metadata,
  transcript revisions, and the SQL-selected checkpoint identity.
- `assistant_payloads.py`, `public_metadata.py`, and
  `statement_mention_annotations.py` separate trusted internal assistant values
  from the closed history response.
- `forking.py` copies the visible transcript and seeds independent agent state;
  `observability.py` records correlated model usage and stream timing.
- `context/` owns immutable context facts, versioned metadata codecs, bounded
  prompt rendering, and replay snapshots.
- `runs/` admits submit/edit/regenerate actions, commits the human side of a
  turn, and owns process-local mutation and retained-run lifecycle.
- `agent/` builds the checkpointed PDF agent, resolves models, applies safety
  middleware, and provides project-document tools and checkpoint operations.
- `streaming/` maps agent events to the AI SDK SSE protocol and atomically
  persists the completed assistant.

## How it works

```text
HTTP request + workspace snapshot
    -> validate and prepare a durable human turn
    -> run checkpointed agent against project documents
    -> map typed events into a retained resumable SSE stream
    -> atomically persist assistant + canonical checkpoint
    -> project canonical SQL history through a public allowlist
```

`routes.py` converts validated requests into typed run commands and starts them
through the lifespan-owned `RetainedChatRunManager`. Preparation resolves
project membership, selections, current-PDF context, historical replay facts,
and the exact checkpoint base, then commits the human-side transaction before
provider execution begins.

The streaming producer invokes the agent, validates model/tool output, and
publishes typed SSE chunks. Successful completion writes the assistant,
replacement effects, annotations, canonical checkpoint reference, and thread
revision together. Reader disconnects only detach delivery; the retained
producer can continue and serve bounded replay to a resumed reader.
The initial reader starts at cursor zero; resume requests return only the suffix
after the last confirmed complete SSE-event boundary. Observation separately
reports current activity and canonical revision rather than replaying events.

History reads use one bounded keyset page whose messages and thread revision
come from the same SQL statement. Edits and regeneration target persisted turn
facts. Forks copy a visible SQL prefix and the reconstructed agent state at its
selected completed response. The new conversation has its own checkpoint thread,
so deleting the source cannot remove its messages or internal working files.
Project PDFs and saved Markdown remain shared project-owned documents.

A fork begins its execution history at that seed. Earlier inherited messages
remain readable context; their source checkpoint pointers are removed. The seed
supports continuation and another fork, while edit, retry, and regeneration apply
to turns executed in the new conversation. History exposes these capabilities so
the UI offers only available actions. A fork is published only after both its
state and transcript are saved; failure rolls back the new conversation and
attempts cleanup of its partial checkpoint thread.

## Usage

`app.api.router` mounts `routes.router`; `app.main` creates the mutation
authority and retained-run manager and starts the PDF agent for the ASGI
lifespan. Route handlers obtain these process-owned interfaces through their
`get_*` helpers and use `ChatRepository` inside caller-owned SQL transactions.

The supported external entry points are the HTTP routes. Internal services pass
typed commands, context values, assistant payloads, and checkpoint references
rather than reconstructing JSON or raw LangGraph configuration.

Dependencies include the application database, FastAPI, LangGraph/LangChain,
project documents and alignment, RAG, and the statement index. The browser
consumes AI SDK streams and closed public history.

## Key invariants

- Correctness currently assumes one trusted local user and one chat-serving API
  process. Mutation locks and active-run indexes are not cross-process fences.
- SQL messages plus validated human-input and assistant-output checkpoint
  references are durable truth; retained streams, active indexes, and replay
  bytes are bounded process-local state.
- Admission seeds an exact LangGraph input checkpoint before model execution.
  New and unanswered humans commit that ID immediately; successful edit or
  regeneration settlement moves the human's pointer to the winning branch.
  Assistant content becomes canonical only when its transcript mutation and
  output checkpoint identity commit together;
  cancellation before that point leaves no partial assistant.
- At most one active run owns a thread. New reservations hold the one
  process-local destructive-admission gate only through reservation. Delete
  holds it through matching-run quiescence and SQL commit; Fork holds it through
  source validation and the authoritative copy. Unrelated active producers
  continue, and best-effort checkpoint cleanup follows admission-gate and
  mutation-authority release.
- Workspace documents must belong to the thread project, the active document
  must be open, and persisted workspace/context shapes are explicitly
  versioned and decoded strictly.
- Internal assistant and replay metadata is never returned wholesale. Public
  history uses a closed projection so checkpoint and future private fields do
  not leak.

Canonical message-part hydration decodes the current stored DTOs once. History
projects those typed parts directly through the public allowlist; it does not
rebuild live assistant parts or repeat construction-time geometry and cross-part
admission. Supported writers allocate stable part IDs and admit annotation links
before SQL serialization. Structural decoding failures retain message identity.
New RAG sources require retrieval provenance at live admission and preserve it
in storage. Older stored sources may lack that metadata without blocking history
or Fork; see the [RAG provenance contract](../../../docs/rag-provenance-transition.md).
