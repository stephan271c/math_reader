# Chat Run Coordination

This package owns admission and process-local coordination for PDF chat runs. It
turns validated submit, edit, and regenerate requests into immutable
`PreparedChatRun` snapshots, commits preparation-side state, and retains one
bounded assistant producer independently of HTTP reader lifetimes.

The package does not build or execute the LangGraph agent, define the durable chat
schema, or map model events to the UI stream. Those responsibilities live in
`../agent`, the parent chat repository and context packages, and `../streaming`.

## Structure

- `commands.py` and `agent_runtime.py`: immutable service inputs projected from
  admitted HTTP payloads, including per-run model overrides. Submit commands own
  new selections; Edit commands deliberately preserve the stored turn selections.
- `service.py`: the main preparation boundary for new turns, edits, and
  regeneration. It selects canonical checkpoint ancestry and returns a detached
  `PreparedChatRun`.
- `turn_context.py` and `current_pdf.py`: resolve checkpoint-relative document
  facts, the live workspace PDF, and new-turn generated context. Replay input
  is read from checkpoint messages.
- `document_loader.py`, `selection_admission.py`, `mentioned_statements.py`, and
  `message_metadata.py`: load one transaction-consistent document catalog and
  admit trusted selections, statement mentions, and human-message metadata.
- `regeneration.py` and `replacement.py`: validate the latest canonical target
  and describe or apply atomic edit/regeneration settlement.
- `mutation.py`: serializes short chat mutations and commits preparation with a
  fresh session.
- `execution.py`: holds the narrow first-wins durable-commit and retained-delivery
  outcome contract shared by the producer and streaming persistence boundary.
- `retained.py`: owns one lifecycle task per run, a bounded replay ledger,
  disposable readers, generation-based observation waits, cancellation, one
  destructive-admission gate, and shutdown.

The package root intentionally exports nothing. Route-level callers import the
specific service and lifecycle interfaces they need.

## How it works

1. `chat.routes` validates an HTTP request and projects it into a typed command.
2. `RetainedChatRunManager.start()` reserves the thread, then delegates preparation
   to `ChatMutationAuthority.prepare_stream()`.
3. `ChatRunService` validates the thread and any workspace state against project
   documents, resolves turn context, persists command-owned preparation state,
   and chooses an empty, clean-root, or exact canonical checkpoint base.
4. The mutation authority commits before the retained manager publishes the
   initial reader and starts iterating the streaming producer.
5. For the first ordinary Submit only, admission starts a separately tracked,
   best-effort title request after the human commit. It resolves current title
   configuration through a fresh read-only SQL session and runs independently of
   the assistant. One 60-second cleanup bound covers discovery, configured-route
   and exact admitted-chat-route attempts, and the conditional write. The request
   sends at most the first 5,000 trimmed characters, uses non-streaming output
   capped at 64 tokens, and otherwise keeps the provisional title.
6. On successful agent completion, `chat.streaming.persistence` applies any
   replacement plan and writes the canonical assistant and checkpoint reference
   in one fresh transaction. The retained manager then publishes terminal bytes
   and releases active ownership.

## Usage

Routes should use `ChatRunService.prepare_new_run_for_streaming()`,
`prepare_edit_for_streaming()`, or
`prepare_regeneration_for_streaming_target()` only inside the preparation callback
passed to `RetainedChatRunManager.start()`. The manager, mutation authority,
agent, and checkpoint-history adapter are lifespan-owned objects obtained from
FastAPI `app.state` through their `get_*` helpers.

Consumers resume an active stream through `RetainedChatRunManager.resume()` and
must close the returned `RetainedChatRunReader`. Thread/project Delete uses the
manager's thin context managers to hold one global admission gate through
matching-run quiescence and canonical SQL mutation. Fork holds the same gate
through source validation and its authoritative copy. Checkpoint cleanup runs
best effort after that gate and the mutation authority are released.
`apply_replacement_plan()` is intended for the assistant persistence
transaction, not for route-time mutation.

Observation responses sample the manager generation around the canonical SQL
revision, emit the resulting complete state, then wait on the manager condition
for a different generation before resampling. The manager retains no observer
queue, subscriber registry, or disconnect cleanup state.

## Key invariants

- Correctness assumes one trusted user and exactly one chat-serving API process.
  The mutation lock and retained-run indexes do not coordinate independent
  processes or database writers.
- Preparation commits any command-owned state before provider execution. For a
  new submission this includes workspace state, the human message and anchors,
  its LangGraph input-checkpoint ID, and the canonical revision. Edit and
  regeneration transcript replacements stay deferred until a successful
  assistant commit.
- SQL messages plus validated human-input and assistant-output checkpoint
  references are durable truth.
  Active indexes and buffered UI-stream bytes are bounded, process-local replay
  conveniences and disappear on restart.
- New threads persist a provisional title with `chat_title_source=fallback`.
  Generated titles replace it only while that marker still wins, and a manual
  rename always changes the marker to `manual`, even when the text is unchanged.
  Neither title mutation advances the canonical transcript revision.
- Initial-title tasks have a separate bounded process-local registry. Assistant
  completion and Stop never await or cancel them; thread/project deletion and
  shutdown cancel and settle applicable title writers. A successful conditional
  write advances only the private observation generation so the frontend refreshes
  the thread list at the same canonical transcript revision. Manual rename wins.
- At most one active run may own a thread. Different threads can progress
  concurrently, subject to global active-run and retained-byte limits.
- New reservations briefly take the destructive-admission gate. Delete and Fork
  hold it through their stable SQL boundary without cancelling unrelated active
  producers; the gate is always acquired before the manager condition.
- Retry and answered regeneration invoke the human-owned input checkpoint with
  `None`, preserving the same input pointer across attempts and rerunning the
  full agent turn. Earlier assistant and tool output from that turn is not
  replayed. An edit selects its new input checkpoint in the same transaction as
  the successful assistant replacement.
  Older answered turns without an input pointer reconstruct their input from
  the accepted answer once; successful settlement saves the new pointer for
  subsequent regeneration. An existing but invalid pointer rejects regeneration
  instead of falling back to reconstruction.
  Historical unanswered humans without a native input pointer cannot be retried
  or edited; those operations fail closed instead of inferring input from failed
  assistant branches.
- Edit commands do not accept selection input; they preserve the target human
  turn's compact product attachment while replaying checkpoint-owned context.
- Edit or regeneration replacement is planned during preparation but applied
  atomically with successful assistant persistence, including message deletion,
  human updates, and compact attachment changes.
- Reader disconnect, resume, or cancellation does not own the provider task.
  Cancellation may stop execution only before the durable assistant commit wins.

Edit and Regenerate share `resolve_live_turn_context`, which returns the current
PDF, document baseline, and runtime override as `PreparedPdfChatContext` directly.
Their model input remains checkpoint-selected replay; only new-turn context
construction produces generated context drafts and checkpoint context facts.
