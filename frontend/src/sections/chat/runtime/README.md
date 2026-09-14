# Chat Runtime

This directory owns the client-side runtime for project-scoped chat threads. It
connects assistant-ui to thread persistence, workspace context, backend stream
endpoints, and canonical message history while keeping a mounted thread bound
to the project and thread identity that created it within the one configured
application backend.

Message rendering, composer controls, selection capture, and workspace routing
live in neighboring `chat`, `pdf-viewer`, and `workspace` modules. Backend API
implementations and React Query cache primitives live under `lib` and `hooks`;
the runtime coordinates them rather than redefining them.

## Structure

- `chat-runtime-provider.tsx`: primary application boundary. It creates the
  assistant-ui thread-list runtime, exposes chat actions and presentation state,
  and wires navigation, ownership, cleanup, and per-thread runtimes together.
- `chat-runtime-coordinator.ts`, `thread-ownership.ts`, and
  `remote-thread-adapter.ts`: admit submissions and draft transitions, preserve
  local-to-canonical thread identity, and implement list/create/fetch/rename/
  delete operations with the corresponding cache updates.
- `per-thread-chat-runtime.ts`: owns one mounted thread's immutable scope,
  assistant-ui message repository, canonical history hydration, observation,
  and disposable stream readers. Saved-artifact receipts refresh project-owned
  list/detail caches as soon as they stream or arrive in canonical history,
  including when the response later stops or fails. Canonical idle observations
  also refresh the owning project's artifact caches in case a write committed
  before the response could retain or deliver its receipt.
- `resumable-chat-session.ts`, `resumable-chat.ts`, and
  `retained-stream-continuation.ts`: capture opaque stream capabilities, resume
  them after remount or connection loss, and feed one AI SDK parser with the
  initial reader followed by suffix-only continuations from confirmed complete
  SSE-event boundaries.
- `chat-thread-observation.ts` and `chat-thread-presentation.ts`: track the
  backend's current activity/revision snapshot and project connection state for
  the composer and message list.
- `chat-model-preference.ts`: orders saved `agent_chat` model/reasoning pairs
  across thread runtimes using the browser workspace's shared QueryClient.
- `stream-request.ts`: converts submit, edit, and regenerate actions plus their
  captured reader context into the backend stream contract.
- `session-chat-runtime.tsx`: indexes mounted readers so confirmed thread or
  project deletion can detach the exact affected runtimes.
- `*-test-support.*` files provide the HTTP, stream, and mounted-provider
  harnesses used by the colocated unit, integration, and contract tests.

## How it works

1. `ChatRuntimeProvider` derives the visible project/thread scope, uses the
   configured browser API transport, and gives assistant-ui a remote thread
   adapter plus one runtime hook per mounted thread.
2. A submit is admitted against the initiating local thread. A draft is first
   initialized with a captured workspace snapshot, promoted to its backend ID,
   and then appended with selections, settings, and workspace state.
   Prepared draft text and selection ownership remain recoverable through
   pre-dispatch failure; only backend admission consumes the matching handoff.
3. The per-thread transport sends the normalized action and captures the
   backend's resumable stream ID. The AI SDK parser consumes the cursor-zero
   initial reader, then any suffix-only continuation after the last confirmed
   complete SSE-event boundary, for immediate UI updates.
4. A separate observation stream reports backend activity and canonical
   revision. A newer revision cold-fetches one bounded newest history page,
   discards any older-page continuation, and replaces the ephemeral parser
   repository.

```text
workspace/chat UI -> provider + coordinator -> remote thread / stream APIs
                         |                         |
                         +<- observation + canonical history -+
```

## Usage

Mount `ChatRuntimeProvider` inside the workspace scope/navigation providers and
above components that use assistant-ui. Application chat controls should call
`useMathReaderChatRuntime()` for new-draft, submit, and stop actions, and
`useMathReaderChatThreadPresentation(localThreadId)` for backend activity and
reconnection presentation. These hooks require the provider, except the
presentation hook deliberately returns an idle fallback outside it for safe
rendering.

Deletion flows use `useSessionCleanup()` to detach readers
only after backend deletion is confirmed. Message actions use the exported run
context types and `regenerationRunConfig`; most other modules in this directory
are implementation details of the provider.

## Key invariants

- Chat model overrides and supported reasoning effort belong to each mounted
  thread. Saved defaults follow selection order across all runtimes sharing the
  browser workspace QueryClient, including project switches and provider or
  child-runtime remounts. Each queued write captures its model/reasoning pair;
  a failed write reports the existing error and lets the next choice save.
  This is an in-app ordering guarantee, without coordination across browser
  tabs or full page reloads. The live-model test lane keeps choices ephemeral.
- Draft thread ownership is scoped by project, and ready ownership includes the
  canonical thread identity. A ready local-to-canonical mapping cannot be
  reassigned, and draft promotion must pass through the initializing lifecycle
  with a stable creation token and workspace snapshot.
- A mounted per-thread runtime keeps its original owner scope even if the
  visible route changes. Async submission and initialization boundaries must
  reacquire the initiating thread and revalidate workspace scope.
- Parser completion, reader failure, and UI unmount do not determine backend
  lifecycle and do not issue Stop. Backend observation is authoritative for
  running/idle state; canonical history is authoritative for the settled
  transcript.
- A resumable capability addresses transient replay owned by the configured API
  process and is stored by canonical thread ID within that one backend.
  Unresolved drafts cannot read or overwrite it, and continuation starts at the
  last confirmed complete SSE-event boundary so the backend returns only the
  unconsumed suffix. API process restart or settlement retires replay; the
  canonical SQL transcript remains durable truth.
- Confirmed destructive actions detach only matching readers. Ordinary disposal
  leaves the capability available for a later remount.
