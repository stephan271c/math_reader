# Research Chat

This directory owns the user-facing research chat surface in the reader
workspace. It combines the active project and thread, captured PDF workspace
state, pending selections and chat quotations, assistant settings, and the chat runtime into the
conversation panel developers interact with.

Backend chat APIs, canonical thread/cache models, workspace routing, selection
resolution, and PDF navigation live elsewhere. The child `runtime`, `citations`,
and `thread` directories own their respective persistence, source-projection,
and rich-message concerns; this level coordinates them.

## Structure

- `chat-panel.tsx`: primary UI entry point. It assembles the header, message
  viewport, attachment badges, and composer, and coordinates submit,
  new-thread, fork, and display-setting behavior.
- `chat-composer.tsx` and `chat-header.tsx`: top-level conversation controls,
  including send/stop readiness, reasoning and tool visibility, and new-chat
  creation.
- `attachments/`: shared optional-comment editor and aggregate review badges,
  plus PDF source geometry/navigation adapters.
- `annotations/`: previous-response selection capture, exact transcript ranges,
  draft source markers, and scroll-to-quotation editing.
  Artifact quotations and comments survive source deletion; missing sources have
  no viewer or markers, while their captured text remains editable and sendable.
- `messages/`: assistant-ui thread traversal and action admission. It maps
  runtime messages to role-specific renderers and owns edit, retry, reload, and
  the single thread-level activity indicator.
- `run/`: small bridges from application settings and the live reader surface
  into the immutable context captured for each chat action.
- `runtime/`: project-scoped thread identity, persistence, streaming,
  resumability, and canonical-history coordination. See its README.
- `citations/`: validation and projection of assistant source metadata into
  stable citation targets. See its README.
- `thread/`: rich Markdown and role-specific message presentation, including
  tool calls and PDF highlight interactions. See its README.

Tests are colocated with the relevant UI, bridge, runtime, citation, and
presentation modules.

## How it works

1. The workspace mounts `ChatRuntimeProvider` and `ChatSurfaceProvider`, then
   renders `ChatPanel` beside the PDF viewer.
2. `ChatPanel` reads the visible project/thread scope. Before a send or
   edit, it captures the matching reader workspace plus current agent settings;
   a new send also captures ready PDF selections and chat quotations with their
   saved comments. Prompt and unchecked comment buffers persist locally in the
   draft's scope until matching admission.
3. The runtime admits the action, creates or reuses the appropriate thread,
   sends the captured context to the backend, and exposes parser and backend
   activity through assistant-ui.
4. `MessageList` dispatches typed user and assistant messages to `thread/`.
   Citation controls produced by `citations/` can hydrate a target and ask the
   PDF viewer to open or highlight its source.
5. Settled canonical history replaces transient streamed presentation. Fork and
   new-chat actions also publish cache updates and route through workspace
   navigation.

```text
PDF workspace + selections + chat quotations + settings
                 |
             ChatPanel -> chat runtime -> backend thread/stream APIs
                 |             |
                 +-> MessageList -> thread rendering -> PDF highlights
```

## Usage

Render `ChatPanel` as the workspace chat pane. The application wiring must place
it beneath the workspace scope/navigation, chat runtime, selection, and PDF
viewer providers used by `WorkspaceRuntime`; `ReaderWorkspace` is the canonical
consumer.

Use `ChatSurfaceProvider` and its registration hook to expose a synchronous
workspace snapshot and readiness state to chat controls. Use
`useMathReaderChatRuntime()` for application-level draft, submit, and stop
actions. Most message, citation, and stream modules are narrower implementation
boundaries and should be imported directly rather than through a barrel.

## Key invariants

- A send requires an active project and a ready workspace capture whose scope
  still matches the initiating project and thread. Scope changes must not
  attach one workspace's state to another thread.
- Resolving selections and an unready reader block submission. Prepared text
  and selections survive pre-dispatch rejection or retirement and are consumed
  only after matching backend admission; optimistic selection highlights remain
  owned by the handoff until durable rows replace them.
- Edit, retry, and reload actions are admitted only while the thread is idle;
  displayed running state combines assistant parser state with backend runtime
  observation.
- New drafts and forks go through workspace navigation. Forking requires a
  canonical thread and a workspace capture that still matches the source scope.
- Assistant activity is expanded while a run is active and remounts collapsed
  when the canonical response settles. Tool activity remains visible inside that
  disclosure; each reasoning part has its own closed disclosure.
