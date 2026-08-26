# Workspace Feature Sections

This directory contains the frontend's workspace-scale feature modules. Together
they turn route, server, and browser state into the three-pane reading
experience: project navigation on the left, a multi-document PDF reader in the
center, and research chat on the right.

This layer owns feature composition, user-facing workflows, and the React
contexts that connect those workflows. Next.js request handling belongs in
`src/app`, page-level provider assembly belongs in `src/views`, shared controls
belong in `src/components`, and reusable query, API, and domain primitives live
in `src/hooks` and `src/lib`.

## Structure

- `workspace/`: the integration boundary. It derives shared project, thread,
  and document scope from the route, owns guarded navigation commands, and
  renders the resizable three-column shell.
- `navigation/`: the project, thread, document, and settings sidebar. It turns
  workspace presentation state into user actions while delegating route changes
  and mutations to their owning hooks and contexts.
- `pdf-viewer/`: the multi-document reader runtime and center pane. It adapts
  EmbedPDF and coordinates document identity, uploads, restored workspace
  state, selections, highlights, annotations, and overlay geometry.
- `chat/`: the conversation pane and chat runtime. It captures the current
  reader context, manages project-scoped thread sessions and streams, and
  renders messages, citations, and controls.

Each child directory has a README describing its entry points and lifecycle
rules. Tests are generally colocated with the feature or focused child
subsystem they exercise.

## How it works

```text
URL and server state
        |
        v
workspace scope + guarded navigation
        |
        +------> navigation sidebar
        +------> PDF viewer <---- selections/citations ----> chat
        +------> resizable three-pane workspace shell
```

`views/WorkspacePage/WorkspaceRuntime.tsx` assembles the application provider
stack. The workspace scope establishes route-derived identity first;
navigation and chat runtimes then consume it, followed by selection,
project-action, and PDF-viewer providers. `ReaderWorkspace` renders the three
feature surfaces beneath that stack.

The sections communicate through narrow contexts and semantic commands. For
example, navigation asks the PDF facade to open a document, chat captures a
scope-matched PDF workspace before a run, and citation controls request viewer
highlights. Route transitions go through workspace navigation so asynchronous
results cannot overwrite newer user intent.

## Usage

The supported application-level composition is `WorkspaceRuntime` in
`src/views/WorkspacePage`; feature code should not recreate its provider order.
Within that composition, the main visual entry point is
`workspace/reader-workspace.tsx`.

Import focused entry modules directly through the `@/sections/...` alias. There
is intentionally no directory-wide barrel: neighboring features use the
workspace hooks or the PDF, chat, and navigation facades they need rather than
depending on a broad shared surface. Child runtime modules remain internal
unless their README identifies a specific cross-feature contract.

## Key invariants

- Within the one configured backend, workspace identity is scoped by project,
  thread, and selected documents. Async work must verify that captured scope
  before publishing results or changing the route.
- Route state is authoritative for the visible workspace. Query data and
  persisted reader state become authoritative only after their matching scope
  is loaded and validated.
- Backend document IDs, live viewer document IDs, and local-upload identities
  are distinct; crossings go through the PDF viewer's identity facades.
- Chat sends, edits, forks, and citations consume a coherent reader snapshot;
  unready workspace state must not be attached to a different thread.
- Provider order is part of the runtime contract. Required hooks fail fast
  outside their matching provider; hooks explicitly named or documented as
  optional may return `null`, and presentation-only hooks may provide an idle
  fallback for isolated rendering.
