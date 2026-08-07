# PDF Viewer Workspace Synchronization

This directory keeps the live multi-document PDF viewer aligned with the
workspace currently selected by the application. It translates route, project,
and thread workspace state into viewer operations, publishes the resulting
viewer state for chat capture, and surfaces recoverable hydration failures.

It does not own PDF rendering, document loading mechanics, viewer/backend ID
assignment, project-document fetching, routing, or thread persistence. Those
responsibilities remain in the viewer adapter and facade, workspace scope and
navigation layers, and chat runtime.

## Structure

- `pdf-viewer-workspace-runtime.tsx`: primary integration boundary. It reads the
  visible workspace scope, connects viewer and navigation ports, registers chat
  capture, and provides hydration failures to reader UI.
- `use-pdf-workspace-sync.ts`: selects the authoritative workspace source and
  coordinates hydration, project preference persistence, and threadless route
  synchronization.
- `use-project-document-hydration.ts` and
  `pdf-workspace-hydration-coordinator.ts`: derive a semantic hydration target
  and reconcile it against live viewer snapshots through ordered open, page
  restore, and activation operations.
- `use-project-workspace-persistence.ts` and
  `use-selected-document-ids-sync.ts`: publish post-hydration viewer changes to
  browser project preferences and, outside a thread, the route document IDs.
- `use-pdf-workspace-capture-registration.ts`: exposes a scope-checked, live
  workspace snapshot to chat submission only when the reader is ready.
- `pdf-workspace-hydration-failure-*`: the context contract and retry surface
  used by `pdf-viewer-center.tsx` when project loading or reconciliation fails.

## How it works

1. `PdfViewerWorkspaceRuntime` combines the visible API/project/thread scope
   with loaded project documents and the appropriate saved workspace.
2. Desired state comes from the selected thread workspace, or, when no thread
   is selected, from an explicit route document query before falling back to
   the persisted project preference.
3. The coordinator compares that target with current viewer truth, opens
   missing documents, restores the saved focus/page where required, and marks
   the exact target hydrated only after the operations are observable.
4. Once hydrated, viewer changes update project preferences. Threadless views
   also synchronize backend document IDs to the route.
5. A current, ready scope registers a lazy capture function so chat operations
   receive the viewer state at invocation time rather than a stale render-time
   snapshot.

Hydration failure -> failure context -> inline retry surface -> retry current target

## Usage

`PdfViewerProvider` mounts `PdfViewerWorkspaceRuntime` after the adapter,
upload, identity, highlight, annotation, and selection runtimes. Consumers
normally use that provider rather than calling synchronization hooks directly.

`PdfViewerCenter` is the supported UI consumer of
`usePdfWorkspaceHydrationFailure` and
`PdfWorkspaceHydrationFailureSurface`. The synchronization hooks and
coordinator are internal seams, with direct exports primarily supporting
focused tests.

The subsystem depends on `WorkspaceScope` for authoritative project and thread
inputs, `WorkspaceNavigation` for scoped route writes, the PDF document facade
for viewer commands and snapshots, the identity runtime for translating viewer
IDs to backend IDs, and the chat surface context for workspace capture.

## Key invariants

- Hydration is additive: it opens missing target documents without closing
  unrelated viewer tabs. An empty target therefore preserves current viewer
  state.
- Persistence, route synchronization, and chat capture remain gated until the
  current semantic target and visible scope are hydrated. This prevents stale
  viewer state from overwriting a replacement project or thread.
- A scope or target change aborts or retires obsolete work. Failed targets do
  not retry automatically; retry applies only while that exact target remains
  current.
- Persisted and routed workspace state uses backend document IDs. Route writes
  omit unresolved local previews and deduplicate resolved IDs; persisted state
  and chat captures additionally filter documents outside the loaded project.
- Selecting a thread changes the hydration source but does not continuously
  mutate that thread's saved snapshot. Live viewer changes still refresh the
  project-level preference; thread snapshots are captured by chat workflows.
