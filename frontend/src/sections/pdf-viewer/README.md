# PDF Viewer

This directory owns the reader's multi-document PDF subsystem. It integrates the
embedded viewer with project documents, local uploads, workspace restoration,
chat citations, text selection, and annotation persistence, then exposes narrow
React facades to the navigation, chat, and workspace UI.

PDF parsing and rendering belong to EmbedPDF behind `adapter/`. Server queries
and API types live in `hooks` and `lib/api`, route and project/thread scope live
in `sections/workspace`, and chat-context state lives in the selection and chat
providers. This directory coordinates those systems without redefining them.

## Structure

- `PdfViewerRuntime.tsx` is the composition entry point. `PdfViewerProvider`
  installs the adapter and the upload, identity, highlight, annotation,
  selection, workspace-sync, and geometry runtimes in dependency order.
- `pdf-viewer-center.tsx` is the visual entry point. It renders the EmbedPDF
  host, chat-anchor and selection overlays, the empty drop target, and workspace
  hydration recovery surface.
- `pdf-viewer-*-context.tsx` files are the supported document, upload,
  highlight, and geometry facades used by neighboring feature sections.
- `pdf-viewer-identity-runtime.tsx` combines live adapter state with local-upload
  mappings so features can translate between temporary/viewer IDs and backend
  document IDs.
- `pdf-chat-anchor-overlay.tsx`, `use-chat-anchor-positions.ts`, and
  `use-viewer-layout-observation.ts` position server-backed chat anchors over
  the active PDF while its viewport and DOM layout change.
- `adapter/` isolates EmbedPDF startup, capabilities, events, document state,
  and geometry behind application-facing ports.
- `upload/` owns local preview and backend-upload reconciliation; `workspace/`
  restores and captures multi-document workspace state.
- `highlights/`, `annotations/`, and `selection/` own transient citation
  highlights, structured native annotation autosave, and adding viewer selections to chat
  context respectively. Their READMEs document the detailed lifecycle rules.

Colocated tests cover the root viewer surface and shared geometry behavior;
each child subsystem keeps its focused tests beside its implementation.

## How it works

```text
workspace route and project data
             |
             v
PdfViewerProvider -> adapter state/events -> feature runtimes and public facades
             |                                      |
             v                                      v
      PdfViewerCenter <---------------- navigation and chat consumers
```

An open request reaches the adapter through the document or upload facade. The
adapter starts EmbedPDF on demand and publishes normalized viewer state and
capabilities. The identity runtime resolves that viewer state to backend
documents, including local previews that acquire a backend ID after upload.

Workspace synchronization opens and activates the desired documents and
restores pages before allowing current viewer state to be persisted or captured
for chat. Highlight, selection, and annotation runtimes consume adapter events
and capabilities for their independent lifecycles. The center renders the host
and overlays; geometry observers recompute overlay positions after scrolling,
resizing, or viewer DOM replacement.

The chat-anchor overlay converts the active one-based viewer page to a
zero-based backend index once and requests one contiguous nine-page window.
The window normally covers four page indexes on either side; near page zero it
shifts forward to keep all nine indexes available. Marker positioning continues
to observe the live viewport independently of query scope. Each anchored thread
renders one marker positioned from its frozen first selection's first page and
first rectangle.

The active-thread highlight runtime drains a separate bounded
thread/document/page query for that same window and merges those durable rows
with optimistic geometry from the active submission handoff. As durable rows
arrive it acknowledges the matching optimistic regions. It replaces one branded
transient owner, clears it synchronously on thread/project/document/range
changes, and never depends on complete chat-history hydration.

## Usage

The application mounts `PdfViewerProvider` inside the workspace, chat,
selection, and project-action providers, then renders `PdfViewerCenter` in the
middle reader column. The center is dynamically imported with server rendering
disabled because the embedded viewer requires browser APIs.

UI code should use `usePdfViewerDocument()`, `usePdfViewerUpload()`,
`usePdfViewerHighlights()`, or `usePdfViewerGeometry()` rather than reaching
into EmbedPDF or a child runtime. Navigation uses the document and upload
facades for its document list; chat uses the highlight facade for citation
focus. There is no directory barrel export, so consumers import the intended
entry module directly.

## Key invariants

- Provider order is architectural: adapter capabilities precede upload;
  identity depends on both; highlights precede annotation and selection; and
  workspace synchronization and geometry consume the assembled facades.
- Viewer document IDs are the live viewer key. Persisted workspace, server
  requests, chat anchors, and project data use backend document IDs. All
  crossings must go through the identity resolver, especially for local tabs.
- Geometry operations address viewer document IDs and may return no usable
  layout or capability. Overlay code must tolerate that absence and discard
  positions scoped to a previously active document.
- Chat-anchor completeness is local to the active nine-page window: backend
  responses stay bounded and cursor-paginated, but every page is drained before
  the overlay publishes its aggregate collection.
- Only the selected thread's submitted selections are highlighted. Stable
  anchors for other threads remain clickable, while their selection geometry
  is absent from the transient active-thread owner.
- A workspace hydration failure takes precedence over the empty state and makes
  the underlying viewer interaction layer inert until retry or scope change.
- Feature lifecycles are scope- and ownership-sensitive. Closing documents,
  changing project/API scope, or replacing an operation must make stale async
  completions and obsolete viewer events inert.
