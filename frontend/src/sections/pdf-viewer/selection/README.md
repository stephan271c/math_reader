# PDF Selection Context

This directory turns a native PDF text selection into optional context for the
next chat message. It owns the draft-to-pending-selection lifecycle, backend
resolution coordination, the viewer overlay that confirms the action, and
cleanup of the associated transient highlight.

Selection collection and limits live in `providers/selection`; viewer events
and native-selection capabilities come from the PDF adapter; highlight drawing
belongs to the highlights subsystem; and chat submission is handled by the chat
runtime. This subsystem coordinates those boundaries without owning them.

## Structure

- `pdf-viewer-selection-runtime.tsx` is the main integration point. It assembles
  adapter, workspace, identity, selection-provider, and highlight dependencies,
  registers the viewer event handler, and exposes the selection context.
- `selection-resolution-controller.ts` owns the imperative lifecycle for live
  drafts and independent backend-resolution attempts. It also enforces scope,
  document, revision, cancellation, and cleanup rules.
- `add-to-context-overlay.tsx` and `use-add-to-context-position.ts` render and
  position the action beside the current selection as the viewer scrolls or
  changes layout.
- `selection-resolution-controller.ts` also validates backend document identity
  and uses the shared helpers in `lib/pdf/selection.ts` to convert a resolved
  response into chat context and normalized highlight geometry.
- `pdf-viewer-selection-context.tsx` exposes the supported React interface for
  reading the draft, accepting/removing pending entries, and handing prepared
  entries to the active thread until backend admission settles.
- `use-pending-selection-document-cleanup.ts` removes entries after their viewer
  document and every open viewer mapping for the same backend document close.
- The focused tests and controller test support cover admission, resolution,
  failure fallback, scope changes, document lifecycle, and overlay positioning.

## How it works

```text
viewer selection end -> materialize active-document draft -> show overlay
user clicks Add     -> reserve pending chat entry -> clear native selection
                    -> resolve text/geometry on backend -> mark entry ready
                    -> install its owned transient highlight
```

Backend resolution improves the raw viewer text and may expand its highlight
regions. If resolution fails, returns a different document identity, or exceeds
the provider's resolved-text limit, the entry becomes ready with its safe raw
selection instead. Highlight failure is reported separately and does not
discard valid resolved text.

Removing an entry aborts its current resolution attempt, removes the provider
entry, and clears only that entry's highlight owner. Scope changes and document
closure use the same retirement path so late asynchronous results cannot update
the new workspace or a closed document.

When chat prepares a submission, ready entries move into a scope- and
submission-owned handoff without being removed. Their optimistic geometry stays
visible until matching backend admission removes the entries. Rejection or
retirement clears the handoff but keeps the entries available for retry; durable
active-thread highlight rows acknowledge optimistic regions as they arrive.

## Usage

`PdfViewerSelectionRuntime` is mounted by `PdfViewerProvider` inside the
adapter, identity, and highlight runtimes. `PdfViewerCenter` mounts
`AddToContextOverlay` over the viewer. The chat panel consumes
`usePdfViewerSelection()` to hand prepared entries to a submission; manual
removal and admission settlement also go through this facade so highlight,
handoff, and cancellation cleanup remain coupled to provider state.

The resolution controller and shared selection helpers are implementation seams
for the runtime and its tests. Callers should publish viewer selection events
through the adapter bridge rather than invoking controller methods directly.

## Key invariants

- A draft belongs to one active viewer document and one selection revision.
  Only an exact-revision action can consume it, and a revision is consumed at
  most once.
- A viewer-to-backend document mapping is required before a draft can enter chat
  context. Unsynced local PDFs keep a draft and show guidance instead of
  creating a pending entry.
- Each resolution attempt is owned by its API URL, project, pending-entry ID,
  and open document. Results from aborted or stale attempts are inert.
- Backend results must identify the backend document that was requested before
  their text or geometry can replace the raw selection.
- Ready pending entries can survive chat-thread changes and controller teardown;
  active attempts are retired on teardown, and the provider resets at the
  API/project scope boundary.
