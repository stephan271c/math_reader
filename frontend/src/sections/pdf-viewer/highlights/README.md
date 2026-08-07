# PDF Viewer Highlights

This directory manages temporary PDF highlight annotations used for citation
focus, selection previews, and selected-thread geometry. It translates
validated PDF regions into inert EmbedPDF annotations, tracks those annotations
by viewer document and logical owner, and removes or restores them as the viewer
lifecycle changes.

The subsystem sits between chat/selection features and the PDF adapter. Region
normalization and geometry helpers live in `lib/pdf/highlights`; document
identity and opening are provided by the surrounding PDF viewer runtimes; user
annotation persistence belongs to `annotations/`. These highlights are visual
UI state, not saved document annotations.

## Structure

- `pdf-viewer-highlight-runtime.tsx`: composition entry point. It binds project
  documents, viewer identity, adapter ports, and the public and internal React
  contexts.
- `active-thread-selection-highlight-runtime.tsx` and its controller: drain the
  bounded relational selection query, merge it with optimistic geometry from
  the active submission handoff, acknowledge durable replacements, clear before
  every scope replacement, and fence late thread/range results.
- `transient-highlight-controller.ts`: stateful lifecycle coordinator for
  owner-scoped inventories, focus commands, document cleanup, and rollback.
- `transient-highlights.ts`: annotation construction, owner-key definitions,
  and the fixed styling and metadata that identify transient highlights.
- `use-transient-highlights.ts`: keeps one controller instance synchronized
  with React lifetime, adapter ports, identity resolution, and open documents.
- `use-document-highlight-actions.ts`: citation-focused facade that converts
  controller failures into user-visible notifications.
- `ensure-backend-document-open.ts`: resolves a backend document from the
  current project before asking the adapter to open it.

The colocated tests exercise the controller as the primary behavioral unit,
especially owner isolation, rollback, focus races, and document cleanup.

## How it works

1. A caller supplies a backend or viewer document and drawable PDF regions.
2. Regions are grouped by page and converted into one highlight annotation per
   page, retaining individual segment rectangles inside the page-wide bounds.
3. `TransientHighlightController` replaces only the requested owner's
   inventory through the adapter's synchronous create/purge port.
4. Citation focus additionally ensures the backend document is open, resolves
   and activates its viewer document, installs the citation-owned highlight,
   and scrolls to the first usable region or fallback page.
5. Document close, runtime disposal, adapter replacement, or an explicit clear
   purges tracked annotations. Structured autosave excludes them by their
   `custom.transient` marker without mutating the visible viewer state.

## Usage

Application code should normally consume `usePdfViewerHighlights()` from the
parent `pdf-viewer-highlight-context.tsx`. Its supported facade highlights
backend-document regions, clears a specific owner, and reserves citation focus
so that a newer command can invalidate older asynchronous work.

Selection resolution uses `usePdfViewerHighlightRuntime()` for owner-scoped
replacement. New callers should use the public facade unless they participate
in that viewer-runtime lifecycle.

Owner keys and standard contents come from `transient-highlights.ts`. Use a
stable owner for a replaceable visual concern, and a distinct
`pendingSelectionHighlightOwnerKey(entryId)` for each pending selection.

## Key invariants

- Inventories are isolated by viewer document and branded owner key. Replacing
  or clearing one owner must not disturb another owner's highlights.
- A replacement first purges the previous owner inventory. Partial creation is
  rolled back, and any annotation that could not be purged remains tracked so
  later cleanup can retry truthfully.
- Transient annotations keep the Math Reader source metadata and inert flags;
  annotation export filters their marker so snapshots contain only persistent
  user annotations.
- Citation focus is latest-command-wins. Any asynchronous continuation must
  recheck its reservation before activating, annotating, scrolling, or
  reporting a failure.
- Active-thread selection highlights have their own branded owner. They never
  replace citation focus or pending-selection inventories, and their transient
  metadata keeps them outside native annotation autosave and editing.
