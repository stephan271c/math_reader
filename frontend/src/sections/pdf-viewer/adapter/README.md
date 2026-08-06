# PDF Viewer Adapter

This directory is the integration boundary between the reader and EmbedPDF. It
owns viewer startup, plugin capability discovery, document lifecycle commands,
and the normalized state and ports consumed by the rest of the PDF viewer.

Workspace hydration, upload persistence, selection resolution, annotation
autosave policy, and highlight ownership live in their neighboring feature
directories. Those features depend on this adapter instead of calling EmbedPDF
plugins directly.

## Structure

- `pdf-viewer-adapter-runtime.tsx` composes the adapter, event bridge, and
  capability-sliced React contexts. `PdfViewerAdapterRuntime` is the provider
  entry point used by `PdfViewerProvider`.
- `use-embedpdf-adapter.ts` coordinates startup, backend and local-buffer opens,
  scope cancellation, document controls, and the feature-specific adapter
  ports.
- `EmbedPdfViewerHost.tsx` is the rendering entry point. It mounts the configured
  EmbedPDF component only after an operation requests the viewer.
- `pdf-viewer-adapter-context.tsx`, `pdf-viewer-adapter-events.tsx`, and
  `types.ts` define the supported interfaces for downstream runtimes. The split
  contexts keep consumers subscribed only to the capabilities they use.
- `embedpdf-capabilities.ts`, `use-viewer-registry.ts`, and
  `embedpdf-viewer-config.ts` translate the plugin registry into typed
  capabilities, subscriptions, and application-specific viewer configuration.
- `embedpdf-page-color-mode.ts` owns the unsupported EmbedPDF 2.14.x open
  Shadow DOM compatibility boundary used for screen-only dark page rendering.
- `pdf-viewer-runtime-store.ts`, `use-viewer-documents.ts`, and
  `use-viewer-document-controls.ts` maintain the reader-facing document,
  ordering, activation, load-status, and current-page snapshot.
- The geometry and page-restore helpers adapt EmbedPDF layout, scroll, and
  viewport behavior into stable reader-facing operations.

Tests are colocated with the adapter code and cover startup, scope changes,
opening and closing, event translation, page restoration, capability fallbacks,
and immutable store behavior.

## How it works

1. A document open or hydration request asks `useEmbedPdfViewerStartup` for a
   ready document manager. The first request enables `EmbedPdfViewerHost`.
2. EmbedPDF reports its plugin registry through `onReady`. The adapter requires
   the document manager, records optional capabilities, and registers document,
   page, annotation, and selection listeners.
3. Open commands fetch a backend PDF buffer or read a local `File`, then pass the
   buffer to EmbedPDF. Concurrent backend opens for the same document and adapter
   run share one promise.
4. Manager events are normalized into an immutable runtime snapshot. React
   consumers receive that snapshot, imperative selectors, or narrow ports via
   the adapter contexts.
5. Annotation and selection events cross the event bridge to their feature
   runtimes, which own autosave and selection-resolution policy.
6. Explicit Close invokes the annotation runtime's registered flush operation
   before the document manager. A failed flush leaves the viewer document open.

## Usage

Mount `PdfViewerAdapterRuntime` above the other PDF viewer runtimes and render
`EmbedPdfViewerHost` beneath it. Feature code should use the appropriate
`usePdfAdapterDocument`, `usePdfAdapterGeometry`, `usePdfAdapterCurrent`,
`usePdfAdapterAnnotation`, `usePdfAdapterHighlight`, `usePdfAdapterUpload`, or
`usePdfAdapterSelection` hook rather than importing EmbedPDF capabilities.

Use `openBackendDocumentForHydration` only for workspace restoration that needs
a deadline, cancellation, and typed hydration failures. Interactive callers use
`openDocument` when the adapter should display its own error toast, or
`openBackendDocument` when the caller owns error handling. Local upload code
enters through `openLocalBuffer` with a temporary viewer document ID.

## Key invariants

- The document manager capability is required. Annotation, export, selection,
  scroll, and viewport capabilities are optional; their ports return `null` or
  `false`, or safely no-op, when the viewer cannot perform an operation.
- Viewer document IDs are the adapter-wide identity. Backend documents normally
  use their backend ID, while local previews use a temporary ID that remains
  stable through viewer load and upload reconciliation.
- Changing `apiUrl` or `projectId` invalidates the current run before descendant
  hydration effects execute, aborts owned work, removes subscriptions, and
  resets viewer state. Late work from an obsolete run must not update the new
  scope.
- Reader page numbers and EmbedPDF scroll commands are one-based. Selection and
  annotation regions use zero-based `pageIndex` values; scrolling a region
  converts the index explicitly.
- The geometry port exposes EmbedPDF's actual one-based visible page numbers
  from scroll metrics; consumers own any zero-based API conversion and bounded
  range policy.
- The runtime store publishes frozen snapshots and suppresses semantic no-op
  updates. Closing a document removes its document and current-page state in the
  same commit.
- Page restoration is not considered complete until viewer events confirm it;
  the workaround guards against EmbedPDF's delayed page-one event during mount.
- Application theme changes call the mounted container's `setTheme` method and
  do not remount the viewer. Dark PDF pages use a Shadow DOM CSS filter only on
  EmbedPDF's RenderLayer bitmap and TilingLayer tiles. Viewer UI, selection,
  search, annotations, stamps, signatures, saved PDF bytes, export, capture,
  and print output remain unfiltered and faithful to the original document.
  Whole-page inversion intentionally shifts colors in plots, photographs, and
  scanned pages; that screen-only distortion is accepted for this option-1
  night treatment and disappears immediately in light mode.
