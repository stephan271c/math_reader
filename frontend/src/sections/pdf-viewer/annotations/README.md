# PDF Annotation Autosave

This directory owns persistence orchestration for user-editable annotations in
the PDF viewer. It listens to EmbedPDF annotation events, serializes native
`AnnotationTransferItem` values after a short debounce, and saves a bounded,
revisioned JSON snapshot separately from the immutable source PDF.

## Persistence contract

EmbedPDF's symmetric `exportAnnotations()` and `importAnnotations()` format is
the viewer boundary. The application retains each exported annotation object
without a handwritten subtype allowlist. Stamp contexts are encoded as one
optional appearance object containing base64 bytes and an explicit
`application/pdf`, `image/png`, or `image/jpeg` MIME type. The backend validates
the encoded data, MIME magic bytes, item and geometry limits, aggregate decoded
appearance bytes, and the total request size before atomically replacing the
snapshot at the expected revision.

Snapshots contain upserts relative to the immutable source annotations plus
stable-ID tombstones for source deletions. This preserves source annotations
without storing a rendered second PDF. Citation/runtime highlights marked
`custom.transient` are filtered from native export and never enter durable
state.

## Ownership and Close

`annotation-autosave-coordinator.ts` owns per-document debounce, hydration,
conflict replay, and one serialized save attempt at a time. Document identity
replacement, ordinary document disappearance, and runtime disposal abort or
retire stale work without writing across resource scopes.

Explicit UI Close is different: the adapter asks the annotation runtime to
`flushDocument(viewerDocumentId)` before calling EmbedPDF's document manager.
Flush cancels the debounce, joins an in-flight save, and immediately persists
the latest dirty generation if another edit arrived. A current save failure is
logged and shown through the existing annotation error toast, and the document
stays open so Close can be retried after the save succeeds.

## Structure

- `annotation-snapshot.ts` converts native transfer contexts to and from the
  generated backend wire types and applies only narrow count, byte, identity,
  tombstone, and MIME checks in the browser.
- `annotation-autosave-coordinator.ts` owns hydration, debounce, revisioned
  saves, conflict replay, flush, and stale-attempt fencing.
- `annotation-autosave-lifecycle.ts` contains the pure clean/dirty/saving state
  transitions.
- `pdf-viewer-annotation-runtime.tsx` wires HTTP reads/writes, failure UX,
  viewer events, and the adapter's Close-flush registration.
- `adapter/embedpdf-annotation-persistence.ts` captures the immutable native
  source baseline and applies exported transfer items and tombstones.

The immutable source PDF is the only PDF stored or served. Annotation autosave
never calls PDF export and never uploads multipart or rendered PDF bytes.
