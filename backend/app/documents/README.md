# Documents

The documents subsystem owns the application's document identity, persisted source
and derived artifacts, document-facing API contracts, PDF selection mapping, and
document-to-chat provenance. It is the integration boundary between HTTP and
application workflows on one side and OCR/layout/selection primitives from
`doc_processing` on the other.

Project membership and upload endpoints belong to `app.projects`; pipeline admission
and worker state transitions belong to `app.ingestion`, `app.document_pipeline`, and
`app.rag`; the canonical statement catalog belongs to `app.statement_index`. This
package stores and exposes the document-side data those systems share without owning
their full workflows or algorithms.

## Structure

- `models.py`, `enums.py`, and `progress.py`: persisted document identity, pipeline
  state, artifacts, extraction parts, alignment pages, chat anchors, and progress.
- `schemas.py` and `exceptions.py`: app-owned API payloads and document-domain errors.
- `routes/`: the composed FastAPI boundary for document reads, retries, PDFs,
  statements, selection resolution, and chat anchors. See `routes/README.md`.
- `repositories/`: focused SQLAlchemy query and mutation boundaries for documents,
  artifacts, alignment pages, and anchors. See `repositories/README.md`.
- `alignment/`: separate `AlignmentIndexReader` and `AlignmentIndexRebuilder`
  entry points over page-sharded data fenced by format version, pipeline generation,
  and OCR revision. See `alignment/README.md`.
- `selection/`: turns PDF rectangle selections into app response drafts, optionally
  enriching a resolved span with statement context.
- `ocr_source.py`: hydrates canonical OCR/PDF-line snapshots and a bounded shared
  layout-context cache for statement extraction and RAG indexing.
- `chat_anchors/`: enforces document, thread, and message scope for saved selections.
- `serialization/`: validates persisted rows and JSON before producing document and
  statement response schemas.
- `pdf_uploads.py` and `regions.py`: reusable validation boundaries for PDF bytes and
  canonical zero-based PDF/line geometry.

## How it works

```text
validated source PDF
  -> Document + DocumentArtifact with immutable source identity
  -> atomically published OCR markdown, blocks, and PDF line index
  -> versioned per-page alignment cache
  -> selection, statement/RAG layout, PDF, and chat-anchor consumers
  -> validated app schemas at the HTTP boundary
```

Ingestion creates the document and artifact together. A successful OCR revision
stores canonical content and PDF line geometry, then builds alignment shards from
that same pipeline generation and OCR revision. Alignment-backed reads fence rows by
pipeline generation and OCR revision and check the alignment format version before
hydrating a shard; stale or incomplete coverage is never served as current.

Interactive selection converts request geometry to the `doc_processing` selection
contract, resolves against current alignment, applies the raw-text fallback when no
mapping is found, and may expand the result to an overlapping statement. Longer-lived
statement and RAG jobs load a read-only `PdfBackedOcrLayoutSource`; when compatible
persisted alignment is unavailable, that layout source records an explicit dynamic
fallback mode.

## Usage

The public HTTP entry point is `app.documents.routes.router`, included by
`app.api.router`. Programmatic callers should import the narrow interface they need
from its defining module: repositories for persistence, `AlignmentIndexReader` for
current cache reads, `AlignmentIndexRebuilder` for cache mutation,
`SelectionResolutionService` for PDF selections,
`DocumentChatAnchorService` for anchor scope, or the `ocr_source` loaders for
statement/RAG layout input.

There is no package-level facade in `app.documents.__init__`. Avoid bypassing these
boundaries by exposing ORM objects, reading persisted JSON directly, or rebuilding
selection/alignment policy inside route and worker callers.

## Key invariants

- Uploaded documents retain their user-visible filename and validated PDF media
  type. Byte count, checksum, and generic source timestamps are validation/fetch
  observations, not product metadata. Project membership timestamps own ordering.
- OCR markdown, OCR blocks, PDF line geometry, and alignment rows are fenced by
  pipeline generation, OCR revision, and applicable format versions; derived data
  from different revisions must not mix.
- Persisted `DocumentStatus` and related enum values are database compatibility
  values. Public project reads derive a bounded phase/progress/failure projection
  rather than exposing those lifecycle states.
- PDF page, block, and line indices are zero-based. Markdown source offsets are
  zero-based half-open spans; user-facing markdown line numbers are one-based.
- Current app-owned persisted JSON is validated before use. Malformed current data is
  an invariant failure, while missing or stale caches follow explicit unavailable or
  fallback paths.
- Repository callers own commits and rollbacks. Multi-row artifact and alignment
  replacements must remain atomic within the caller's transaction.
- Cached OCR layout snapshots share nested read-only objects across consumers; new
  statement or RAG consumers must not mutate their content, indexes, or resolver state.

`DocumentSearchMetadata` owns the independent first-chunk metadata task state,
structured extracted title/key terms/concepts, and source/configuration provenance.
Its source generation and OCR revision fence project search and status reads. The
structured fields feed a PostgreSQL expression index directly; there is no second
manually synchronized keyword payload. `Document.title_origin` records filename,
generated-placeholder, arXiv, or user provenance. Metadata may replace only the
first two origins; original filenames remain separate and searchable. Project
status responses include mutable titles and metadata status so clients can patch
loaded pages and open-viewer titles without resetting document selection.

Pending/running metadata whose execution lease is missing or expired is exposed
as `failed` in project summaries, status polling, and search results, enabling the
existing explicit retry action. Reads preserve the persisted task state and
ownership token; retry admission alone decides whether to replace that ownership.
