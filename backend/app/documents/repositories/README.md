# Document Repositories

This package is the SQLAlchemy persistence boundary for the document aggregate and
its application-owned artifacts, alignment pages, and chat anchors. It gives routes
and services explicit query shapes and mutation operations without embedding HTTP
serialization, workflow orchestration, or document-processing algorithms.

Callers own transaction scope: repository methods may stage changes, flush, or
refresh rows, but they do not commit or roll back. Domain validation and cross-resource
authorization generally belong in the surrounding service; ORM mappings and database
constraints live in `app.documents.models` and related model packages.

## Structure

- `documents.py`: the main document aggregate repository. It handles core document
  reads and writes, project-link lookups, specialized artifact loading, and explicit
  cleanup of unlinked documents and their dependent rows.
- `artifacts.py`: artifact payload persistence and provenance. It maintains source
  PDF bytes, OCR/PDF-line-index contracts, generation-fenced OCR-success updates,
  compare-and-update writes, and revisioned structured annotation snapshots.
- `alignment.py`: page-sharded alignment persistence. It stores validated shards and
  exposes lightweight identity and summary projections that avoid loading large JSON.
- `chat_anchors.py`: document-scoped stable-anchor overlays, bounded exact
  selected-thread rectangle pagination, and creation of message-associated
  submitted selections in the human-message admission transaction.
- `__init__.py`: package marker; consumers import repository classes and helpers from
  their defining modules rather than through a package-level facade.

## How it works

```text
route or service
    -> repository bound to the caller's AsyncSession
    -> focused SQLAlchemy query or staged ORM mutation
    -> ORM row, scalar projection, or typed source DTO
    -> caller validates/serializes and commits or rolls back
```

`DocumentsRepository` is the usual entry point for document-facing code. Its
specialized getters select only the relationship fields needed by OCR and alignment
source adapters. Alignment services then use `DocumentAlignmentRepository` and
`DocumentArtifactRepository` together to compare source provenance and atomically
replace cached pages. Chat-anchor services pair `DocumentsRepository` with
`DocumentChatAnchorRepository` to enforce document, thread, and message scope before
persisting selection payloads.

## Usage

Construct a repository with the request or worker's existing `AsyncSession`:

```py
documents = DocumentsRepository(session)
document = await documents.get_for_read(document_id)
```

Choose the narrowest supported getter for the consumer. In particular, use the
alignment source getters rather than loading a generic `Document` and touching its
artifact relationship later. Large payloads such as OCR blocks, PDFs, alignment JSON,
and geometry indexes are deliberately excluded from identity and summary queries.

The primary upstream callers are document routes, ingestion and OCR services, chat
runs, alignment services, and project cleanup. Downstream dependencies are the ORM
models, SQLAlchemy's async session, database upsert helpers, and typed artifact and
alignment contracts from `doc_processing`.

## Key invariants

- The unmodified OCR response is committed separately before conversion, under
  generation and exact source-PDF fences. It survives later processing failures
  and is reused only for the same provider and PDF hash. Its JSON text preserves
  provider strings including escaped NULs and is omitted from ordinary reads.
- OCR markdown, OCR blocks, and PDF line geometry are published as one atomic bundle
  under the current pipeline generation and advance the artifact's OCR revision.
- A persisted PDF line index is usable only when its payload and version are both
  present, the version matches the current format, and the payload validates.
- OCR replacement clears RAG chunks and their run/embedding-plan authority;
  structured annotation snapshot writes do not alter immutable source PDF bytes or
  provenance.
- Alignment scalar columns and JSON are copied from a validated `AlignmentPageShard`;
  repositories do not reinterpret the shard contract.
- Summary and identity projections intentionally omit large JSON or binary payloads.
- Submitted selections are keyed by message-relative selection index and retain
  arbitrary relational geometry. One separate `thread_anchor` row freezes the
  first selection/page/rectangle for overlay placement and never follows later
  messages or edits. Manual rows remain separate and invisible to both reads.
- Bulk orphan deletion must remove dependent rows explicitly because it bypasses ORM
  cascades, and it must never delete documents that still have project links.
