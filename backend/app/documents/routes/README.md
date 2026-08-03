# Document Routes

This package is the HTTP boundary for reading documents and controlling
document-scoped workflows. It maps FastAPI requests onto document repositories
and application services, returns the schemas in `app.documents.schemas`, and
lets the application's exception handlers translate domain failures into the
shared API error envelope.

Project-owned operations—including upload, arXiv import, linking, unlinking,
and project document listings—belong to `app.projects.routes`. Pipeline state
transitions, artifact persistence, selection resolution, and statement-index
queries remain in their respective services and repositories; route functions
coordinate those components rather than reimplementing them.

## Structure

- `__init__.py`: composes the package's routers into the public `router`.
- `core.py`: global document list/detail reads and OCR/RAG retry endpoints.
- `statements.py`: statement-extraction resume plus statement catalog and detail
  reads.
- `pdf.py`: current/original PDF serving and annotated-copy save/reset routes.
- `selection.py`: resolves PDF selection geometry against current OCR alignment
  data.
- `chat_anchors.py`: lists document-scoped chat-anchor overlays for a bounded
  page range with deterministic opaque-cursor pagination.
- `helpers.py`: shared repository guards that distinguish a missing document,
  missing PDF, and OCR-not-ready alignment source.
- `pdf_helpers.py`: validates persisted PDF bytes, selects source versus
  annotated variants, and constructs inline responses and annotation metadata.

The aggregate router is imported by `app.api.router`, tagged as `documents`,
and mounted by the application under its configured API prefix (normally
`/api/v1`). The FastAPI operation IDs are the stable OpenAPI-facing names for
these endpoints.

## How it works

```text
HTTP request
  -> FastAPI validation and dependency resolution
  -> route guard / repository / application service
  -> optional commit and pipeline dispatch
  -> serializer or response schema
```

Read routes load only the repository shape required by the response, then use
document or statement serializers where persisted rows need projection into
transport models. Mutation routes explicitly commit their repository/service
changes. Domain exceptions are intentionally allowed to cross this package so
the global handlers can produce consistent status codes and error bodies.

OCR retry, statement resume, and RAG retry first ask the ingestion or RAG
ownership layer to admit work. State needed by a separate worker session is
committed before publication. Request IDs are forwarded to dispatched work,
and publication failures are recorded back onto the document before a
service-unavailable error is raised.

## Usage

Other application modules should include only `app.documents.routes.router`;
individual route modules and helpers are internal composition details. Clients
interact through the `/documents/...` endpoints described by the generated
OpenAPI schema.

Route handlers receive sessions and pipeline dispatchers through
`app.api.dependencies`. They delegate persistence to repositories, workflow
admission to `DocumentIngestService` or RAG ownership services, statement reads
to `StatementIndexService`, selection mapping to
`SelectionResolutionService`, and anchor scope checks to
`DocumentChatAnchorService`.

## Key invariants

- A missing document is distinct from a present document whose PDF or OCR
  alignment artifacts are unavailable; shared guards preserve that distinction.
- Retry and resume admission is idempotent. A caller observing already-pending
  work returns the current document instead of publishing a duplicate task.
- Worker-visible state and source artifacts must be committed before pipeline
  dispatch because workers use independent database sessions.
- The original source PDF is never replaced by annotation updates. The current
  PDF prefers a valid annotated copy and otherwise serves the source copy.
- Persisted PDF bytes are validated again before serving; malformed stored data
  is an invariant error rather than an arbitrary binary response.
- Selection resolution uses zero-based PDF pages and requires alignment shards
  whose source hashes match the current OCR artifacts. Missing or stale shards
  become the document alignment-unavailable API contract.
- Chat-anchor overlay reads accept at most eight pages and return at most 100
  compact anchors per response. Frontend cursor draining provides completeness
  for the visible range without weakening the HTTP bound.
- Route responses use app-owned schemas and serializers. Do not expose ORM
  objects or persisted JSON fields directly.
