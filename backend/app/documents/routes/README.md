# Document Routes

This package is the HTTP boundary for reading documents and controlling
document-scoped workflows. It maps FastAPI requests onto document repositories
and application services, returns the schemas in `app.documents.schemas`, and
lets the application's exception handlers translate domain failures into the
shared API error envelope.

Project-owned operations—including upload, arXiv import, membership removal,
and project document listings—belong to `app.projects.routes`. Pipeline state
transitions, artifact persistence, selection resolution, and statement-index
queries remain in their respective services and repositories; route functions
coordinate those components rather than reimplementing them.

## Structure

- `__init__.py`: composes the package's routers into the public `router`.
- `core.py`: OCR and RAG retry endpoints.
- `statements.py`: statement-extraction resume plus preferred citation-target
  reads for individual statements.
- `pdf.py`: immutable source-PDF reads plus revisioned structured annotation
  snapshot reads and writes.
- `selection.py`: resolves PDF selection geometry against current OCR alignment
  data.
- `chat_anchors.py`: lists frozen document-scoped thread anchors and exact
  selected-thread rectangles for bounded page ranges with scope-bound opaque
  cursors.
- `helpers.py`: shared repository guards that distinguish a missing document,
  missing PDF, and OCR-not-ready alignment source.
- `pdf_helpers.py`: validates persisted source-PDF bytes and constructs immutable
  inline PDF responses.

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
to `StatementIndexQueries`, selection mapping to
`SelectionResolutionService`, and anchor reads and scope checks to the document,
chat, and project repositories.

## Key invariants

- A missing document is distinct from a present document whose PDF or OCR
  alignment artifacts are unavailable; shared guards preserve that distinction.
- OCR retry admission suppresses duplicate publication after work becomes
  pending. Statement resume deliberately republishes pending work as a
  best-effort recovery mechanism, while RAG retry replaces recoverable work with
  a newly fenced run token.
- Worker-visible state and source artifacts must be committed before pipeline
  dispatch because workers use independent database sessions.
- `GET /pdf` always serves the immutable source PDF. Annotation updates replace
  only the revisioned structured transfer snapshot through `PUT /annotations`.
- Persisted PDF bytes are validated again before serving; malformed stored data
  is an invariant error rather than an arbitrary binary response.
- Selection resolution uses zero-based PDF pages and requires alignment shards
  whose pipeline generation, OCR revision, and format version match the current
  source. Missing or stale shards become the document alignment-unavailable API
  contract.
- Chat-anchor overlay reads accept at most nine pages and return at most 100
  compact stable anchors per response. Each thread contributes at most one
  marker, frozen from its first selection's first page and first rectangle.
- Selected-thread highlight reads use a separate thread/document/page query.
  Each response contains at most 100 exact rectangles; cursor draining provides
  active-window completeness without loading complete message history.
- Route responses use app-owned schemas and serializers. Do not expose ORM
  objects or persisted JSON fields directly.
