# arXiv Import and Research Reads

This package integrates exact-version arXiv acquisition with application
documents. It validates requests, downloads remote artifacts, translates
transport errors, persists exact product identity, and emits safe diagnostics.
It also owns HTML research reads. `search_arxiv` returns a virtual
`/external/arxiv/...md` path for each paper. `read_file` opens that path using a
one-based `start_line` and a line limit, resolves the current version through
the existing metadata cache, and reads its immutable Markdown snapshot. A supplied
version suffix does not pin a research read. The model receives raw source text
and one-based `next_line` continuation metadata; exact version and renderer stay
in artifacts.

The project-scoped HTTP route and post-commit OCR dispatch live in
`app.projects.routes`. Generic document creation belongs to `app.ingestion` and
`app.documents`. Canonical arXiv identity parsing, URL policy, metadata parsing,
and bounded source-archive inspection live in `doc_processing.arxiv` so they can
remain independent of FastAPI, SQLAlchemy, and application settings.

## Structure

- `schemas.py`: the strict import request, including normalization to an
  `ArxivIdentifier` and optional extraction configuration.
- `client.py`: the application-owned `httpx` boundary. It resolves metadata,
  pins an exact version, downloads the required PDF and optional TeX source,
  applies retries and byte limits, and maps failures to public app errors.
- `service.py`: validates acquired PDF bytes through the normal upload contract,
  creates the document/project graph, stages matching exact identity, and hands an
  already acquired source to automatic processing admission.
- `models.py`: import provenance plus separate immutable research snapshots and
  retained-chat reference pins.
- `repository.py`: exact identity persistence, conflict-safe snapshot publication,
  retention pins, and bounded deletion of old unreferenced snapshots.
- `research.py`: metadata search, exact renderer acquisition/fallback, durable
  snapshot orchestration, current-version resolution, and local line-window reads.
- `maintenance.py`: daily bounded retention cleanup.
- `observability.py`: best-effort, document/project-correlated stage events that
  omit submitted identifiers and remote exception messages.
- `exceptions.py`: stable API errors for missing, unavailable, or oversized artifacts.

## How it works

```text
submitted identifier + project import options
    -> canonical requested arXiv identity
    -> metadata resolves one compatible exact version
    -> required PDF and optional source fetched concurrently
    -> PDF validated as a normal source document
    -> document graph + exact identity staged atomically
    -> route commits durable import state
    -> configured statement processing stages the already acquired TeX input
    -> OCR is dispatched; failed admission removes the temporary input
```

`ArxivClient.acquire()` resolves metadata before starting artifact tasks. It
awaits the PDF as the primary result, settles both owned tasks on failure or
cancellation, and represents expected source failures as typed source statuses
instead of failing an otherwise valid PDF import.

`ArxivImportService.import_document()` hands the validated PDF to
`DocumentIngestService` and inserts provenance through
`ArxivDocumentSourceRepository`. The caller commits them together and retains the
optional source outcome only in its request-owned result. After commit, the project
route stages that result only when automatic processing includes configured statement
extraction and dispatches OCR; OCR or statement-handoff queue failure preserves the
import, removes the temporary source input, and records the document’s failure state.

Downloaded source archives are stored only in a generation-fenced processing
checkpoint when automatic processing is admitted. An idle import retains only its
exact identity. `app.ingestion.tex_source` consumes the current unexpired checkpoint;
when an admitted statement generation has none, it derives the exact source URL and
makes one bounded best-effort acquisition. Successful statement publication, fresh
generation replacement, and expiry maintenance delete temporary source. The permanent
arXiv row remains sufficient for history and later best-effort re-fetch.

Research reads never create project documents. On a snapshot miss, the service
acquires and converts the complete exact version without an open database
transaction, then publishes it with an insert-only conflict boundary. One
process-local lock prevents duplicate first fetches in the normal app process;
the primary key makes racing processes converge on the already-published winner.
Assistant fetch artifacts pin snapshots for retention, and forked messages copy
those pins. Message deletion releases them by cascade.

Research metadata uses the same bounded fifteen-minute cache and request gate as
search. Continuations do not force an upstream refresh. Once metadata expires,
reads may resolve a newer version and line positions can shift; an out-of-range
start line gives corrective guidance to restart at 1. If the current version cannot
be resolved or acquired, the reader reports unavailable instead of serving an
older snapshot. Existing exact snapshot rows remain independent and retain the
actually read evidence for stored conversations.

## Usage

The public entry point is:

```text
POST /api/v1/projects/{project_id}/documents/arxiv
```

`app.main` creates one lifespan-owned `ArxivClient` and closes its underlying
HTTP client at shutdown. Route code constructs `ArxivImportService` with the
request transaction and shared client. Programmatic acquisition uses
`ArxivClient.acquire`; persistence callers use `ArxivImportService` or the
narrow repository methods and remain responsible for commit or rollback.

Upstream dependencies are `doc_processing.arxiv`, settings, and `httpx`;
consumers include project routes, ingestion, TeX loading, and document cleanup.

## Key invariants

- User-supplied URLs are never trusted as artifact locations; canonical URLs
  are reconstructed from a validated identity.
- Metadata must resolve to one compatible exact version. An unversioned request
  may be pinned once, but an exact request cannot change paper or version.
- Redirect hosts, schemes, paths, identity, hop count, retries, response bytes,
  and source expansion are bounded before data is accepted.
- The PDF is required and primary. Optional source failure cannot mask a PDF
  failure or leave background acquisition work running.
- Downloaded TeX input is temporary and generation-fenced; no archive, fetch
  diagnostic, size, digest, MIME result, or license snapshot is product metadata.
- Each document's arXiv identity row is write-once and contains one exact ID.
- Document creation and provenance insertion share the caller’s transaction.
  OCR dispatch occurs only after commit and is not allowed to erase an import.
- Acquisition diagnostics are best effort and correlated, but do not record the
  submitted identifier or remote exception text.
- Imports derive their stored PDF filename from the exact arXiv ID, replacing
  historical ID slashes with underscores and appending `.pdf`. Repeating an import
  into the same project returns HTTP 409 when that filename already exists; the
  rejected graph rolls back before processing is queued. Different projects may
  import the same exact ID into their own documents.
- Research snapshots are keyed by canonical versioned ID, so versions remain
  independent and existing Markdown is never replaced after converter changes.
- Cache hits perform no renderer body request. Failed acquisition or conversion
  publishes no row, and cleanup cannot delete a snapshot referenced by a retained
  assistant artifact.
