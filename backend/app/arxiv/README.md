# arXiv Document Import

This package integrates exact-version arXiv acquisition with application
documents. It validates requests, downloads remote artifacts, translates
transport errors, persists provenance, and emits safe diagnostics.

The project-scoped HTTP route and post-commit OCR dispatch live in
`app.projects.routes`. Generic document creation belongs to `app.ingestion` and
`app.documents`. Canonical arXiv identity parsing, URL policy, metadata parsing,
and bounded source-archive inspection live in `doc_processing.arxiv` so they can
remain independent of FastAPI, SQLAlchemy, and application settings.

## Structure

- `schemas.py`: the strict import request, including normalization to an
  `ArxivReference`, optional title, and optional extraction configuration.
- `client.py`: the application-owned `httpx` boundary. It resolves metadata,
  pins an exact version, downloads the required PDF and optional TeX source,
  applies retries and byte limits, and maps failures to public app errors.
- `service.py`: validates acquired PDF bytes through the normal upload contract,
  creates the document/project graph, and stages matching provenance.
- `models.py`: the one-to-one `ArxivDocumentSource` row containing exact remote
  identity, canonical artifact URLs, metadata, and optional source bytes.
- `repository.py`: provenance creation plus document-ID lookup of the immutable
  provenance row and its optional source archive.
- `observability.py`: best-effort, document/project-correlated stage events that
  omit submitted references and remote exception messages.
- `exceptions.py`: stable API errors for missing, unavailable, or oversized artifacts.

## How it works

```text
submitted reference + project import options
    -> canonical requested arXiv identity
    -> metadata resolves one compatible exact version
    -> required PDF and optional source fetched concurrently
    -> PDF validated as a normal source document
    -> document graph + exact provenance staged in one transaction
    -> route commits, then optionally dispatches OCR
```

`ArxivClient.acquire()` resolves metadata before starting artifact tasks. It
awaits the PDF as the primary result, settles both owned tasks on failure or
cancellation, and represents expected source failures as typed source statuses
instead of failing an otherwise valid PDF import.

`ArxivImportService.create_record()` hands the validated PDF to
`DocumentIngestService` and inserts provenance through
`ArxivDocumentSourceRepository`. The caller commits both together. After commit,
the project route dispatches OCR when configured; queue failure preserves the
import and records the document’s enqueue failure state.

Persisted source archives are later consumed by `app.ingestion.tex_source`.
TeX analysis caches use the immutable document ID; a cache miss loads the
one-to-one provenance row and optional archive together. Downloaded rows are
validated as complete before their source bytes enter the TeX pipeline.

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
- Downloaded source provenance has archive bytes, size, digest, and supported
  magic type as one complete set; unavailable/transient states have none.
- Each document's arXiv provenance row is write-once. The document ID therefore
  identifies both its persisted source archive and any cached TeX analysis.
- Document creation and provenance insertion share the caller’s transaction.
  OCR dispatch occurs only after commit and is not allowed to erase an import.
- Acquisition diagnostics are best effort and correlated, but do not record the
  submitted reference or remote exception text.
- Imports are not deduplicated: repeated requests create distinct documents
  with their own exact provenance rows.
