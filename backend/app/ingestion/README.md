# Document Ingestion

This subsystem coordinates documents from request admission through OCR and statement
extraction. It creates the initial graph, moves configuration across the task boundary,
runs OCR and statement services, persists fenced results, and records diagnostics.

Celery lifecycle and phase continuation belong to `app.document_pipeline`;
extraction algorithms belong to `doc_processing`; RAG execution and leases belong to
`app.rag`. Project and document routes call this package but remain the HTTP boundary.

## Structure

- `ingest.py`: request-side `DocumentIngestService` for upload graph creation,
  project linking, OCR and RAG retry admission, and deliberate best-effort
  statement resume publication.
- `composition.py`: constructs extraction-config and admitted-RAG dispatchers backed
  by the document pipeline publisher.
- `schemas.py` and `exceptions.py`: extraction setting validation and enqueue errors.
- `extraction_config_handoff.py`: one compact symbolic provider/model task reference
  and the worker-side `ExtractionConfigResolver`.
- `extraction_config_dispatcher.py`: generation-fenced lowering and publication of
  non-secret worker references.
- `maintenance.py`: bounded expiry cleanup for temporary processing checkpoints.
- `ocr.py`: `DocumentOcrService`, which retains raw provider output before
  atomically storing canonical OCR, PDF line geometry, and alignment pages.
- `ocr_providers/`: GLM-OCR and MinerU adapters and runtime management. See
  `ocr_providers/README.md`.
- `document_metadata.py`: independently admitted and source-fenced first-chunk title,
  key-term, and concept extraction, with retained symbolic retry provenance.
- `statements.py`: `StatementExtractionService`, which loads OCR/layout input, runs
  extraction, optionally reconciles TeX evidence, and publishes app-valid statements.
- `extraction_checkpoint.py`: temporary normalized per-chunk LLM results fenced by
  document generation and an exact input fingerprint.
- `tex_source.py`, `tex_observability.py`, and `statement_observability.py`: optional
  arXiv TeX/AUX enrichment, bounded checkpoints, diagnostics, and LLM usage adapters.

## How it works

```text
HTTP admission
  -> validate source/config and stage document status
  -> commit worker-visible state
  -> publish one compact symbolic provider/model/protocol reference with the
     Celery task
  -> OCR provider -> canonical OCR + PDF line index + alignment cache
  -> statement runner -> checkpointed chunks + optional TeX reconciliation
  -> source-fenced statement publication
  -> document_pipeline continues to RAG
```

Request handlers resolve extraction settings and ask `DocumentIngestService` whether
work should be enqueued. `ExtractionConfigHandoffDispatcher` lowers that resolution
to a compact symbolic provider/model/protocol identity, then calls the pipeline
publisher. The same closed reference shape is stored on a pending document and sent
through Celery.
The browser can override extraction chunk size and concurrency in Settings →
Language models → Task routes. Each admitted job captures the effective values;
concurrency limits simultaneous extraction parts per document. Omitted options use
`APP_EXTRACTION_CHUNK_MAX_CHARS` and `APP_EXTRACTION_CONCURRENCY` (default `1`). Failed
retries use current preferences, while interrupted pending jobs retain their saved
reference. References saved before concurrency was exposed use the worker default.
Task runners in `app.document_pipeline.tasks` resolve it against the provider's current
connection, endpoint, catalog facts, and credential immediately before invoking the
services here.

Statement workers also coordinate actual provider requests in Redis, scoped to the
provider, endpoint, credential, and model. Any HTTP 429 drops shared admission
to one request while existing requests finish. Failed requests receive priority;
successive recovery probes wait 3, 10, then 60 seconds with positive jitter, or the
provider's longer `Retry-After`. A successful probe starts recovery with requests
spaced at least one minute apart and a concurrency ceiling that increases by one per
minute until the configured limit is restored. Another 429 restarts the slowdown.
Each logical request has a 15-minute throttling wait budget, excluding execution
time. All HTTP 429 responses follow this policy regardless of provider-specific
error codes or response bodies, including billing and exhausted-quota responses.
Persistent rejection exhausts the same waiting budget. Completed parts retain
their checkpoints throughout recovery; progress includes the recovery mode, effective
ceiling, and next-start wait. Redis unavailability stops requests instead of bypassing
the shared limit. Dead workers' capacity leases expire after the request timeout
plus 30 seconds.

OCR loads the source PDF after a current-generation preflight. It commits the raw
provider response before conversion. Each OCR retry runs the provider again;
the previous raw response is retained until its replacement is available.
Best-effort conversion preserves Markdown with partial or absent
geometry. It builds the PDF line index and stores canonical OCR artifacts
and alignment from one `AlignmentSourceSnapshot`. Statement extraction loads a
shared PDF-backed OCR layout, checkpoints normalized LLM chunks, optionally adds
persisted arXiv TeX/AUX evidence, and stores final statements only while the pending
phase and loaded OCR revision are still current.

## Usage

HTTP routes use `DocumentIngestService` for record creation and work admission, and
receive `ExtractionConfigHandoffDispatcher` from API dependencies for publication.
Celery runners use `DocumentOcrService`, `StatementExtractionService`, and
`ExtractionConfigResolver`. Construct dispatchers through `composition.py`; the empty
`app.ingestion.__init__` is not a public facade.

Direct service callers must supply the existing `AsyncSession` or session factory as
required. Transaction completion remains explicit: request code commits admitted
state before dispatch, while worker services commit source-fenced publication in
their own sessions.

## Key invariants

- Upload and arXiv import admission preserve the exact stored filename as the
  document inventory label. Chat tools identify each document by its stable
  `/documents/{document_id}.md` path. Project membership constraints reject
  duplicate filenames, including concurrent admissions, with
  HTTP 409 `document_filename_conflict`. The rejected document, artifacts, and
  provenance roll back before any processing is queued; a matching filename in
  another project remains valid. Extracted display titles do not rename files.
- State that a separate worker must observe is committed before task publication.
  Initial admission and OCR/RAG retries avoid duplicate work. Statement resume
  republishes `statements_pending` work only after its renewable task lease is
  absent or expired, under the ownership contract in `app.document_pipeline`.
- Request credentials never cross the task boundary. The one symbolic
  provider/model/protocol reference resolves current provider state and its secret
  only at worker execution. The captured protocol must match a surviving model row;
  the current closed queue payload requires that protocol. Obsolete queued work is
  rejected at task admission and repaired by retrying extraction under the current
  application version.
- The pending document retains its symbolic extraction reference while statement work
  may still be published or repaired. The reference is cleared when that pending work
  settles; there is no separate handoff row or handoff cleanup lifecycle.
- OCR publication is conditional on the pipeline generation still being current and
  the source PDF artifact still being present. OCR artifacts and alignment pages
  must describe the same source snapshot; unsupported alignment may be omitted
  explicitly, not fabricated.
- Statement publication is conditional on the pipeline generation and pending phase
  still being current, the loaded OCR revision still matching, and the required OCR
  and PDF artifacts still being present. Stale work is skipped rather than
  overwriting a newer revision.
- Extraction checkpoint hits require a matching run key (which includes the OCR
  Markdown hash), chunk id, and source offsets. Checkpointed normalized parts are
  not final statement-index records.
- Optional TeX source/tool failures may fall back to OCR-only extraction; malformed
  app-owned persisted state and unexpected failures remain hard errors.
- Diagnostics and task metadata must remain bounded and must not expose document
  content, provider output, or credentials.

Metadata admission from already-persisted OCR runs through both extraction handoff
publication methods, so resuming statement extraction cannot omit its metadata sibling.
Metadata retains its own captured reference after statements settle. OCR replacement
clears its lexical fields and filename-derived display enrichment in the same
transaction as source replacement, while preserving the reference for retry. A bounded
document-worker startup pass retries existing current-source attempts in the background;
see `app.document_pipeline` for the startup timestamp and attempt-ownership rules.
