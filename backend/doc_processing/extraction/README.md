# Statement Extraction

This package turns canonical OCR Markdown into document-ordered, normalized
statements with source offsets, PDF regions, resolved references, and optional
TeX reconciliation evidence. It owns the framework-neutral pipeline and the
contracts between chunk-level model output and the final resolved statement
payload.

The package does not own OCR acquisition, database persistence, task state, or
application-facing statement validation. The application ingestion service
supplies cache, progress, telemetry, layout, and persistence adapters. Layout,
reference resolution, reconciliation, TeX parsing, Markdown splitting, and LLM
transport remain distinct subsystems that this pipeline composes.

## Structure

- `statement_pipeline.py`: public async orchestration, synchronous wrapper, and
  the owned `StatementPipelineResult` publication boundary.
- `contracts.py`: provider response shapes, extraction and enrichment settings,
  and the extraction-owned default prompt.
- `chunks.py`, `extraction_runner.py`, and `normalization.py`: offset-preserving
  Markdown chunking, concurrent provider/cache execution, and strict admission
  of normalized per-chunk payloads.
- `parts.py`: immutable statement admission and the point where chunk-local rows
  receive contiguous document-order identities and retain part provenance.
- `region_enrichment.py`: typed structural reconciliation, geometry enrichment,
  base reference graph, optional TeX projection, and final publication stages.
- `statement_offsets.py`, `statement_location.py`, and `statement_spans.py`:
  bounded raw/normalized location candidates, monotonic assignment, canonical
  validation, partial-statement recovery, proof ownership, and audit evidence.
- `observability.py` and `progress.py`: callback contracts and stage/progress
  reporting without database or task-runner dependencies.

## How it works

```text
OCR Markdown + PDF-backed layout [+ optional TeX facts]
    -> exact-offset Markdown chunks
    -> normalized LLM parts or cache hits
    -> strict flattening and structural TeX/LLM/OCR reconciliation
    -> validated statement/proof location evidence and PDF geometry
    -> untouched base reference graph
    -> optional TeX reference projection on an owned graph
    -> one resolved statement publication
```

Each chunk is sent to the configured provider unless a matching normalized cache
part exists. Provider completions and supplied fixture payloads pass through the
same complete extraction schema before becoming `ExtractionPart` values.

Flattening assigns statement identity, then structural reconciliation selects
the final statement union and text bodies. Geometry enrichment locates statement
and proof evidence within their owning chunks and resolves accepted spans through
the layout context. Reference resolution completes the base graph before optional
TeX statement edges are projected; conflicts can retain the base graph instead.

## Usage

Construct `StatementPipelineConfig` and call `run_statement_pipeline_async()`
with the document ID, canonical Markdown, and PDF-backed layout context. Use
`StatementPipelineResult.to_payload()` at a mutable JSON boundary.

The synchronous `run_statement_pipeline()` wrapper uses `asyncio.run()` and is
only appropriate when the caller has no active event loop. Production application
code normally enters through `app.ingestion.statements.StatementExtractionService`,
which loads current OCR/layout and optional TeX data, implements
`StatementExtractionCheckpoint`, adapts diagnostics and progress, and stores
`result.resolved_statements` after source-freshness checks.

## Key invariants

- Chunk and location offsets are zero-based, half-open spans into the original
  Markdown. Every chunk's `source_text` must equal its exact source slice.
- Normalized parts have one complete schema. Missing or extra fields, invalid
  statement/reference types, legacy wrappers, and coercive alternate shapes fail
  before caching or enrichment.
- Flattening assigns contiguous zero-based statement indices and preserves the
  part filename and part-local index. Admitted values own immutable copies of
  mutable input data.
- The cache boundary contains only normalized chunk-level provider output. Its
  key covers extraction inputs; whole-document reconciliation, geometry, and
  reference policy rerun after cached parts are collected.
- Part-scoped statement or proof text cannot relocate into another chunk.
  Canonical offsets require validated location evidence; bounded best-effort
  evidence remains explicitly noncanonical and is subject to highlight safety.
- Provider statement assignment is monotonic only within each row's originating
  `ExtractionPart` and prepared source scope. The ordering state resets for the
  next originating part; document-wide evidence may diagnose a mismatch but
  cannot relocate a row across that boundary.
- One accepted alignment may retain multiple independently safe supported islands
  as tight, ordered location atoms. Island admission and geometry resolution are
  local: unsafe islands degrade without erasing safe siblings, and separated atoms
  never establish a canonical or highlight envelope across unsupported Markdown.
- Proof ownership and final geometry are independent of statement highlight
  eligibility. A uniquely owned local proof may therefore retain its own offsets,
  evidence, and PDF/line geometry when its provider statement is entirely
  unlocated or its statement geometry later fails a statement-only safety check.
  The row still displays the extracted statement body; the proof is only its
  fallback marker.
- Proof rows use the shared typed candidate tiers but a distinct, nonmonotonic
  part-local joint assignment. A located owner searches from at most 20,000
  characters before its anchor through the end of its originating part; an
  unlocated owner may use the whole part. Admission is content-only: OCR text
  beginning with `Proof`, including numbered or `Proof of ...` forms, never
  resolves ownership or contention and never creates a search boundary.
  Neighboring statement boundaries and provider row order likewise do not bound
  or globally assign proofs.
- Reconciliation preserves the proof candidate's real boundary method. Complete
  validated exact and accepted two-sided matches may carry canonical proof and
  automatic reference authority. Fragments, ambiguous/contended candidates, and
  truncated searches remain partial or unlocated and cannot acquire that
  authority.
- Provider rows are expected to be source ordered within an originating part. A
  raw or light-exact candidate that cannot
  be admitted monotonically remains terminal audit evidence and vetoes weaker
  token, structural, fuzzy, or semi-global substitutes. Hard-anchor admission is
  stricter than candidate presence; an order-incompatible row degrades locally
  to nullable location and geometry instead of being reassigned.
- Base reference resolution completes before TeX edge projection. Projection
  works on an owned copy, and publication emits exactly one selected graph only
  after all required stages succeed.
- Progress callbacks and ordinary stage observer callbacks are contract-visible
  failures. A completed provider call that was durably cached is not repeated
  solely because its post-call diagnostic event failed.

## First-chunk document metadata

`document_metadata.py` uses `build_markdown_chunks` and sends only chunk zero's exact
source text through the existing protocol-neutral LLM transport. Its dedicated
versioned prompt requests the actual title (nullable, at most 255 characters), up to
24 key terms (120 characters each), and up to 16 concept phrases (160 characters
each). Strict typed admission rejects extra fields, malformed types, oversized lists,
empty strings, and incomplete provider completions. Whitespace cleanup and case-folded
deduplication preserve the original term spelling and phrase text. A null title and
empty lists are successful results. No summary or description is generated.
