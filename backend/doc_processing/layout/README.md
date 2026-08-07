# Document Layout

This package connects canonical OCR Markdown and block geometry to rendered PDF
lines, then resolves Markdown spans into regions that downstream code can
highlight. It provides the shared, provider-neutral layout model used by
statement extraction, retrieval chunking, reference processing, and document
selection.

Layout owns artifact contracts, coordinate conversion, OCR-to-PDF alignment,
and span-to-region lookup. OCR provider calls, database persistence and freshness
checks, statement semantics, selection-shard storage, and user-interface behavior
belong to their respective application or `doc_processing` packages.

## Structure

- [`artifacts/`](artifacts/README.md): admits canonical OCR content, builds
  rendered PDF line indexes, and derives document-wide or page-local bbox
  indexes. These are the validated inputs to later layout stages.
- [`alignment/`](alignment/README.md): maps ordered OCR Markdown spans to
  geometry-eligible PDF lines and emits fragment evidence with explicit direct
  or inferred provenance.
- [`resolution/`](resolution/README.md): resolves caller spans and fallback text
  through persisted alignment, dynamic fragments, and bounded geometry-aware
  matching.
- `document_layout.py`: the main composition boundary. It builds PDF-backed or
  text-only contexts and exposes their appropriate region resolver.
- `geometry.py` and `geometry_types.py`: rectangle validation, OCR-to-PDF page
  scaling, containment and overlap calculations, and page-extent checks.
- `layout_region_types.py`: shared region, fragment, candidate, and evidence
  contracts plus deterministic merge helpers.
- `layout_region_config.py` and `layout_region_helpers.py`: shared matching policy.

## How it works

```text
provider OCR -> canonical Markdown + OCR blocks ────────────────┐
source PDF -> canonical page metadata + rendered PDF lines ────┤
                                                                v
                              OCR/PDF geometry and text alignment
                                                                v
               span-indexed evidence -> persisted/dynamic resolution
                                                                v
                   statement, retrieval, and selection regions
```

Ingestion admits provider output into `CanonicalOcrContent` and builds a
`PdfLineIndex` from the exact source PDF. Application loaders later construct a
document layout context from those artifacts, optionally attaching a complete
`SelectionAlignmentIndex` built by the selection subsystem.

For PDF-backed documents, the resolver prefers persisted alignment for covered
spans. Otherwise it builds ordered OCR/PDF fragments and falls back through
bounded block and line matching. Text-only contexts retain OCR geometry in its
native coordinate space and expose only OCR span resolution.

## Usage

Most consumers should use `document_layout.py`:

- `build_document_layout_context()` when canonical Markdown and OCR blocks, a
  prebuilt `PdfLineIndex`, and optional persisted alignment are available.
- `build_pdf_backed_document_layout_context()` when the caller owns source PDF
  bytes and needs the line index built in process.
- `build_text_document_layout_context()` when no PDF-backed geometry is valid.
- `resolve_span_regions()` or the context's `region_resolver` to obtain block
  and line regions for half-open Markdown offsets plus fallback text.

Provider adapters and persistence code may use the artifact entry points
directly. Selection alignment uses page-local alignment builders and policy
identifiers; extraction and retrieval should consume contexts rather than
reconstructing bbox, line, or fragment indexes independently.

## Key invariants

- OCR block geometry uses `ocr_1000`; rendered PDF geometry uses `pdf_page`.
  Conversion requires explicit PDF page dimensions and never mutates canonical
  OCR artifacts.
- PDF page, line, and document-global line identities are zero-based. OCR bbox
  indexes have explicit document-wide or page-local position domains while
  retaining document-global block identities.
- Markdown evidence uses exact half-open offsets into the original text.
  Ordered alignment cannot reverse or overlap selected token spans across lines.
- Direct, fuzzy, interpolated, and coarse evidence remain distinguishable.
  Missing reliable line evidence must not be upgraded into an exact match.
- PDF-backed contexts require a valid `PdfLineIndex`; text-only contexts must not
  expose PDF-region or line-resolution behavior.
- Artifact and alignment policy versions are compatibility contracts for stored
  data. Readers validate identities and derive secondary indexes rather than
  trusting redundant serialized structures.
- Candidate searches and fallbacks are bounded and deterministic. When evidence
  is insufficient, the subsystem preserves coarse regions or returns no match.
