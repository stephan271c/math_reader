# Retrieval Processing

This package turns canonical document Markdown, statement metadata, and layout
evidence into deterministic RAG chunk payloads and compatible lexical search
text. It owns chunk boundaries, citation-location projection, statement-span
diagnostics, geometry flattening, and math-aware text/query normalization.

It does not own embeddings, persistence, project authorization, or ranking.
Those application concerns live under `app.rag`. Markdown boundary planning,
layout resolution, and statement-span classification are shared lower-level
dependencies composed here rather than reimplemented.

## Structure

- `rag_chunking.py`: builds Markdown and standalone TeX statement chunks, protects
  accepted statement/proof and math spans, resolves citation regions, and emits a
  versioned chunking result.
- `parsed_statement_metadata.py`: adapts typed statement-index records into trusted
  Markdown spans, validation outcomes, display names, and PDF-region fallback data.
- `contracts.py`: immutable chunker configuration and manifest diagnostics for
  accepted and skipped statement spans.
- `region_normalization.py`: validates and flattens PDF/line regions for chunk JSON,
  preserving useful layout and alignment provenance.
- `search_normalization.py`: maps prose, Unicode math, and LaTeX into a shared
  lexical vocabulary for stored text, BM25 queries, and PostgreSQL websearch.
- `__init__.py`: package marker only; callers import concrete modules directly.

## How it works

```text
OCR Markdown + statement records + PDF-backed layout context
    -> validate statement/proof source spans
    -> plan chunks around statement/proof and math protected ranges
    -> resolve layout regions, with statement geometry as fallback
    -> normalize citation JSON and searchable text
    -> chunks + chunker snapshot + bounded span diagnostics
```

`app.rag.indexing.RAGIndexingService` is the main consumer. It loads one immutable
OCR/layout source and focused statement records, calls `run_rag_chunking`, admits
each emitted dictionary into `RagChunkDraft`, then embeds and persists the complete
result under its application-owned execution fence. `app.rag.retrieval` and the
search-text refresh command reuse the lexical normalization functions.

## Usage

Use `run_rag_chunking` for an indexing run that needs provenance and diagnostics:

```python
from doc_processing.retrieval.rag_chunking import run_rag_chunking
```

`build_rag_chunks` is the lightweight entry point for callers that need only the
chunk list. `normalize_search_text`, `normalize_bm25_query`, and
`normalize_websearch_query` are separate entry points because stored documents,
plain BM25 terms, and structured websearch syntax have different contracts.

The chunk dictionaries are an internal handoff shape, not the persistence model.
Application code should validate them through `app.rag.drafts` before storage and
should leave embedding and result ranking outside this package.

## Key invariants

- Markdown source offsets are zero-based half-open ranges and Markdown line numbers
  are one-based. PDF page indices are zero-based; one-based page numbers are derived
  only in normalized region payloads.
- Chunking configuration uses strict integers: `max_chars` is positive and
  `min_chunk_chars` is non-negative. The configuration and chunker version are
  retained in the run snapshot.
- Only `exact`, `compact_whitespace`, and `fuzzy` statement-span matches protect
  chunk boundaries. Partial, mismatched, and invalid spans remain untrusted and
  appear in deterministic diagnostics capped at ten examples.
- Accepted statement/proof ranges and inline or display math are atomic. A protected
  range larger than `max_chars` remains whole and marks its chunk as `oversized`.
- A TeX-origin statement without canonical OCR offsets becomes a standalone,
  searchable, geometry-free chunk, including when the document Markdown is blank.
- Chunk output is deterministic across statement-record order. Statement/page
  indices are sorted, page coverage is deduplicated, Markdown chunk identifiers
  follow planned source order, and standalone TeX identifiers use statement index.
- Geometry must have a strict non-negative page index and a finite ordered bounding
  box. Invalid regions fail before persistence; recognized provenance fields survive
  flattening.
- Search normalization changes only keyword text, never citation offsets. BM25
  normalization emits plain optional terms, while websearch normalization preserves
  phrases, unary negation, and standalone `OR` around normalized content.
