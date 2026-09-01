# Document Processing

`doc_processing` contains the application-neutral document domain: source
admission, text structure, LLM I/O, statements and references, PDF/OCR layout,
selection alignment, and generic lexical retrieval normalization. Application and
research tools share these evidence and transformation contracts.

The `app` package owns HTTP authorization, Celery lifecycle, SQL persistence,
document status, provider composition, and source-freshness transactions.
`doc_processing` may perform bounded source, provider, or filesystem work at an
explicit entry point, but reusable domain results do not depend on FastAPI,
SQLAlchemy, or application repositories.

## Structure

- `arxiv/` and `tex_source/` admit paper identity and source artifacts, then
  build typed TeX statements, proofs, references, and display projections.
- `latex_utils/` and `markdown/` provide shared source-preserving syntax,
  normalization, statement vocabulary, reference parsing, structural scans,
  and protected chunk planning.
- `llm_io/` owns API-protocol admission, provider request/configuration, bounded job
  scheduling, protocol-neutral text results, generic completion envelopes, and usage
  projection. `extraction/` applies the strict statement schema and orchestrates
  OCR-Markdown extraction.
- `matching/` builds evidence and one-to-one statement assignments;
  `reconciliation/` merges TeX/LLM identities, bounded repairs, and proofs.
- `references/` resolves statement and equation targets, reverse links, and
  optional reconciled-TeX graph overlays.
- `layout/` aligns admitted OCR/PDF artifacts and resolves spans to geometry;
  `selection/` maps persisted page shards and rectangles back to text.
- `retrieval/` owns math-aware lexical text normalization shared by runtime
  retrieval and evaluation. Statement-aware RAG chunking, embedding, persistence,
  project scope, and ranking live in `app.rag`.
- `research_pipeline/` contains file-backed corpus stages and evaluation CLIs;
  it is not part of application ingestion.
- `text_spans.py`, `statement_span_validation.py`, and
  `statement_location_contracts.py` hold the small cross-subsystem span and
  highlight-policy vocabulary used above.

## How it works

```text
arXiv source/PDF ──> bounded TeX graph ───────────────────────┐
PDF + provider OCR ─> canonical Markdown + layout evidence ─┤
                                                              v
      chunked LLM extraction -> TeX/LLM reconciliation -> reference graph
                                                              |
                         app-valid statements + PDF regions <-┘
                                  |                     |
                          selection alignment      RAG chunk drafts
```

In production, `app.arxiv` and `app.ingestion` adapt network, configuration,
cache, progress, diagnostics, and database state. `StatementExtractionService`
calls `run_statement_pipeline_async`, combining Markdown chunks, normalized LLM
parts, optional TeX, reconciliation, geometry, and reference publication before
the application validates and persists the result.

Document services own selection-shard persistence. `RAGIndexingService` composes
the application-owned `app.rag.chunking` package, then embeds and writes results.
Research invokes the same authoritative code against versioned filesystem artifacts.

## Usage

Production callers should normally enter through the owning application adapter:
`app.arxiv`, `app.ingestion`, `app.documents`, or `app.rag`. Framework-neutral
callers should import a concrete child boundary—for example
`tex_source.extract_tex_source`, `extraction.statement_pipeline`,
`layout.document_layout`, `selection.resolution`, or
`retrieval.search_normalization`—rather than importing from the package root.

## Key invariants

- Character offsets are zero-based half-open spans into the exact source buffer.
  Public Markdown/TeX line numbers are one-based; PDF/OCR page and line identities
  are zero-based unless a typed serialization explicitly projects otherwise.
- Raw source, normalized comparison text, rendered text, canonical Markdown, and
  repaired publication text are distinct evidence domains. One must not silently
  substitute for another or inherit its authority.
- Public boundaries use typed, validated, detached values. Malformed payloads,
  unsafe paths, contradictory geometry, dangling graph edges, and stale identity
  fail or abstain explicitly instead of relying on coercion or silent repair.
- Matching, reconciliation, graph construction, chunking, and selection output
  are deterministic. Ambiguity and bounded-search exhaustion have named outcomes;
  diagnostics and benchmarks cannot change authoritative results.
- Source hashes, policy IDs, schema versions, and provenance travel with persisted
  or cross-stage artifacts. A consumer must not combine evidence produced from
  different OCR, PDF, TeX, model, or policy identities as one canonical result.
- Reusable packages do not own application commits or task status. Application
  adapters revalidate current source and execution authority before persistence.
- Research gold, OCR/LLM candidates, historical checkpoints, and current
  production behavior retain separate provenance; evaluation cannot promote a
  policy into production by itself.
