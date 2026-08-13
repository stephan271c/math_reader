# RAG Chunking

This package owns Math Reader's deterministic transformation from current OCR
Markdown, statement-index records, and PDF-backed layout context into chunk
payloads admitted by `RagChunkDraft`.

- `rag_chunking.py` orchestrates Markdown and standalone TeX chunk production.
- `parsed_statement_metadata.py` interprets app-owned statement read models.
- `contracts.py` defines chunking configuration and diagnostic snapshots.
- `region_normalization.py` validates and flattens citation geometry.

`app.rag.indexing.RAGIndexingService` is the production composition root. It
loads current application records, invokes `run_rag_chunking`, validates each
emitted payload through `RagChunkDraft`, embeds the result, and publishes it
under the document's indexing fence. Research scripts may import this package
directly; there is no lower-level compatibility facade.

Generic Markdown planning, layout operations, statement-span classification,
and text-span utilities stay under `doc_processing`. Lexical search
normalization remains at `doc_processing.retrieval.search_normalization` because
runtime retrieval and evaluation scripts share it independently of chunking.
