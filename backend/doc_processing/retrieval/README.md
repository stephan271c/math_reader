# Retrieval Text Normalization

This lower-level package owns the generic lexical transformations shared by
runtime retrieval and research evaluation. It is intentionally independent of
application statement records, persistence models, and RAG indexing policy.

`search_normalization.py` provides the authoritative transformations for stored
search text, plain BM25 queries, and PostgreSQL websearch queries. The functions
normalize prose, Unicode math, and LaTeX into a compatible lexical vocabulary
without depending on `app.*`.

Application-owned chunk planning, statement interpretation, citation-region
normalization, chunking configuration, and diagnostic snapshots live under
`app.rag.chunking`. Generic Markdown planning, layout operations, statement-span
classification, and text-span utilities remain in their existing
`doc_processing` packages.

Import concrete functions directly from `search_normalization`; `__init__.py` is
only a package marker.
