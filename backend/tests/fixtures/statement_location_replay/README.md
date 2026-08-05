# Synthetic statement-location replay

This fixture exercises the complete cache-only statement extraction and RAG
indexing workflow using invented text. It contains no copied document content,
production identifiers, provider metadata, or archived model prompt.

`synthetic_replay.json` is intentionally small and readable. It provides one
synthetic Markdown document and the normalized extraction response that would
have been cached for its single chunk. The test generates a one-page PDF, OCR
geometry, the PDF line index, alignment shards, and the current extraction
cache key at runtime.

The replay asserts its expected statement offsets, locations, references,
chunk associations, diagnostics, and final document state directly. There is
no exporter or hash-based golden manifest. When behavior changes intentionally,
update the readable assertions and synthetic scenario together.

From `backend`, run:

```console
source .venv/bin/activate
uv run pytest -q \
  tests/app/document_pipeline/test_statement_location_replay.py
```
