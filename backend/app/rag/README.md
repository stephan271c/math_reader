# Application RAG

This package turns current OCR, PDF-layout, and statement-index artifacts into
validated, embedded `DocumentChunk` rows under durable document authority, then
provides project-scoped hybrid retrieval over those rows.

Application-specific deterministic chunking lives in `app.rag.chunking`; generic
lexical search normalization remains in `doc_processing.retrieval`. OCR production,
statement-index construction, Celery task wrapping, and chat-facing tool responses
belong to their respective application subsystems; this package adapts and persists
their shared facts.

## Structure

- `indexing.py` and `config.py`: application orchestration for loading current
  inputs, invoking the application chunker, embedding batches, recording stage
  diagnostics, and atomically publishing the completed result.
- `chunking/`: statement-aware chunk orchestration, configuration and diagnostics,
  and statement-record interpretation.
- `drafts.py` and `chunk_contracts.py`: immutable minimal chunk, membership, and
  embedding contracts between chunking and storage.
- `ownership.py` and `dispatch.py`: durable admission, queue publication,
  pipeline-generation and run-token fences, plan identity, completion, failure,
  and safe resumption.
- `repository.py`: checkpoint-row/vector persistence and source-fenced validation
  before one document's completed rows are published in place.
- `models.py`: the `DocumentChunk` ORM model and PostgreSQL HNSW/pg_textsearch
  indexes used by production retrieval.
- `embeddings.py`: the injectable embedding runtime and a process-local,
  single-flight SentenceTransformer cache shared by indexing and query search.
- `retrieval.py`, `retrieval_config.py`, and `retrieval_results.py`: project- and
  optional document-scoped pgvector/BM25 retrieval, reciprocal-rank fusion,
  transaction-local HNSW settings, and mechanical hydration of selected rows.

## How it works

```text
prepared document -> durable admission/reservation -> worker claims generation
    -> load current OCR/PDF + statement rows -> deterministic chunk plan
    -> claim plan -> resume/embed checkpoint batches -> source-fenced publish

project query -> query embedding + normalized BM25 terms
    -> authorized semantic and keyword candidates -> reciprocal-rank fusion
    -> alignment-resolved RetrievalResult citation geometry
```

`RAGIndexingService` records input-load, chunking, embedding, and vector-write
stages separately. It checkpoints chunk rows and vectors between embedding
batches; final publication validates those checkpoint rows and the current OCR
source in place, then marks the owning run complete in one transaction.

## Usage

Normal indexing is entered through `process_document_rag_task` in
`app.document_pipeline.tasks` after `DurableAdmittedRAGPhaseDispatcher` has
persisted admission and published the work. The chat retrieval tool constructs
`RetrievalService` with its request session, settings, and process-owned
`EmbeddingRuntime`, then passes an authorized project and optional document.

Recoverable interrupted indexing is explicitly resumed through
`POST /api/v1/documents/{document_id}/rag/retry`; compatible checkpoints are
retained and a new run token fences the previous worker. Import specific services,
protocols, DTOs, or repositories because `__init__.py` intentionally defines no
package-level facade.

## Key invariants

- A document has at most one live RAG run. Mutations are fenced by document ID,
  pipeline generation, run token, embedding plan, and active indexing state;
  delayed or duplicate workers cannot mutate a newer run or plan.
- Checkpoints belong to one deterministic chunk and embedding plan. A changed plan
  discards checkpoint rows. Final publication requires every stored chunk ID,
  canonical text/search text, Markdown span, statement-part membership, and
  embedding to equal the final immutable result; same-ID stale rows are rejected.
- Final publication is accepted only while the result's OCR revision is current
  and the required OCR Markdown, OCR blocks, and source PDF remain available.
- Markdown offsets are required zero-based half-open spans. Citation page and line
  geometry is resolved from the current alignment after retrieval and is never
  copied into chunk rows.
- Persisted statement and proof offsets are the selected application ranges.
  Chunking validates their structure and current-source bounds, protects them
  atomically, and does not compare semantic `statement_text` back to the OCR slice.
- `text` remains canonical display/citation and embedding input;
  `search_text` is a required normalized lexical representation. Retrieval
  hydrates minimal persisted metadata without silently repairing malformed rows.
- Production retrieval requires a PostgreSQL-bound `AsyncSession`. Both semantic
  and BM25 candidate branches enforce project scope before deterministic RRF.
- Embedding vectors must have the configured positive dimension and finite
  numeric values. One cache owner serializes model load and inference within a
  process; the `EmbeddingRuntime` protocol is the supported substitution seam.
