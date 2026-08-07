# Math Reader Application

This package owns the FastAPI and Celery entry points, HTTP contracts, application
services, SQLAlchemy persistence, document pipelines, project-scoped chat and
retrieval, configuration, and observability boundaries.

Framework-neutral parsing, OCR artifact models, TeX extraction, reconciliation,
layout matching, selection algorithms, and chunking live under `doc_processing`.
The application admits those typed results, fences them against current durable
state, persists them, and exposes validated user-facing workflows.

## Structure

- `main.py` builds the FastAPI process, installs middleware and routers, composes
  process-owned chat, embedding, arXiv, OCR-settings, and diagnostic resources, and
  manages their lifespan. `api/` holds the top-level router and dependencies.
- `celery_app.py` configures the document-worker process, queue routing, logging,
  boot-time OCR preference, provider process state, embedding runtime, and task
  registration. `document_pipeline/` owns the stable OCR, statement, and RAG tasks.
- `core/`, `db/`, and `observability/` provide shared settings, public errors and
  request IDs, async persistence infrastructure, correlation, diagnostics, usage,
  and lifecycle recording.
- `projects/`, `documents/`, and `arxiv/` own workspace membership, document and
  artifact identity, document-facing routes, exact remote provenance, selection,
  alignment caches, PDFs, and chat anchors.
- `ingestion/`, `document_pipeline/`, and `rag/` carry source documents through OCR,
  statement extraction, chunking, embedding, durable task ownership, and retrieval.
- `statement_index/` persists resolved statements; `selection/` supplies shared
  values used by documents and chat.
- `chat/` owns durable project conversations, checkpointed agents, context, retained
  resumable streaming, edits, regeneration, and forks.
- `settings/` owns the user OCR preference file and HTTP settings boundary;
  `local_dev.py` composes local infrastructure, migrations, worker, API, and frontend
  processes for the repository launcher.

The root package stays side-effect light and facadeless; import concrete contracts.

## How it works

```text
browser / API client
    -> app.main:app -> middleware + typed route
    -> caller-owned SQL transaction and application services
    -> committed document/project/chat state
    -> optional source-fenced Celery publication

app.celery_app worker
    -> process_document_ocr_task
    -> process_document_statements_task
    -> process_document_rag_task
    -> current-source artifacts, statement index, chunks, and progress
```

The API and worker use separate sessions and resources. Routes commit worker-visible
state before publication. Tasks open disposable database resources, establish
correlation, verify authority, publish results, and continue the next eligible phase.

## Usage

The supported process entry points from `backend` are:

```sh
uv run uvicorn app.main:app --port 8000
uv run celery -A app.celery_app worker --queues=math_reader.ocr --concurrency=1
```

For the full local stack, use `uv run python -m app.local_dev`. Programmatic
composition may call `app.main.create_app(Settings(...))`.

## Key invariants

- Production database sessions are asynchronous, and repository methods generally
  flush without committing. Routes, services, and task boundaries explicitly own
  commit and rollback for complete multi-model operations.
- State needed by another process commits before queue publication. Task payloads
  contain stable IDs, safe configuration references, and correlation headers—not
  resolved credentials or provider payloads.
- Source PDF, OCR, alignment, statement, and RAG data are revision-fenced by hashes,
  versions, task/generation identity, and leases as appropriate. Stale work skips or
  fails without overwriting a newer document graph.
- Project membership is the authorization and scope boundary for document catalogs,
  chat context and tools, retrieval, and project-owned cleanup.
- Public requests and responses use strict app-owned schemas, standardized error
  envelopes, and request correlation. Persisted JSON is validated before exposure;
  malformed current app state is not silently repaired.
- The FastAPI lifespan owns process-local chat mutation, retained streams, agent
  runtime, arXiv transport, and startup maintenance. Celery owns its provider and
  embedding runtime; neither process may assume the other's in-memory state.
- Chat correctness currently assumes one trusted local user and one chat-serving API
  process. Its locks, active-run indexes, and retained bytes are not distributed
  coordination primitives.
- Observability is log-first and best effort. Telemetry failure must not replace a
  domain result, leak credentials or document content, or change pipeline behavior.
