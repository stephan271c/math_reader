# Architecture

## 1. System Overview

Math Reader is a full-stack workspace for reading math-paper PDFs, processing them into structured OCR/statement/retrieval artifacts, and chatting over project-scoped documents. The repository also keeps the offline arXiv research pipeline that produced and evaluates the math-statement extraction workflow.

The codebase has three cooperating systems:

1. Product application stack:
- FastAPI exposes project, document, selection, and chat APIs.
- PostgreSQL stores projects, uploaded PDFs, OCR artifacts, derived statements, retrieval chunks, and chat history.
- Redis and Celery run long-lived OCR, statement extraction, and retrieval indexing work outside request/response latency.
- LangGraph powers the scoped PDF chat agent.
- Next.js provides the reader workspace, PDF viewer, project/document controls, and streaming chat UI.

2. Runtime document-processing library:
- `backend/doc_processing/document_pipeline` transforms OCR markdown and OCR layout blocks into resolved statements, layout regions, selection-alignment indexes, and retrieval chunks.
- The library is in-memory and persistence-agnostic; app-domain packages own database orchestration.

3. Offline research and evaluation pipeline:
- `backend/doc_processing/research_pipeline` still builds the arXiv-derived dataset, extracts source-side gold statements from TeX, runs LLM extraction over OCR markdown, resolves references, and evaluates candidate outputs.
- This flow remains file/artifact backed through `data/`, `processed_data/`, `processed_output/`, and `reports/`.

Shared domain libraries under `backend/doc_processing/` support both runtime and research flows:
- `latex_utils`: label, citation, reference, bibliography, and normalization utilities.
- `llm_io`: LiteLLM/OpenAI-compatible payload, discovery, and client helpers.
- `statement_verifier`: statement matching, scoring, reporting, and reference-aware evaluation.

### 1.1 Recent Architectural Shifts

Recent commits and working-tree changes materially shifted the system in these ways:

1. Runtime artifacts moved into database-backed app-domain services. Uploaded PDFs, OCR markdown/blocks, resolved statements, cached selection alignment, RAG manifests, vector chunks, and chat records are persisted in SQLAlchemy models instead of per-document workspace folders.

2. OCR and downstream processing are asynchronous. Uploads enqueue Celery OCR work; OCR success can enqueue statement extraction and RAG indexing when extraction settings are supplied.

3. Chat persistence is now FastAPI-owned. `chat_threads` and `chat_messages` tables store thread metadata, document scope, human messages, AI messages, and selection metadata. FastAPI streams graph responses over SSE and writes completed assistant messages back to the database.

4. Message edit and regenerate are explicit streaming API operations. Editing the latest human message deletes following messages, prunes the LangGraph checkpoint after that human message, and streams a replacement answer. Regenerating the latest assistant response deletes that response, prunes graph state after the preceding human message, and streams a new answer.

5. LangGraph chat uses a small `StateGraph` rather than a monolithic agent wrapper. `pdf_chat.py` binds runtime tools to the selected chat model, loops through a `ToolNode`, and stores checkpoints through the configured checkpointer.

6. Active PDF selection is now prompt context, not a tool. The current PDF name and active selection text/pages are injected into the system prompt from `PdfChatContext`; chat tools focus on scoped document listing, semantic retrieval, and document/chunk inspection.

7. Selection resolution gained a cached alignment index. OCR stores `selection_alignment_json` on `DocumentArtifact`; selection resolution first tries that cached PDF-line-to-markdown index and falls back to geometry/text matching when needed. Raw PDF selection edges are preserved when markdown alignment narrows the user's selection too aggressively.

8. Retrieval is semantic. `sentence-transformers` embeds chunks with `microsoft/harrier-oss-v1-0.6b`, stores 1024-dimensional vectors, uses pgvector cosine similarity on PostgreSQL, and uses a numpy fallback for SQLite/test mode.

9. Database text and JSON writes are sanitized. Custom SQLAlchemy types strip NUL characters from strings, text, and JSON before binding to avoid PostgreSQL write failures from OCR/LLM payloads.

10. The frontend reader became a product UI. It supports project switching, PDF upload/retry, multi-document tabs, EmbedPDF selection capture, selection-aware prompts, local LLM settings, SSE chat streaming, edit/regenerate controls, loading indicators for stalled streams, and PDF highlight visualization from tool results.

## 2. Core Components

### 2.1 Frontend Reader Workspace (`frontend/app`)

This is the user-facing Next.js application.

- `src/app/page.tsx`: dynamically imports `AppWorkspace` with SSR disabled.
- `src/components/app-workspace.tsx`: composes project, selection, thread, stream, and PDF-viewer providers.
- `src/components/reader-workspace.tsx`: CSS Grid shell for navigation, PDF viewer, and chat.
- `src/components/navigation-sidebar.tsx`: project/thread navigation, document scope controls, upload entrypoint, status display, and retry affordances.
- `src/components/document-upload.tsx`: validates local PDFs and submits multipart uploads.
- `src/components/pdf-viewer-center.tsx`: EmbedPDF-based multi-document viewer with selection and highlight support.
- `src/components/chat-panel.tsx`: chat input, SSE stream rendering, pending selection display, regenerate, edit, stop/loading behavior, and settings integration.
- `src/components/settings-dialog.tsx`: local configuration for agent and extraction LLM values.
- `src/components/thread/`: human/assistant messages, markdown rendering, tool-call display, command bars, and agent-inbox UI.
- `src/providers/Project.tsx`: project/document state loaded from FastAPI.
- `src/providers/PdfViewer.tsx`: open-document tabs, active document, selection capture, and highlight target coordination.
- `src/providers/Thread.tsx`: thread discovery and URL-backed active thread state.
- `src/providers/Stream.tsx`: FastAPI chat streaming client, optimistic message updates, edit/regenerate state transitions, and message reload.
- `src/lib/backend-api.ts`: REST calls for projects, documents, upload, retry, PDF bytes, and selection resolution.
- `src/lib/chat-api.ts`: FastAPI chat thread/message APIs and SSE parsing.
- `src/lib/chat-scope.ts`: constructs `ChatRunContext`, human messages, and submit payloads from project/document/selection/settings state.
- `src/lib/embedpdf-selection.ts`: converts EmbedPDF selections into backend-compatible selection payloads and preserves raw PDF text.
- `src/lib/pdf-highlights.ts`: normalizes highlight regions from retrieval/tool payloads for viewer display.
- `src/lib/settings-store.ts`: Zustand/localStorage store for agent and extraction model settings.

The frontend talks to two backend surfaces:
- FastAPI REST/SSE endpoints under `/api/v1/...`.
- A Next.js API proxy under `/api/documents/[documentId]/pdf` for inline PDF byte fetching from FastAPI.

### 2.2 FastAPI Application Backend (`backend/app`)

This package is the product backend.

- `main.py`: creates the FastAPI app, configures CORS for local frontend development, initializes the LangGraph checkpointer/graph during lifespan, and starts OCR runtime verification when configured.
- `api/router.py`: registers project, document, and chat routers under the configured API prefix.
- `core/config.py`: environment-driven settings for database, pgvector dimensions, embeddings, LLM routing, Redis/Celery, OCR runtime, and task time limits.
- `db/session.py`: async SQLAlchemy engine/session factory.
- `db/types.py`: pgvector type helper plus NUL-stripping string/text/JSON bind types.
- `db/models.py`: central ORM model registry imported by Alembic, tests, FastAPI startup, and Celery startup so SQLAlchemy mapper metadata is populated intentionally.
- App-domain packages:
  - `projects/`: project models, schemas, repository, routes, upload/link/remove endpoints.
  - `documents/`: document models, status enum, schemas, repository, routes, PDF bytes, OCR retry, and selection endpoint wiring.
  - `chat/`: chat models, enum, schemas, repository, routes, and `graph/` runtime.
  - `ingestion/`: upload registration, OCR execution, OCR runtime management, statement extraction orchestration, and OCR/statement Celery tasks.
  - `rag/`: chunk model, embedding model access, indexing orchestration, chunk persistence, retrieval, and RAG task implementation.
  - `selection/`: PDF selection-to-OCR-markdown resolution.
  - `alignment/`: cached selection-alignment index build/currentness service.
  - `shared/`: cross-cutting Pydantic primitives such as ORM serialization and geometry rectangles.

The REST surface is deliberately product-oriented. Public routes currently cover project/document management, PDF bytes, selection resolution, and chat. Statement extraction and RAG indexing are implemented as app-domain services/tasks rather than standalone public API routes.

### 2.3 Domain Model and Persistence

The application model centers on projects, documents, artifacts, chunks, and chat.

- `Project`: user-visible workspace bucket with a unique name.
- `ProjectDocument`: many-to-many join between projects and documents.
- `Document`: PDF metadata and processing status.
- `DocumentArtifact`: heavyweight per-document payloads:
  - `source_pdf`
  - `ocr_markdown`
  - `ocr_blocks_json`
  - `resolved_statements_json`
  - `statement_highlights_json` legacy/compatibility field, cleared by the current statement pipeline
  - `rag_manifest_json`
  - `selection_alignment_json`
- `DocumentChunk`: retrieval chunk text, source offsets, metadata, and optional embedding vector.
- `ChatThread`: project-owned thread with persisted document scope.
- `ChatMessage`: persisted human/AI message content and optional metadata, including selection metadata on human messages.

Document statuses are explicit and reflect partial progress/failure:
- `uploaded`
- `ocr_pending`
- `ocr_ready`
- `statements_pending`
- `statements_ready`
- `indexing_pending`
- `chunks_pending`
- `indexed`
- `failed`
- `statement_failed`
- `indexing_failed`

Repository classes keep persistence logic out of route handlers:
- `projects/repository.py`: project CRUD and project/document membership.
- `documents/repository.py`: document/artifact creation, OCR persistence, statement persistence, selection-alignment persistence, and project-id lookup.
- `chat/repository.py`: thread/message CRUD, message update/delete for edit/regenerate, and thread timestamp updates.
- `rag/repository.py`: chunk replacement and RAG manifest persistence.

Pydantic schemas live with their owning domains: `projects/schemas.py`, `documents/schemas.py`, `chat/schemas.py`, `ingestion/schemas.py`, and `selection/schemas.py`. Shared schema primitives live in `shared/schemas.py`. Domain package roots are intentionally not public export surfaces; imports should target concrete modules such as `app.documents.schemas` or `app.ingestion.tasks`.

### 2.4 Upload, OCR, Statement, and Indexing Jobs

The runtime document lifecycle is split across product-domain app packages and Celery tasks.

- `ingestion/ingest.py`:
  - reads uploaded PDFs
  - computes SHA-256 checksums
  - creates `Document` and `DocumentArtifact(source_pdf=...)`
  - links the document to a project
  - sets `ocr_pending` when auto-OCR is enabled
  - enqueues OCR and marks failures when Redis/Celery enqueueing fails
  - supports OCR retry and linking existing documents to projects

- `ingestion/ocr.py`:
  - loads source PDF bytes from the database
  - ensures GLM-OCR runtime availability through `OcrRuntimeManager`
  - runs `glmocr` against a temporary PDF file
  - strips NUL characters from OCR markdown/JSON
  - builds and stores `selection_alignment_json` when possible
  - stores OCR markdown/blocks and transitions to `ocr_ready`

- `ingestion/statements.py`:
  - `StatementExtractionService.run_statement_extraction(...)` reads OCR artifacts, calls the in-memory statement pipeline, stores resolved statements, clears legacy statement highlights, and transitions to `statements_ready`

- `rag/indexing.py` and `rag/repository.py`:
  - `RAGIndexingService.run_rag_chunking(...)` reads OCR/resolved statements, creates retrieval chunks and a manifest, embeds chunks, stores `DocumentChunk` rows, and transitions to `indexed`

- `ingestion/tasks.py`:
  - Celery OCR task
  - optionally enqueues statement extraction after OCR when extraction config is supplied
  - Celery statement extraction task

- `rag/tasks.py`:
  - Celery RAG/indexing task
  - transitions failures to `statement_failed` or `indexing_failed`

- `celery_app.py`:
  - Celery configuration and queue routing.
  - Task routing uses `Settings.worker_queue_name`, which prefers `DOCUMENT_PIPELINE_QUEUE_NAME` and falls back to the legacy `OCR_QUEUE_NAME`.

The current Docker Compose setup runs PostgreSQL, Redis, the OCR container, and a Celery worker. FastAPI and the frontend are run separately during local development.

### 2.5 Runtime Document Pipeline (`backend/doc_processing/document_pipeline`)

This package contains reusable, in-memory document transformations.

- `contracts.py`: dataclasses for extraction, enrichment, statement pipeline, and RAG chunking configuration. Runtime defaults live with this module.
- `statement_pipeline.py`: chunks OCR markdown, calls the shared LLM extraction path, flattens statement payloads, resolves references, links equation regions, and attaches offsets/highlight regions to statements.
- `rag_chunking.py`: statement-aware chunk generation for retrieval storage.
- `markdown_parsing.py`: markdown sentence and block parsing.
- `statement_offsets.py`: fuzzy/span-based offset recovery from OCR markdown.
- `document_layout.py`: `DocumentLayoutContext` factory that centralizes OCR block parsing, PDF line indexing, and layout resolver construction.
- `layout_regions.py`, `layout_region_types.py`, `layout_region_helpers.py`, `candidate_lines.py`, `fragment_alignment.py`: layout-region resolution, token alignment, fuzzy/gapped line matching, and geometry conversion.
- `pdf_line_index.py`: PyMuPDF-backed line-level PDF spatial indexing.
- `selection_alignment.py`: cached PDF-line-to-markdown alignment index builder and freshness validator.

This library does not know about SQLAlchemy or Celery. App-domain services pass OCR inputs in and persist returned dictionaries/chunks.

### 2.6 LangGraph Chat Runtime (`backend/app/chat/graph`)

This package powers scoped document chat.

- `langgraph.json`: registers `pdf_chat` as the graph entrypoint, points LangGraph HTTP at the FastAPI app bridge, and configures the checkpointer factory.
- `pdf_chat.py`: builds a `StateGraph(MessagesState, context_schema=PdfChatContext)` with an `agent` node and a `ToolNode`; binds tools to the runtime-selected chat model; injects current PDF/selection into the system prompt.
- `types.py`: typed runtime context and selection/document summary contracts.
- `chat_model.py`: creates `ChatLiteLLM` from frontend context settings or backend defaults; validates provider/reasoning options; exposes `EchoChatModel` for tests.
- `tools.py`: scoped tool implementations:
  - `list_scoped_documents`
  - `retrieve_scoped_context`
  - `get_document_context`
- `scope.py`: `ChatScope` and config-scope helpers retained for validation utilities.
- `checkpointer.py`: PostgreSQL checkpointer in normal operation, memory fallback for SQLite/test mode.
- `webapp.py`: exposes the FastAPI app to LangGraph's HTTP runtime.

Every chat run receives a `PdfChatContext` containing:
- `project_id`
- `document_ids`
- optional active `selection`
- optional `currentPdfName`
- agent model/API key/provider/base URL/reasoning effort

Tools validate document scope against the project before reading chunks or OCR artifacts.

### 2.7 RAG and Selection Services

- `rag/embeddings.py`: LRU-cached `SentenceTransformer` loader and `embed_texts`/`embed_query` helpers.
- `rag/retrieval.py`: semantic retrieval over `DocumentChunk.embedding`; pgvector cosine search on PostgreSQL and numpy cosine search for SQLite/test mode.
- `rag/indexing.py`: app-level RAG indexing orchestration over pure chunking, embeddings, and persistence.
- `rag/repository.py`: chunk replacement and RAG manifest persistence.
- `selection/resolution.py`: resolves frontend PDF selections to OCR markdown by using cached selection alignment when current, rebuilding it if stale/missing, and preserving raw PDF text edges when alignment omits reliable selected text.

The chat path can use indexed chunks when available. Selection resolution and prompt injection also let users ask about a highlighted area of an OCR-ready document before the full RAG index exists.

### 2.8 Offline Research Pipeline (`backend/doc_processing/research_pipeline`)

The research pipeline remains stage-based and artifact-driven.

- `s01_ingest`: filters arXiv metadata, samples papers, and downloads sources.
- `s02_tex_extract`: extracts theorem-like statements, proofs, labels, equations, references, and bibliography metadata from TeX source.
- `s03_ocr_prep`: documents OCR handoff and splits OCR markdown into bounded chunks.
- `s04_llm_inference`: runs LiteLLM/OpenAI-compatible extraction and reference-audit jobs.
- `s05_postprocess`: resolves cross-part references, links equations, merges audits, and performs layout/format migrations.
- `s06_analysis`: verifies candidate outputs, compares models, audits reference quality, and writes reports.

This pipeline integrates through files, not the product database.

### 2.9 Shared Libraries and Tests

- `latex_utils`: shared parsing and normalization for labels, citations, references, environments, bibliography entries, and reference semantics.
- `llm_io`: provider payload normalization, LiteLLM client setup, model path discovery, and inference artifact helpers.
- `statement_verifier`: candidate-vs-gold statement matching, policy evaluation, scoring, recovery, reporting, and reference-aware analysis.

Tests are split by architectural layer:
- `backend/tests/app/`: API routes, chat streaming/edit/rerun, repositories, app-domain services, OCR tasks, document pipeline persistence, selection resolution, migrations, and LangGraph behavior.
- `backend/tests/doc_processing/`: document pipeline algorithms, selection alignment, TeX extraction, reference resolution, LLM payload handling, and statement verification.
- `frontend/app/src/**/*.test.ts`: frontend utility tests for chat APIs/state, scope construction, document status, projects, PDF viewer state, highlights, and EmbedPDF selection conversion.

## 3. File Tree

Generated data directories, caches, dependency folders, and large experiment outputs are shown at a high level or omitted.

```text
.
├── AGENTS.md                                      # workspace instructions
├── README.md                                      # top-level runbook
├── architecture.md                                # this document
├── compose.yaml                                   # Postgres, Redis, OCR, Celery worker
├── scripts/
│   └── build_glmocr_image.sh                      # local OCR image build helper
├── math_papers_open_license.csv                   # filtered arXiv manifest
├── math_papers_sample_1000.csv                    # sampled experiment manifest
├── reference_audit_mismatches.csv                 # analysis output
├── backend/
│   ├── pyproject.toml                             # Python dependencies/tooling
│   ├── uv.lock
│   ├── langgraph.json                             # LangGraph graph/http/checkpointer config
│   ├── alembic.ini
│   ├── project_paths.py                           # canonical repository/data roots
│   ├── alembic/
│   │   ├── env.py
│   │   └── versions/
│   │       ├── 0001_project_pdf_chat_scaffold.py
│   │       ├── 0002_drop_project_description.py
│   │       ├── 0003_enforce_unique_project_name.py
│   │       ├── 0004_add_fastapi_chat_tables.py
│   │       └── 0005_add_selection_alignment.py
│   ├── app/
│   │   ├── main.py                                # FastAPI app factory/lifespan/CORS
│   │   ├── celery_app.py                          # Celery app config
│   │   ├── api/
│   │   │   ├── dependencies.py                    # DB session dependency
│   │   │   └── router.py                          # route registration
│   │   ├── core/
│   │   │   └── config.py                          # env-driven settings
│   │   ├── db/
│   │   │   ├── base.py                            # ORM base/mixins
│   │   │   ├── models.py                          # central ORM import registry
│   │   │   ├── session.py                         # async engine/session factory
│   │   │   └── types.py                           # pgvector + NUL-stripping types
│   │   ├── alignment/
│   │   │   └── service.py                         # selection-alignment build/cache service
│   │   ├── chat/
│   │   │   ├── enums.py                           # chat enums
│   │   │   ├── models.py                          # ChatThread, ChatMessage
│   │   │   ├── repository.py                      # thread/message persistence
│   │   │   ├── routes.py                          # threads/messages/SSE edit/rerun/run
│   │   │   ├── schemas.py                         # chat route contracts
│   │   │   └── graph/
│   │   │       ├── chat_model.py                  # ChatLiteLLM factory/test model
│   │   │       ├── checkpointer.py                # Postgres/memory checkpointer
│   │   │       ├── pdf_chat.py                    # StateGraph agent/tool loop
│   │   │       ├── scope.py                       # scope dataclass/helpers
│   │   │       ├── tools.py                       # scoped retrieval/document tools
│   │   │       ├── types.py                       # PdfChatContext and selection types
│   │   │       └── webapp.py                      # FastAPI bridge for LangGraph runtime
│   │   ├── documents/
│   │   │   ├── enums.py                           # document status enum
│   │   │   ├── models.py                          # Document and DocumentArtifact
│   │   │   ├── repository.py                      # document/artifact persistence
│   │   │   ├── routes.py                          # documents, PDF bytes, retry, selection
│   │   │   └── schemas.py                         # document route contracts
│   │   ├── ingestion/
│   │   │   ├── ingest.py                          # upload/link/retry/enqueue
│   │   │   ├── ocr.py                             # GLM-OCR execution/persistence
│   │   │   ├── runtime.py                         # OCR Docker/runtime management
│   │   │   ├── schemas.py                         # extraction pipeline config
│   │   │   ├── statements.py                      # statement extraction orchestration
│   │   │   └── tasks.py                           # OCR and statement Celery tasks
│   │   ├── projects/
│   │   │   ├── models.py                          # Project and ProjectDocument
│   │   │   ├── repository.py                      # project/member persistence
│   │   │   ├── routes.py                          # project CRUD, upload, links
│   │   │   └── schemas.py                         # project route contracts
│   │   ├── rag/
│   │   │   ├── models.py                          # DocumentChunk
│   │   │   ├── embeddings.py                      # sentence-transformers embeddings
│   │   │   ├── indexing.py                        # RAG indexing orchestration
│   │   │   ├── repository.py                      # chunk/manifest persistence
│   │   │   ├── retrieval.py                       # vector retrieval
│   │   │   └── tasks.py                           # RAG Celery task implementation
│   │   ├── selection/
│   │   │   ├── resolution.py                      # PDF selection to OCR markdown
│   │   │   └── schemas.py                         # selection route contracts
│   │   ├── shared/
│   │   │   └── schemas.py                         # ORMModel and Rect primitives
│   │   └── utils/
│   │       └── sanitization.py                    # recursive NUL stripping
│   ├── doc_processing/
│   │   ├── prompts/
│   │   │   ├── extract_refs.md
│   │   │   └── extract_statements.md
│   │   ├── document_pipeline/
│   │   │   ├── contracts.py
│   │   │   ├── document_layout.py
│   │   │   ├── fragment_alignment.py
│   │   │   ├── layout_regions.py
│   │   │   ├── pdf_line_index.py
│   │   │   ├── rag_chunking.py
│   │   │   ├── selection_alignment.py
│   │   │   ├── statement_offsets.py
│   │   │   └── statement_pipeline.py
│   │   ├── latex_utils/                          # reference/label/citation utilities
│   │   ├── llm_io/                               # LLM client/payload/path helpers
│   │   ├── research_pipeline/                    # s01-s06 offline workflow
│   │   └── statement_verifier/                   # matching/scoring/reporting engine
│   ├── ocr_runtime/
│   │   └── Dockerfile                            # vLLM/GLM-OCR runtime image
│   └── tests/
│       ├── app/                                  # API/app-domain/chat/task tests
│       └── doc_processing/                       # algorithm/research tests
├── frontend/
│   ├── package.json                              # pnpm/turbo workspace root
│   ├── pnpm-workspace.yaml
│   ├── pnpm-lock.yaml
│   ├── turbo.json
│   └── app/
│       ├── package.json                          # Next.js app package
│       ├── next.config.mjs
│       ├── tailwind.config.js
│       ├── tsconfig.json
│       └── src/
│           ├── app/
│           │   ├── api/documents/[documentId]/pdf/route.ts
│           │   ├── layout.tsx
│           │   └── page.tsx
│           ├── components/
│           │   ├── app-workspace.tsx
│           │   ├── reader-workspace.tsx
│           │   ├── navigation-sidebar.tsx
│           │   ├── document-upload.tsx
│           │   ├── pdf-viewer-center.tsx
│           │   ├── chat-panel.tsx
│           │   ├── settings-dialog.tsx
│           │   ├── thread/
│           │   └── ui/
│           ├── lib/
│           │   ├── backend-api.ts
│           │   ├── chat-api.ts
│           │   ├── chat-scope.ts
│           │   ├── chat-stream-state.ts
│           │   ├── chat-types.ts
│           │   ├── embedpdf-selection.ts
│           │   ├── pdf-highlights.ts
│           │   ├── pdf-viewer-state.ts
│           │   └── settings-store.ts
│           └── providers/
│               ├── PdfViewer.tsx
│               ├── Project.tsx
│               ├── Stream.tsx
│               ├── Thread.tsx
│               └── client.ts
├── data/                                         # downloaded sources/gold artifacts
├── processed_data/                               # OCR chunks/intermediate outputs
├── processed_output/                             # normalized/resolved model outputs
├── reports/                                      # verification and analysis reports
└── artifacts/                                    # OCR runtime mount/cache; may be absent locally
```

## 4. Data Flow & Interactions

### 4.1 Product Document Lifecycle

1. Project setup:
- The frontend loads projects from `GET /api/v1/projects`.
- The selected project defines the active document and chat scope.

2. Upload:
- The frontend posts a PDF to `POST /api/v1/projects/{project_id}/documents/upload`.
- Optional extraction settings can be sent with the upload form.
- `DocumentIngestService` stores PDF bytes, metadata, checksum, project linkage, and initial status.
- If auto-OCR is enabled, it enqueues `process_document_ocr_task`.

3. OCR:
- The Celery worker loads PDF bytes from `DocumentArtifact.source_pdf`.
- `OcrRuntimeManager` ensures the GLM-OCR endpoint/container is reachable.
- `DocumentOcrService` runs OCR and stores markdown, OCR blocks, and selection alignment.
- Status moves to `ocr_ready`; if extraction config was supplied, the OCR task enqueues statement extraction.

4. Statement extraction:
- `process_document_statements_task` sets `statements_pending`.
- `StatementExtractionService.run_statement_extraction(...)` calls the in-memory statement pipeline.
- Resolved statements and attached offsets/regions are stored in `resolved_statements_json`.
- Status moves to `statements_ready`; the task enqueues RAG indexing.

5. RAG indexing:
- `process_document_rag_task` sets `indexing_pending`.
- `RAGIndexingService.run_rag_chunking(...)` calls runtime chunking to create statement-aware chunks.
- `rag/embeddings.py` embeds chunk text.
- `RAGRepository` writes `DocumentChunk` rows and stores the RAG manifest.
- `rag_manifest_json` is stored and status moves to `indexed`.

Failure states are explicit:
- OCR enqueue/runtime failures use `failed`.
- statement extraction failures use `statement_failed`.
- indexing failures use `indexing_failed`.

### 4.2 Reader and PDF Flow

1. The frontend loads project documents from `/api/v1/projects/{project_id}/documents`.
2. Opening a document adds it to PDF viewer state and requests bytes through the Next.js proxy route.
3. The proxy fetches `GET /api/v1/documents/{document_id}/pdf`.
4. EmbedPDF renders the bytes and reports active document, text, raw PDF text, and selection rectangles.
5. Selection payloads can be resolved through `POST /api/v1/documents/{document_id}/selection/resolve`.
6. Resolved selections are stored as pending frontend state and attached to the next human chat message.

Open PDF tabs define the default document scope for new chat runs.

### 4.3 Chat Flow

1. The frontend builds a `ChatRunContext` from:
- project ID
- selected/open document IDs
- optional pending selection
- current PDF name
- agent LLM settings from local storage

2. For a new message:
- `StreamProvider` optimistically appends the human message.
- It creates a thread if none is active.
- It posts to `POST /api/v1/chat/threads/{thread_id}/runs/stream`.

3. FastAPI:
- validates project/document scope
- persists the human message, including selection metadata when present
- builds `PdfChatContext`
- streams LangGraph events as SSE:
  - `message_start`
  - `step_start`
  - `step_end`
  - `text_delta`
  - `message_end`
  - `error`
  - `done`

4. LangGraph:
- receives context through `runtime.context`
- injects current PDF and active selection into the system prompt
- selects a chat model from frontend context settings or backend settings
- calls tools when needed
- checkpoints graph state under the thread ID

5. Tool calls:
- `list_scoped_documents` lists documents available in scope.
- `retrieve_scoped_context` embeds the query and retrieves semantically similar chunks.
- `get_document_context` fetches OCR markdown or a specific chunk for a scoped document.

6. Completion:
- FastAPI accumulates streamed assistant text.
- On successful completion, it writes a `ChatMessage(role=ai)` row and updates the thread title/timestamp.
- The frontend finalizes the assistant message and refreshes thread previews.

7. Edit/regenerate:
- Regenerate is allowed for the latest assistant message only.
- Edit is allowed for the latest human message only.
- Both operations delete/rewrite persisted messages and prune LangGraph checkpoint state before streaming the replacement answer.

### 4.4 Retrieval and Selection Flow

Retrieval path:
- Chunks are embedded at index time.
- Query embeddings are generated at retrieval time.
- PostgreSQL uses pgvector cosine distance; SQLite/test mode loads embeddings and ranks with numpy cosine similarity.

Selection path:
- OCR builds `selection_alignment_json` from markdown, OCR blocks, and PDF line geometry.
- Selection resolution validates the cached index against hashes/version.
- When current, selected PDF line rectangles map directly to markdown fragments and source offsets.
- Raw PDF text is preserved when edge matching shows the alignment omitted reliable selected prefix/suffix text.
- The resolved selection text is passed into the next chat prompt and stored with the human message.

### 4.5 Offline Research Flow

1. `s01_ingest` filters metadata, samples papers, and downloads source archives into `data/`.
2. `s02_tex_extract` produces gold `statements.json` from TeX source.
3. `s03_ocr_prep` splits OCR markdown into part files.
4. `s04_llm_inference` runs statement extraction and reference-audit jobs.
5. `s05_postprocess` resolves references and writes resolved artifacts.
6. `s06_analysis` and `statement_verifier` compare candidate outputs against gold artifacts and write reports.

This branch is independent of FastAPI/Celery/Next.js runtime state.

### 4.6 Boundaries

- Frontend state is optimistic and user-facing; FastAPI/database state is authoritative.
- App-domain packages own their models, schemas, repositories, routes, services, and tasks; code should import concrete modules rather than package-root re-exports.
- `app/ingestion`, `app/rag`, `app/selection`, and `app/alignment` bridge route/task orchestration to persistence and domain libraries.
- `doc_processing/document_pipeline` should remain free of database, Celery, and HTTP dependencies.
- Chat tools are scoped by project/document context and should not perform global document search.
- Research stages communicate through stable file artifacts; product runtime communicates through database records and SSE.

## 5. Tech Stack

### 5.1 Backend and Processing

- Python `>=3.13`
- `uv` for package/runtime management
- FastAPI for HTTP APIs
- SQLAlchemy 2 async ORM
- Alembic migrations
- PostgreSQL with pgvector
- Redis and Celery for background jobs
- GLM-OCR `0.1.5` on a vLLM-based OCR runtime
- LangGraph for chat orchestration and checkpointed graph state
- LangChain/LiteLLM-compatible chat model integration through `langchain-litellm`
- `sentence-transformers` with `microsoft/harrier-oss-v1-0.6b`
- PyMuPDF for PDF line geometry
- `rapidfuzz` for matching/scoring
- `pandas` and `kagglehub` for research ingestion workflows
- `pytest` and `pytest-asyncio` for backend tests

### 5.2 Frontend

- pnpm workspace with Turborepo
- Next.js 15
- React 19
- TypeScript
- Tailwind CSS
- Radix UI primitives
- EmbedPDF React viewer
- Zustand for local settings persistence
- `nuqs` for URL/query-state synchronization
- `sonner` for notifications
- `lucide-react` for icons
- Node's test runner with `tsx` for frontend utility tests

### 5.3 Infrastructure

- `compose.yaml` provisions:
  - `pgvector/pgvector:pg18-trixie`
  - Redis 7
  - GLM-OCR/vLLM service
  - Celery OCR/pipeline worker
- FastAPI allows local frontend CORS origins on `localhost:3000` and `127.0.0.1:3000`.
- OCR can be managed by the app through Docker or provided as an external endpoint.
- LangGraph uses the same FastAPI app bridge and PostgreSQL-backed checkpointing in normal operation.

### 5.4 Architectural Patterns

- Domain-oriented app architecture:
  - shared parsing/evaluation libraries
  - runtime document transformations
  - DB-backed app-domain packages with colocated models, schemas, repositories, routes, services, and tasks
  - FastAPI routes and LangGraph tools
  - Next.js reader UI
- Repository pattern for database access.
- App-domain service layer for ingestion/OCR, statement extraction, RAG, and selection orchestration.
- Background job pattern for OCR, statement extraction, and indexing.
- Graph-based agent loop for chat with tool calls and checkpointed state.
- Context-scoped tools for project/document-bounded chat.
- SSE streaming for chat events and token deltas.
- Optimistic frontend state with authoritative server persistence.
- File-system message bus for the offline research pipeline.
- Database materialization for runtime artifacts.
- Graceful degradation:
  - memory checkpointer for SQLite/test mode
  - numpy vector search fallback for SQLite/test mode
  - OCR-markdown/document context remains available even before full indexing

### 5.5 Current Constraints

- Public APIs do not yet expose manual statement/RAG pipeline execution; those flows are app-service/task-level.
- Extraction settings can be supplied at upload/retry time for automatic post-OCR processing, while regular chat uses separate agent settings from the frontend.
- Chat edit/regenerate are intentionally limited to the latest human/assistant turn because the server prunes persisted messages and graph checkpoint state linearly.
- The repository intentionally contains both product runtime code and research/experiment code, so not every directory participates in the live application path.
