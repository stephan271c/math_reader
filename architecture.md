# Architecture

## 1. System Overview

Math Reader is a full-stack workspace for reading math-paper PDFs, processing them into structured OCR/statement/retrieval artifacts, and chatting over project-scoped documents. The repository also keeps the offline arXiv research pipeline that produced and evaluates the math-statement extraction workflow.

The codebase has three cooperating systems:

1. Product application stack:
- FastAPI exposes project, document, annotation, selection, and chat APIs.
- PostgreSQL stores projects, uploaded PDFs, OCR artifacts, page-alignment shards, normalized statements, retrieval chunks, chat anchors, and chat history.
- Redis and Celery run OCR, statement extraction, and retrieval indexing outside request/response latency.
- LangChain/LangGraph power the scoped PDF chat agent with PostgreSQL checkpointing.
- Next.js provides the reader workspace, PDF viewer, project/document controls, structured annotation autosave, chat anchors, and AI SDK streaming chat UI.

2. Runtime document-processing library:
- Capability packages under `backend/doc_processing/` transform OCR markdown and OCR layout blocks into resolved statements, layout regions, selection-alignment shards, and retrieval chunks.
- The library is in-memory and persistence-agnostic; app-domain packages own database orchestration.

3. Offline research and evaluation pipeline:
- `backend/doc_processing/research_pipeline` builds the arXiv-derived dataset, extracts source-side gold statements from TeX, runs LLM extraction over OCR markdown, resolves references, and evaluates candidate outputs.
- This flow remains file/artifact backed through `data/`, `processed_data/`, `processed_output/`, and `reports/`.

Shared domain libraries under `backend/doc_processing/` support both runtime and research flows:
- `latex_utils`: label, citation, reference, bibliography, and normalization utilities.
- `llm_io`: LiteLLM/OpenAI-compatible payload, discovery, and client helpers.
- `matching`: shared token/span matching and fuzzy scoring primitives.

### 1.1 Recent Architectural Shifts

Recent commits and working-tree changes materially shifted the system in these ways:

1. Statement persistence is normalized. `DocumentArtifact.resolved_statements_json` has been removed; runtime statement extraction now materializes rows in `document_statements` and `document_statement_labels` through `app.statement_index`.

2. RAG indexing reads statements from the normalized statement index. `StatementIndexService.get_resolved_payload(...)` reconstructs the payload shape needed by the pure chunking library; automatic statement publication and explicit application resume are the only RAG admission boundaries.

3. Selection alignment is page-sharded. Cached alignment moved from a single artifact JSON field to `document_alignment_pages`, keyed by document and page index with source hashes and alignment version metadata.

4. Document annotation state became part of the document domain. `DocumentArtifact` stores a bounded native EmbedPDF transfer snapshot and annotation revision alongside one immutable source PDF. Stamp appearance bytes are base64-encoded in the snapshot, and explicit Close flushes dirty state before the viewer document closes.

5. Chat selection geometry became document-owned. `document_chat_anchors` stores ordered, message-associated submitted-selection provenance separately from the at-most-one stable visible anchor frozen for a thread; selected-thread highlights are queried separately and rendered as transient viewer annotations.

6. Each persisted human chat message owns a private versioned turn-context snapshot containing its frozen model context, selections, reading-position state, project-document deltas, and mentioned statements. Public chat history contains only human and AI rows.

7. The chat runtime lives under `app/chat/agent`. It uses `langchain.agents.create_agent(...)` with middleware, runtime context, scoped tools, tool-call safety middleware, and a LangGraph checkpointer initialized by FastAPI lifespan.

8. Chat responses use the Vercel AI SDK UI Message Stream Protocol v1. A process-owned retained producer encodes chunks once for bounded active replay, persists completed tool UI parts in `ChatMessage.metadata_json.ui_parts`, and leaves reasoning chunks live-only.

9. Framework-native Edit and Reload/Retry map to the same process-owned stream admission. The backend still limits replacements to the canonical latest eligible turn, selects checkpoint ancestry, and installs canonical messages only after atomically persisting a successful replacement.

10. API client code generation is part of the frontend contract. FastAPI route `operation_id` values feed `@hey-api/openapi-ts`, producing `frontend/src/lib/api-client/`; handcrafted frontend modules wrap the generated REST and SSE calls.

11. Reference analysis tooling expanded. Reference sweeps now surface one-sided structured/programmatic mismatches with nearest counterpart diagnostics, and new stage-6 utilities build gold review queues, aggregate reference verifier reports, build balanced eval sets, and inventory benchmark refactors.

12. Domain package roots are intentionally narrow, and callers import concrete modules instead of broad package-root re-exports.

13. Document processing uses destructive generations instead of copied artifact fingerprints. A new generation atomically invalidates downstream work, every later write is generation-fenced, and embedding writes additionally require the active RAG run token.

14. Durable resume is intentionally limited to expensive repeatable work. Statement extraction commits one cache row per completed LLM part, and RAG indexing commits validated embedding batches into nullable chunk embeddings. OCR, statement enrichment/index publication, and chunk-plan publication are atomic and rerun as whole units.

## 2. Core Components

### 2.1 Frontend Reader Workspace (`frontend`)

This is the user-facing Next.js application.

- `src/app/page.tsx`: renders the workspace shell behind a Suspense boundary.
- `src/views/WorkspacePage/WorkspaceRuntime.tsx`: composes workspace scope, navigation, project actions, selection, PDF-viewer, and reader UI providers.
- `src/sections/workspace/reader-workspace.tsx`: CSS Grid shell for navigation, PDF viewer, and chat.
- `src/sections/navigation/navigation-sidebar.tsx`: project/thread navigation, document scope controls, upload entrypoint, status display, and retry affordances.
- `src/sections/navigation/document-upload.tsx`: validates local PDFs and submits multipart uploads with optional extraction settings.
- `src/sections/pdf-viewer/pdf-viewer-center.tsx`: EmbedPDF-based multi-document viewer with selection, annotation, highlight, and chat-anchor overlay support.
- `src/sections/chat/chat-panel.tsx`: chat input, ordered pending-selection display, message rendering, edit/rerun/Stop affordances, and current-view error presentation.
- `src/sections/navigation/settings-dialog.tsx`: local agent/extraction settings plus the backend-owned OCR service panel.
- `src/sections/chat/thread/`: human/assistant AI SDK messages, markdown/math rendering, tool-call display, and command bars.
- `src/hooks/use-server-state.ts`: React Query hooks for project, document, thread, and message state loaded from FastAPI.
- `src/sections/pdf-viewer/PdfViewerRuntime.tsx`: open-document tabs, active document, selection capture, structured annotation persistence, chat-anchor loading, and highlight target coordination.
- `src/sections/workspace/workspace-scope.tsx` and `workspace-navigation.tsx`: URL-backed project/thread scope and navigation used by chat.
- `src/sections/chat/runtime/chat-runtime-provider.tsx`: the session-level assistant-ui remote thread list and one AI SDK request/message runtime per thread; it also performs canonical message hydration after settlement.
- `src/sections/chat/messages/message-list.tsx` and `chat-composer.tsx`: assistant-ui transcript, scroll, edit, submit, and Stop primitives with Math Reader renderers.
- `.openapi/backend.json`, `openapi-ts.config.ts`, and `scripts/export-openapi.sh`: generated OpenAPI input and generation wiring for the frontend client.
- `src/lib/api-client/`: generated Hey API TypeScript client for FastAPI REST and SSE endpoints.
- `src/lib/api/backend.ts`: typed wrappers around generated REST calls for projects, documents, upload, retry, PDF bytes, annotations, chat anchors, and selection resolution.
- `src/lib/api/chat.ts`: typed wrappers for durable thread/message CRUD and Fork; AI SDK transport calls the generated direct stream route.
- `src/lib/chat/scope.ts`: owns pending-selection identities, validation, document-title projection, and backend selection request projection.
- `src/lib/pdf/selection.ts`: converts EmbedPDF selections into backend-compatible selection payloads and preserves raw PDF text.
- `src/lib/pdf/highlights.ts`: normalizes highlight regions from retrieval/tool payloads for viewer display.
- `src/lib/settings-store.ts`: Zustand/localStorage store for agent and extraction model settings.

The frontend talks to two backend surfaces:

- FastAPI REST/SSE endpoints under `/api/v1/...`; non-streaming REST calls use the generated Hey API client.
- A Next.js API proxy under `/api/documents/[documentId]/pdf` for inline PDF byte fetching from FastAPI.

#### Frontend Module Placement

Use these rules when adding, moving, or reviewing frontend modules:

- Put generated API wrappers, query keys, route builders, cross-feature contracts, workspace persistence contracts, and pure rules used by more than one feature in `src/lib`.
- Keep feature-private display helpers, retry policy, projections, adapter glue, and workflow state inside the feature that owns the workflow.
- Prefer behavior folders such as `chat/run`, `chat/messages`, `chat/citations`, `pdf-viewer/selection`, `pdf-viewer/annotations`, `pdf-viewer/highlights`, `pdf-viewer/upload`, and `navigation/document-retry` over default `hooks` or `controllers` buckets.
- Keep a `controller` when it owns cross-context orchestration, user-action policy, currentness checks, or side-effect sequencing. Inline or rename controllers that only forward an option bag to one hook.
- Keep a `runtime` when it owns provider lifetime, remount semantics, side-effect registration, or context wiring order. Inline or rename runtimes that are only one-caller shims.
- Extract a hook when it owns a lifecycle, external boundary, nontrivial state, or shared behavior. Keep simple local UI state in the component that renders it.
- Create a context/provider when descendants need a stable product lifetime or facade, such as workspace, viewer document, annotation save, selection request, upload, or chat-surface reset. Do not create a provider only to avoid prop passing inside a small local component tree.
- Use pure transition modules for phase-heavy workflows where booleans, nullable values, and refs can represent impossible states. Prefer discriminated unions and pure functions before adding a state-machine framework.
- Preserve large screen or runtime orchestrators when they make the main workflow visible. Extract mechanics, rules, and external boundaries, but avoid turning entry points into tables of contents made from pass-through files.
- Do not introduce generic async-operation frameworks for product-specific work such as chat event presentation, first-thread submit, viewer document opens, annotation autosave, selection resolution, or local uploads.

Frontend tests should protect observable behavior, race/stale/abort handling,
external adapter contracts, pure transitions, and lifecycle ownership. When
files move or wrappers collapse, move tests with the behavior they exercise and
delete wrapper-only tests only when equivalent behavior coverage already exists.
Keep regression coverage for stale async results, adapter contracts, autosave,
selection, transition, rollback, and ownership bugs.

### 2.2 FastAPI Application Backend (`backend/app`)

This package is the product backend.

- `main.py`: creates the FastAPI app, configures CORS for local frontend development, initializes the chat agent/checkpointer during lifespan, and exposes the launcher-selected OCR preference through the settings service.
- `api/router.py`: registers project, document, and chat routers under the configured API prefix.
- `core/config.py`: environment-driven settings for database, pgvector dimensions, embeddings, LLM routing, Redis/Celery, OCR runtime, and task time limits.
- `db/session.py`: async SQLAlchemy engine/session factory.
- `db/types.py`: pgvector type helper plus NUL-stripping string/text/JSON bind types.
- `db/models.py`: central ORM model registry imported by Alembic, tests, FastAPI startup, and Celery startup.
- App-domain packages:
  - `projects/`: project models, schemas, repository, routes, upload/link/remove endpoints.
  - `documents/`: document models, status enum, schemas, repository, routes, PDF bytes, annotations, chat anchors, OCR retry, selection endpoint wiring, alignment cache, and selection resolution.
  - `statement_index/`: normalized document statement rows, label index rows, sanitization, payload reconstruction, and query helpers.
  - `chat/`: chat models, schemas, repository, checkpoint-aware run preparation, process-owned retained stream execution, local mutation fencing/authority, and `agent/` runtime.
  - `ingestion/`: upload registration, provider-neutral OCR orchestration, GLM/MinerU adapters, and statement extraction orchestration.
  - `document_pipeline/`: provider-neutral Celery task payloads, dispatch, lifecycle state, and phase continuation.
  - `settings/`: backend-owned OCR preference persistence, active boot status, and settings routes.
  - `rag/`: chunk model, embedding model access, indexing orchestration, checkpoint persistence, retrieval, and RAG task implementation.
  - `shared/` and `core/`: cross-cutting Pydantic/utility primitives.

The REST surface is product-oriented. Public routes currently cover project/document management, immutable PDF bytes, structured annotation snapshots, chat anchors, selection resolution, and chat. Statement extraction and RAG indexing are app-domain services/tasks rather than standalone public API routes.

#### Diagnostic Strictness Decisions

- Chat stream request ID: route-facing chat stream paths require `request.state.request_id` from request ID middleware. Exception-handler boundaries may still use `get_request_id()` fallback because they can run after early middleware or route failures.
- Document pipeline task correlation: private Celery task runners are lifecycle-bound and require the `CorrelationSnapshot` supplied by `run_pipeline_task_lifecycle()`. Public service helpers may still accept direct non-Celery calls and synthesize or merge correlation for tests and app service callers.
- Duration helpers: `app.observability.timing.duration_ms()` owns the scoped diagnostic policy for rounded elapsed milliseconds from `perf_counter()` starts. Chat stream diagnostics, pipeline lifecycle diagnostics, stage recording, and statement extraction diagnostics delegate to it, so negative elapsed time is treated as an internal contract violation and raises `ValueError`. OCR and LiteLLM duration helpers remain out of scope for this decision and may still clamp impossible negative durations to zero.

### 2.3 Domain Model and Persistence

The application model centers on projects, documents, artifacts, alignment pages, statements, chunks, anchors, and chat.

- `Project`: user-visible workspace bucket with a unique name.
- `ProjectDocument`: many-to-many join between projects and documents.
- `Document`: PDF metadata, immutable original-PDF checksum provenance, processing status/progress, pipeline generation, and the active RAG run's token, plan key, and state.
- `DocumentArtifact`: heavyweight per-document payloads:
  - `source_pdf`
  - `annotations_json`
  - source/OCR hash fields
  - `ocr_markdown`
  - `ocr_blocks_json`
  - `rag_manifest_json`
  - `annotation_revision`
- `DocumentAlignmentPage`: page-level selection alignment shard with source hashes, confidence, markdown offsets/lines, and serialized alignment JSON.
- `DocumentChatAnchor`: persisted document geometry used either as ordered, message-associated submitted-selection provenance or as at most one thread-owned stable visible anchor.
- `DocumentStatementExtractionPart`: one completed paid extraction part, owned by a pipeline generation/OCR revision and keyed by its deterministic extraction run key plus part index.
- `DocumentStatement`: normalized statement/proof text, offsets, line numbers, page indices, regions, equations, references, and reverse `used_by`.
- `DocumentStatementLabel`: normalized author-label/system-number lookup rows for statement search.
- `DocumentChunk`: retrieval chunk text, source offsets, page/region metadata, statement indices, chunker metadata, and optional embedding vector.
- `ChatThread`: project-owned thread with required non-blank title and metadata, including initial context baseline.
- `ChatMessage`: persisted human/AI message content, turn ID, public rendering metadata, and the owning human turn's private context snapshot.

Document statuses are explicit and reflect partial progress/failure:
- `uploaded`
- `ocr_pending`
- `ocr_ready`
- `statements_pending`
- `statements_ready`
- `chunks_pending`
- `indexing_pending`
- `indexed`
- `failed`
- `statement_failed`
- `indexing_failed`

Repository classes keep persistence logic out of route handlers:
- `projects/repository.py`: project CRUD, project/document membership, and project document snapshots.
- `documents/repository.py`: document/artifact creation, OCR persistence, artifact hashes, alignment pages, annotations, chat anchors, status updates, and statement-index replacement orchestration.
- `statement_index/repository.py`: statement/label replacement, lookup by label, overlap queries, listing, and resolved-payload serialization.
- `chat/repository.py`: thread/message CRUD, private human-turn snapshot projections, preview resolution, edit/rerun helpers, and thread timestamp updates.
- `rag/repository.py`: nullable embedding checkpoints, progress, and atomic RAG publication.

Pydantic schemas live with their owning domains: `projects/schemas.py`, `documents/schemas.py`, `chat/schemas.py`, and `ingestion/schemas.py`. Selection geometry types such as `Rect` live with document route contracts rather than shared schemas. `statement_index/schemas.py` uses dataclasses for service-level records.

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
  - delegates readiness and parsing through the boot-selected OCR provider
  - accepts `OcrParseResult` carrying owned `CanonicalOcrContent` from either the GLM-OCR or MinerU adapter
  - keeps that provider-admitted value intact through orchestration and alignment snapshot construction
  - builds and atomically serializes one versioned PDF line index with the block copy, Markdown, and source hashes
  - clears stale statement rows and retrieval chunks; alignment replacement owns its page delete
  - transitions to `ocr_ready`

- `documents/alignment.py`:
  - mechanically hydrates stored canonical Markdown/block and PDF-line-index state
  - builds page-level selection alignment shards from the owned canonical content and page-local line-index views
  - writes `DocumentAlignmentPage` rows incrementally
  - validates cached pages by alignment version and artifact source hashes

- `ingestion/statements.py`:
  - reads OCR artifacts
  - commits each completed paid LLM extraction part under a deterministic extraction run key, so a retried task skips completed parts
  - reruns fast reference enrichment after all parts are present
  - atomically materializes the complete statement and label index through `StatementIndexRepository`
  - transitions to `chunks_pending`

- `rag/indexing.py` and `rag/repository.py`:
  - reads OCR artifacts and reconstructs resolved statements from the normalized statement index
  - reruns fast deterministic statement-aware chunk planning when a task resumes
  - admits the current embedding plan as `DocumentChunk` rows with nullable embeddings
  - embeds only incomplete chunks through `sentence-transformers` and commits each validated batch with exact completed/total progress
  - atomically publishes the completed chunk set and `rag_manifest_json`, then transitions to `indexed`

- `document_pipeline/tasks.py`:
  - composes the process boot-selected OCR provider for each OCR task
  - keeps OCR task messages free of provider or executable configuration
  - optionally continues to statement extraction after OCR
  - uses late acknowledgement and worker-loss rejection for resumable statement and embedding tasks
  - generation-fences statement writes and generation-plus-run-token-fences embedding writes
  - runs OCR, enrichment, and chunk planning without intra-phase resume state

- `celery_app.py`:
  - Celery configuration and queue routing.
  - Task routing uses the hardcoded `math_reader.ocr` document pipeline queue.

The local launcher runs PostgreSQL, Redis, one-shot migrations, and the optional
profile-selected GLM-OCR service through Docker Compose. FastAPI, the existing
Celery pipeline worker, Next.js, and host MinerU executables share the host
namespace. The launcher reads one OCR preference per boot and passes that exact
snapshot to the API and worker. Celery messages remain provider-neutral; tasks
retained across a restart use the provider active in the newly started worker.
Saving another preference changes configured state only until the next restart.
The launcher supports Linux, macOS, and WSL2 through one POSIX command and
process-group path. WSL2 follows Linux without special detection. Native Windows
and Cygwin are unsupported.

The MinerU runtime is one trusted synchronous CLI call per document: it writes
the source PDF in a per-call temporary directory, awaits one fixed shell-free
argv, eagerly reads the deterministic Markdown and v2 content-list artifacts,
and deletes the directory. Its adapter strips NULs and temporary image-only
links, omits non-emitting members, orders compound text by Markdown position,
validates monotonic alignment, constructs admitted typed blocks without external
reparsing, and returns the provider-neutral owned `CanonicalOcrContent` result.
Generated MinerU images are not persisted.

### 2.5 Runtime Document Processing (`backend/doc_processing`)

Reusable, in-memory document transformations live in capability packages.

- `extraction/`: statement extraction configuration, LLM output normalization, OCR markdown chunk extraction, reference enrichment, and statement offset recovery.
- `markdown/`: OCR markdown splitting plus generic markdown line, fence, sentence, and block parsing helpers.
- `references/`: reference-resolution audit, classification, equation linking, grouped mention expansion, resolver orchestration, identity helpers, traversal/results summaries, and reverse `used_by` link attachment.
- `layout/`: `DocumentLayoutContext`, PDF line indexing, layout-region resolution, token alignment, fuzzy/gapped line matching, and geometry conversion.
- `retrieval/`: statement-aware RAG chunk generation, region normalization, and retrieval chunking configuration.
- `selection/`: cached PDF-line-to-markdown alignment shard generation and selection-resolution core logic.
- `matching/`: shared tokenization helpers for matching and scoring workflows.

This library does not know about SQLAlchemy or Celery. Full OCR-source flows pass
owned `CanonicalOcrContent` through trusted internal layers and create mutable
payload copies only at persistence or consumer boundaries; Markdown-only readers
may consume the serialized Markdown directly.

### 2.6 Chat Agent Runtime (`backend/app/chat/agent`)

This package powers scoped document chat.

- `runtime.py`: initializes and retrieves the FastAPI-owned agent, checkpointer, and checkpoint-history helper.
- `pdf_chat.py`: builds a `langchain.agents.create_agent(...)` runtime with `PdfChatContext`, scoped tools, tool-call safety tools, middleware, and a checkpointer.
- `chat_model.py`: creates `ChatLiteLLM` from frontend context settings or backend defaults; validates provider/reasoning options; exposes `EchoChatModel` for tests.
- `middleware.py`: injects the PDF chat system prompt and chooses the runtime chat model.
- `prompt.py`: renders the stable PDF-chat system prompt and tool-use guidance.
- `turn_input.py`: combines the stable system prompt, the current turn's frozen context blocks, and the human message into LangChain input.
- `context/rendering.py` and `context/turn_context_snapshot.py`: render ordered turn context and encode/decode the private V1 human-owned snapshot.
- `context/page_context.py`: resolves current visible page context to OCR line windows using alignment page summaries.
- `tools.py`: scoped tool implementations:
  - `list_project_documents`
  - `retrieve_project_context`
  - `read_file`
- `tool_call_safety.py`: middleware/tools that repair or reject invalid tool calls and stop repeated tool-call loops.
- `checkpoint_history.py` and `checkpointer.py`: PostgreSQL-backed checkpoint access with a memory fallback for tests using SQLite.
- `scope.py`, `types.py`, and `runtime_config.py`: context types, config helpers, and scope helpers.

Every chat run receives a `PdfChatContext` containing:
- `project_id`
- optional current PDF name/document ID/page
- ordered active selections
- project document snapshot context
- context baseline
- agent model/API key/provider/base URL/reasoning effort

Tools validate project membership before reading OCR markdown or retrieval chunks. A process-owned retained producer consumes the agent's LangGraph update/message streams from `app/chat/streaming/response.py`; `mapper.py` translates them into AI SDK UI Message Stream Protocol v1 chunks and the retained manager buffers the exact encoded bytes for disposable HTTP readers.

### 2.7 Chat Run Preparation, Execution, and Projection (`backend/app/chat`)

The approved chat authority contract is:

| Concern | Approved authority/behavior |
| --- | --- |
| thread/human request identity | route-scoped thread plus backend-generated human UUID |
| assistant identity | backend run preparation, canonical after DB commit |
| human/private-snapshot admission | one database transaction |
| active execution | one process-owned retained producer after preparation commit |
| same-thread concurrency | one reservation/producer; competing admission is rejected |
| different-thread concurrency | independent retained producers and thread runtimes |
| live output | exact encoded AI SDK UI Message Stream bytes through disposable readers |
| mid-run reconnect | exact active stream ID continues from the last complete-event byte cursor; terminal/unknown returns 204 and canonical history |
| canonical history | bounded `(canonical_index, id)` keyset pages whose bodies carry `canonical_revision`, `has_more`, and an opaque older cursor |
| Stop | send the thread-addressed `DELETE /api/v1/chat/threads/{thread_id}/active-stream` for the exact canonical thread; the backend selects and awaits the lifecycle active when it handles the command |
| delete/Fork/project delete while active | one process-local destructive-admission gate excludes new reservations; Delete settles matching runs and Fork returns 409 for an active source |
| membership mutation | the coarse admission gate where required, then one short non-nested local mutation authority |
| existing-thread metadata writes | one local write authority |
| navigation | reader may remain retained/offscreen; producer continues |
| browser disconnect | reader detaches; producer continues and may be resumed |
| process restart | active producer/replay is lost; committed canonical state remains |
| multi-worker execution | unsupported |
| untrusted multi-user authorization | unsupported product boundary |

The route layer is split between process-owned execution and canonical persistence.

- `routes.py`: thread CRUD, canonical message reads, initial/resume/Stop stream methods, and durable Fork.
- `runs/retained.py`: reserves one producer per thread, owns execution,
  provides bounded event-aligned byte-cursor continuation, and owns the one
  process-local destructive-admission gate.
- `runs/mutation.py`: the short process-local durable-mutation and
  stream-preparation authority; it does not own provider execution.
- `runs/service.py`: validates thread/project scope, persists new human messages with private turn snapshots, resolves turn context, enforces latest-message edit/rerun rules, and prepares checkpoint replay.
- `runs/replacement.py`: typed edit/rerun replacement plans applied only inside successful assistant persistence.
- `streaming/response.py`: executes and assembles the agent stream consumed by the retained producer, with best-effort provider cleanup and diagnostics.
- `streaming/persistence.py`: atomically applies a successful replacement, persists the assistant/tool UI parts, and commits canonical message state.
- `repository.py`: persistence helpers for threads, visible messages, private snapshot projections, previews, tail checks, and message replacement.

The public message list exposes only `ChatMessageRole.human` and `ChatMessageRole.ai`; private turn snapshots are never part of public message schemas.

The initial stream request reserves the thread, prepares and commits
human/private-snapshot input once, then promotes one process-owned producer. Successful
assistant persistence is a separate short atomic transaction. HTTP responses
are disposable buffer readers and canonical thread/message reads remain pure.
Submit, Edit, and Regenerate use separate closed commands; the route owns thread
identity, human text is bounded, and optional runtime overrides must be nonblank.

Thread create, Fork, title/workspace updates, and human/context admission use
one process-local mutation authority. Separately, ordinary `start()` holds the
single destructive-admission gate only through reservation. Delete holds that
gate through bounded matching-run quiescence and authoritative SQL commit; Fork
holds it through source validation, checkpoint copy, and authoritative SQL
commit. Existing unrelated producers continue. Successful deletion and failed
Fork checkpoint cleanup is non-transactional and best effort only after both the
admission gate and mutation authority release, so slow or failed cleanup cannot
hold future chat admission or replace a failed Fork's original error. SQL remains
canonical. The gate, `ChatMutationAuthority`, manager condition, and exact
lifecycle ownership are distinct boundaries rather than one universal lock.

These guarantees require one trusted local user and exactly one chat-serving
backend process. Celery workers do not mutate `ChatThread.metadata_json`, and
trusted application code generates random thread/message UUIDs. There is no
durable active-run row, distributed lock, automatic restart recovery, or
cross-process metadata/execution coordination. Replay is bounded process memory
and a stream ID cannot be discovered by another tab/device. Supporting mutually
untrusted users or multiple chat-writing processes requires a shared durable
execution/stream store plus an approved distributed authorization and fencing
design.

### 2.8 RAG, Statement, Selection, and Annotation Services

- `statement_index/service.py`: service wrapper for normalized statement lookup and resolved-payload reconstruction.
- `statement_index/sanitization.py`: strips or removes app-internal/programmatic fields that should not persist in the runtime app schema.
- `rag/embeddings.py`: LRU-cached `SentenceTransformer` loader and `embed_texts`/`embed_query` helpers.
- `rag/repository.py`: generation-fenced nullable embedding checkpoints, atomic index publication, and exact completed/total progress persistence.
- `rag/retrieval.py`: PostgreSQL-only hybrid retrieval with pgvector maximum-inner-product semantic candidates and pg_textsearch English BM25 candidates over canonical `DocumentChunk.search_text`; both paths enforce project and optional exact-document scope before reciprocal rank fusion.
- `rag/ownership.py`: automatic handoff admission, explicit user resume, and generation-plus-token fencing for every durable RAG mutation.
- `documents/selection_resolution.py`: resolves frontend PDF selections to OCR markdown using current page alignment shards and falls back to raw PDF text when alignment is unavailable.
- `documents/routes/`: owns immutable PDF reads, revisioned annotation snapshot reads/writes, selection resolution, and chat-anchor CRUD.

The chat path can use indexed chunks when available. Selection resolution, reading-position context, and `read_file` also let users ask about OCR-ready documents before a full RAG index exists.

### 2.9 Offline Research Pipeline (`backend/doc_processing/research_pipeline`)

The research pipeline remains stage-based and artifact-driven.

- `s01_ingest`: filters arXiv metadata, samples papers, and downloads sources.
- `s02_tex_extract`: extracts theorem-like statements, proofs, labels, equations, references, and bibliography metadata from TeX source.
- `s03_ocr_prep`: documents OCR handoff and splits OCR markdown into bounded chunks.
- `s04_llm_inference`: runs LiteLLM/OpenAI-compatible extraction and reference-audit jobs.
- `s05_postprocess`: resolves cross-part references, attaches reverse `used_by` links, links equations, merges audits, and performs layout/format migrations.
- `s06_analysis`: verifies candidate outputs, compares models, audits reference quality, runs fuzzy/reference sweeps, builds review queues/eval sets, aggregates reference verifier reports, and writes reports.

This pipeline integrates through files, not the product database.

### 2.10 Shared Libraries and Tests

- `latex_utils`: shared parsing and normalization for labels, citations, references, environments, bibliography entries, and reference semantics.
- `llm_io`: provider payload normalization, LiteLLM client setup, model path discovery, and inference artifact helpers.
- `matching`: shared token/span matching and fuzzy statement scoring primitives used by runtime and research code.
- `research_pipeline/s06_analysis/statement_verifier`: research-owned candidate-vs-gold statement matching, policy evaluation, recovery, reporting, and reference-aware analysis.

Tests are split by architectural layer:
- `backend/tests/app/`: API routes, chat streaming/edit/rerun, repositories, app-domain services, OCR tasks, statement-index persistence, RAG indexing/resume, selection resolution, migrations, annotations, tool-call safety, and agent behavior.
- `backend/tests/doc_processing/`: document-processing algorithms, selection alignment/resolution core, TeX extraction, reference resolution, LLM payload handling, research scripts, and statement verification.
- `frontend/src/**/*.test.ts`: frontend utility tests for chat APIs/state, scope construction, document status, projects, PDF viewer state, highlights, EmbedPDF selection conversion, annotations, and chat anchors.

## 3. File Tree

Generated data directories, caches, dependency folders, and large experiment outputs are shown at a high level or omitted.

```text
.
├── AGENTS.md                                      # workspace instructions
├── README.md                                      # top-level runbook
├── architecture.md                                # this document
├── compose.yaml                                   # Postgres, Redis, migrations, optional GLM-OCR
├── scripts/
│   ├── dev.sh                                     # POSIX wrapper for the shared launcher
│   └── build_glmocr_image.sh                      # local OCR image build helper
├── docs/
│   └── research_pipeline/                         # OCR/reference research notes
├── ANALYSIS.md                                    # local analysis notes
├── CLAUDE.md                                      # local assistant notes
├── how_chat_llm_works.md                          # chat/LLM design notes
├── streaming_guidelines.md                        # streaming implementation notes
├── math_papers_open_license.csv                   # filtered arXiv manifest
├── math_papers_sample_1000.csv                    # sampled experiment manifest
├── reference_audit_mismatches.csv                 # analysis output
├── backend/
│   ├── pyproject.toml                             # Python dependencies/tooling
│   ├── uv.lock
│   ├── alembic.ini
│   ├── alembic/
│   │   ├── env.py
│   │   └── versions/                              # DB schema migrations
│   ├── app/
│   │   ├── main.py                                # FastAPI app factory/lifespan/CORS
│   │   ├── celery_app.py                          # Celery app config
│   │   ├── api/
│   │   │   ├── dependencies.py                    # DB session dependency
│   │   │   └── router.py                          # route registration
│   │   ├── core/
│   │   │   ├── config.py                          # env-driven settings
│   │   │   └── schemas.py                         # shared core schemas
│   │   ├── db/
│   │   │   ├── base.py                            # ORM base/mixins
│   │   │   ├── models.py                          # central ORM import registry
│   │   │   ├── sanitization.py                    # recursive NUL stripping
│   │   │   ├── session.py                         # async engine/session factory
│   │   │   └── types.py                           # pgvector + NUL-stripping types
│   │   ├── chat/
│   │   │   ├── enums.py                           # context/human/AI role enum
│   │   │   ├── models.py                          # ChatThread, ChatMessage
│   │   │   ├── repository.py                      # thread/message/context persistence
│   │   │   ├── routes.py                          # CRUD, initial/resume/Stop streams, Fork
│   │   │   ├── schemas.py                         # chat route contracts
│   │   │   ├── context/                           # generated/current-PDF/project context
│   │   │   ├── runs/
│   │   │   │   ├── mutation.py                    # short durable-mutation guard
│   │   │   │   ├── retained.py                    # process-owned producer/replay/admission gate
│   │   │   │   ├── service.py                     # new/edit/rerun preparation
│   │   │   │   └── replacement.py                 # atomic success replacement plans
│   │   │   ├── streaming/
│   │   │   │   ├── response.py                    # retained producer's agent stream
│   │   │   │   ├── mapper.py                      # LangGraph-to-AI-SDK events
│   │   │   │   └── persistence.py                 # assistant/replacement settlement
│   │   │   └── agent/                             # agent, checkpoint, tool runtime
│   │   ├── documents/
│   │   │   ├── alignment.py                       # page-sharded selection alignment cache
│   │   │   ├── enums.py                           # document status enum
│   │   │   ├── models.py                          # Document, artifact, alignment, anchors
│   │   │   ├── repository.py                      # document/artifact/alignment persistence
│   │   │   ├── routes.py                          # documents, PDFs, annotations, anchors, selection
│   │   │   ├── schemas.py                         # document/selection/anchor route contracts
│   │   │   └── selection_resolution.py            # PDF selection to OCR markdown
│   │   ├── document_pipeline/
│   │   │   ├── dispatch.py                         # provider-neutral Celery enqueue
│   │   │   ├── flow.py                             # successful phase continuation
│   │   │   ├── state.py                            # durable document state transitions
│   │   │   └── tasks.py                            # OCR, statement, and RAG Celery tasks
│   │   ├── ingestion/
│   │   │   ├── ingest.py                          # upload/link/retry/enqueue
│   │   │   ├── ocr.py                             # provider-neutral OCR persistence
│   │   │   ├── ocr_providers/                     # GLM and host-MinerU adapters/runtimes
│   │   │   ├── schemas.py                         # extraction pipeline config
│   │   │   └── statements.py                      # statement extraction orchestration
│   │   ├── projects/
│   │   │   ├── models.py                          # Project and ProjectDocument
│   │   │   ├── repository.py                      # project/member/snapshot persistence
│   │   │   ├── routes.py                          # project CRUD, upload, links
│   │   │   └── schemas.py                         # project route contracts
│   │   ├── rag/
│   │   │   ├── models.py                          # DocumentChunk
│   │   │   ├── embeddings.py                      # sentence-transformers embeddings
│   │   │   ├── indexing.py                        # RAG indexing orchestration
│   │   │   ├── ownership.py                       # RAG admission and stale-write fences
│   │   │   ├── repository.py                      # chunk/manifest persistence
│   │   │   └── retrieval.py                       # PostgreSQL pgvector/BM25 retrieval
│   │   ├── statement_index/
│   │   │   ├── models.py                          # DocumentStatement and label rows
│   │   │   ├── repository.py                      # replace/query/serialize statements
│   │   │   ├── sanitization.py                    # runtime statement payload sanitization
│   │   │   ├── schemas.py                         # service-level statement records
│   │   │   └── service.py                         # statement lookup/payload service
│   │   └── shared/
│   │       └── schemas.py                         # shared ORM/Pydantic primitives
│   ├── doc_processing/
│   │   ├── prompts/
│   │   │   ├── extract_refs.md
│   │   │   └── extract_statements.md
│   │   ├── extraction/                            # statement extraction/enrichment
│   │   ├── layout/                                # PDF/layout geometry and matching
│   │   ├── markdown/                              # OCR markdown parsing/splitting
│   │   ├── matching/                              # shared token matching helpers
│   │   ├── references/                            # shared reference resolution
│   │   ├── retrieval/                             # RAG chunk generation
│   │   ├── selection/                             # PDF selection alignment/resolution
│   │   ├── latex_utils/                           # reference/label/citation utilities
│   │   ├── llm_io/                                # LLM client/payload/path helpers
│   │   ├── matching/                              # shared matching/scoring primitives
│   │   ├── research_pipeline/                     # s01-s06 offline workflow + workspace defaults
│   ├── ocr_runtime/
│   │   └── Dockerfile                             # vLLM/GLM-OCR runtime image
│   └── tests/
│       ├── app/                                   # API/app-domain/chat/task tests
│       └── doc_processing/                        # algorithm/research tests
├── frontend/
│   ├── package.json                               # Next.js app package
│   ├── pnpm-lock.yaml
│   ├── .openapi/
│   │   └── backend.json                           # exported FastAPI schema
│   ├── next.config.mjs
│   ├── openapi-ts.config.ts                       # Hey API client generation config
│   ├── tailwind.config.js
│   ├── tsconfig.json
│   ├── scripts/
│   │   └── export-openapi.sh                      # exports backend OpenAPI JSON
│   └── src/
│       ├── app/
│       │   ├── api/documents/[documentId]/pdf/route.ts
│       │   ├── layout.tsx
│       │   └── page.tsx
│       ├── components/ui/                         # shared UI primitives
│       ├── hooks/
│       ├── lib/
│       │   ├── api-client/                        # generated REST client
│       │   ├── backend-api.ts
│       │   ├── chat-api.ts
│       │   ├── chat-config.ts
│       │   ├── chat-scope.ts
│       │   ├── chat-types.ts
│       │   ├── document-status.ts
│       │   ├── embedpdf-selection.ts
│       │   ├── pdf-highlights.ts
│       │   ├── pdf-viewer-state.ts
│       │   ├── projects.ts
│       │   ├── settings-store.ts
│       │   └── thread-preview.ts
│       ├── sections/
│       │   ├── chat/
│       │   │   ├── chat-panel.tsx                 # chat UI boundary
│       │   │   ├── messages/                      # assistant-ui transcript slots
│       │   │   ├── runtime/                       # session multi-thread runtime/transport
│       │   │   ├── run/                           # product run context capture
│       │   │   └── thread/                        # message renderers
│       │   └── workspace/                         # reader shell/scope/navigation
│       ├── views/WorkspacePage/WorkspaceRuntime.tsx
│       └── providers/                             # query/viewer/selection providers
├── data/                                          # downloaded sources/gold artifacts
├── processed_data/                                # OCR chunks/intermediate outputs
├── processed_output/                              # normalized/resolved model outputs
├── reports/                                       # verification and analysis reports
├── artifacts/                                     # local experiment outputs
└── .runtime/ocr/                                  # configurable GLM-OCR runtime mount
```

## 4. Data Flow & Interactions

### 4.1 Product Document Lifecycle

1. Project setup:
- The frontend loads projects from `GET /api/v1/projects`.
- The selected project defines the active document set and chat scope.

2. Upload:
- The frontend posts a PDF to `POST /api/v1/projects/{project_id}/documents/upload`.
- Optional extraction settings can be sent with the upload form.
- `DocumentIngestService` stores PDF bytes, metadata, checksum, project linkage, and initial status.
- The document's pipeline generation owns all derived OCR, statement, and RAG state. A destructive retry rotates the generation and invalidates that state in one transaction, so work from an older generation cannot become current again.
- If auto-OCR is enabled, it enqueues `process_document_ocr_task`.

3. OCR:
- The Celery worker loads PDF bytes from `DocumentArtifact.source_pdf`.
- The boot-selected provider owns task-time runtime readiness; local GLM boots
  are also shallow-probed by the launcher before the worker starts. The backend
  and frontend are available during that GLM warm-up, and queued OCR work stays
  in Redis until the worker starts.
- `DocumentOcrService` carries the provider's owned `CanonicalOcrContent` into one
  alignment snapshot, builds one versioned `PdfLineIndex`, then atomically stores
  Markdown, an explicit JSON-safe block copy, the line-index payload, and matching
  source hashes.
- Stale statement rows, retrieval chunks, and the RAG manifest are cleared.
- Status moves to `ocr_ready`; if extraction config was supplied, the OCR task enqueues statement extraction.

4. Selection alignment:
- OCR builds or replaces alignment pages in the same transaction, using page-local
  views of the just-built `PdfLineIndex`; the replacement operation owns the one
  alignment-page delete.
- Stored Markdown/block JSON and line-index JSON are mechanically hydrated as
  canonical application-written state; statement extraction and RAG reuse them
  without reopening the PDF or deep-copying the block graph.
- `AlignmentIndexService` validates cache freshness using source hashes and alignment version.
- Selection reads report missing/stale pages as unavailable. An explicit repair build
  also reuses the stored current line index.

5. Statement extraction:
- `process_document_statements_task` sets `statements_pending`.
- `StatementExtractionService.run_statement_extraction(...)` calls the in-memory statement pipeline.
- Each newly normalized LLM chunk is committed immediately to
  `document_statement_extraction_parts`; the deterministic extraction run key and
  part index identify this resume cache. A retried or redelivered task skips every
  matching completed part and calls the LLM only for missing parts.
- Resume preserves every compatible completed part. Redelivery and concurrent
  repair publication never clear successfully cached paid work.
- STANDARD and VERBOSE diagnostics make one safe, best-effort `output_attempt`
  event eligible per paid attempt. VERBOSE may add the canonical chunk detail
  fields without persisting source, prompt, or response content. A separate
  `chunk_completed` event is eligible only after compatible output is committed
  to the resume cache and follows its existing detail policy. Provider usage/cost
  records retain their exact call correlation independently of diagnostic detail.
- User-visible extraction progress is written directly on the document at the
  initial state and after each committed part. The frontend displays exact
  `X/Y parts` progress, including the completed count retained after interruption.
- After all paid parts exist, reconciliation and reference enrichment rerun as a
  fast atomic step. Part-local LLM locations remain bounded to their originating
  extraction parts. Optional TeX statements pass one render-fidelity gate, then
  usable TeX and LLM rows pair by content and document order. Direct containment,
  union, standalone-TeX, and TeX-reservation subtraction rules select one final
  Markdown fragment per statement; OCR headings never determine type or author
  number. Author numbering is separately `known`, `unnumbered`, or `unknown`.
  Proof and reference projection consume the explicit original-TeX-index to
  final-index mapping and cannot resurrect ignored TeX or add identities.
  Geometry is projected only from final Markdown fragments; TeX source spans are
  never PDF geometry, unsafe alignment stays null, and residual overlap is split
  deterministically at document-order midpoints.
  Resolved statements, offsets/regions, forward references, reverse `used_by`
  links, equations, and labels are published together as
  `DocumentStatement`/`DocumentStatementLabel` rows.
- Status moves to `chunks_pending`; the task enqueues RAG indexing.

6. RAG indexing:
- `process_document_rag_task` sets `indexing_pending`.
- `RAGIndexingService.run_rag_chunking(...)` reads the hydrated OCR/line-index artifact and reconstructs resolved statements from `StatementIndexService`.
- Statement-index admission validates canonical-column and versioned multi-atom
  agreement once against current Markdown. A rejected canonical span cannot
  return through a mirrored estimate, although independently safe fragments may
  survive. Repository reads then trust and mechanically hydrate the canonical
  application-written SQL state.
- Chunk planning protects each admitted statement or proof atom independently.
  Separated fuzzy islands and delayed proofs never create an enclosing protected
  gap; for example, a proof of Theorem 4.5 after Lemmas 4.6--4.9 does not associate
  the intervening lemma material with Theorem 4.5.
- Runtime chunk planning is fast and deterministic, so it is recomputed rather
  than checkpointed. One embedding-plan cache key covers the plan and embedding
  contract. A changed key invalidates incomplete embedding checkpoints.
- The current plan is admitted atomically as ordered `DocumentChunk` rows with
  nullable embeddings. Incomplete rows remain unavailable to retrieval until
  final publication.
- `rag/embeddings.py` embeds only rows whose embedding is null. Each validated
  batch commits its vectors and exact `X/Y chunks` processing progress under the
  `embedding` phase in the same transaction, so a crash loses at most the active
  batch.
- After every chunk has an embedding, one atomic transaction publishes the RAG
  manifest and completed chunk set and moves the document to `indexed`.
- The frontend polls document state and displays exact `Embedding X/Y chunks`
  progress, preserving the last durable count for interrupted or failed runs.

Failure states are explicit:
- OCR enqueue/runtime failures use `failed`.
- statement extraction failures use `statement_failed`.
- indexing failures use `indexing_failed`.

Manual recovery is phase-specific:
- OCR failures use `POST /documents/{document_id}/ocr/retry`.
- `POST /documents/{document_id}/statements/resume` resumes
  `statement_failed` or explicitly starts an `ocr_ready` document when current
  extraction settings are supplied. It can also explicitly republish pending
  work left by a process death between database commit and queue publication.
  Matching per-part cache rows survive process loss and are reused.
- `POST /documents/{document_id}/rag/retry` explicitly replaces queued, active,
  or interrupted work with a new token and reuses matching non-null embeddings.

For statement extraction, `statements_pending` cannot distinguish a live task
from a process death before broker publication. Explicit resume therefore
republishes best effort even when a current-generation task may already be
running. If that broker publication fails synchronously, the API records
`statement_failed`; the original attempt may then be rejected by the strict
pending-state gate when it tries to publish the final statement index. Another
explicit resume is the accepted manual recovery and reuses compatible committed
normalized extraction parts. Those part rows bound repeat paid calls, while the
resolved statement index remains one atomic complete-set publication.

The local pipeline intentionally commits phase state before publishing the next
Celery task, so workers using separate sessions see durable inputs. Statement
and embedding tasks use late acknowledgement and worker-loss rejection; after a
worker process dies, Celery can redeliver the task and it resumes from the durable
part or batch boundary. Statement parts are generation- and OCR-revision-owned
and keyed by the extraction run key. Redis visibility exceeds the longest late-
ack task hard limit, preventing a healthy long extraction from being redelivered
merely because it is still running. Every admitted embedding run has one opaque
run token. Automatic handoff reuses the current token to repair duplicate
publication; explicit user resume creates a new token and immediately fences the
old execution while preserving compatible checkpoints. Each checkpoint batch
locks and validates the document owner before touching chunks, then commits
vectors and exact progress together. There is no deadline, heartbeat,
task-identity ownership, dispatch reservation, or background reaper. Ordinary
publish failures are written as the target phase's failure status.
Generation and OCR-revision fences still exclude output from replaced source
state; the accepted duplicate-publication race is only between attempts for the
same current source.

### 4.2 Reader, PDF, Annotation, and Anchor Flow

1. The frontend loads project documents from `/api/v1/projects/{project_id}/documents`.
2. Opening a document adds it to PDF viewer state and requests bytes through the Next.js proxy route.
3. The proxy fetches `GET /api/v1/documents/{document_id}/pdf`, which always returns the immutable uploaded PDF.
4. The annotation runtime conditionally reads `GET /api/v1/documents/{document_id}/annotations` using the revision ETag and imports the native transfer items after viewer identity is established.
5. EmbedPDF renders the bytes and reports active document, current page, text, raw PDF text, and selection rectangles.
6. Native annotation export saves a bounded structured snapshot with `PUT /api/v1/documents/{document_id}/annotations`; stamp PNG/JPEG/PDF appearance bytes remain separate from the immutable source PDF, and explicit Close flushes this operation first.
7. Selection payloads can be resolved through `POST /api/v1/documents/{document_id}/selection/resolve`.
8. Selection-backed chat messages create ordered relational provenance. When an unanchored thread first needs a visible marker, it freezes at most one stable anchor from selection zero's first page and first rectangle. Selected-thread highlights are queried separately and rendered as transient viewer annotations.

Open PDF tabs and current PDF state influence default retrieval/read scopes for chat tools.

### 4.3 Chat Flow

The thread-creation, execution, and message endpoints involved in this flow
are listed below. This is not an exhaustive inventory of the public chat API.

- `POST /api/v1/projects/{project_id}/chat/threads`
- `POST /api/v1/chat/threads/{thread_id}/stream`
- `GET /api/v1/chat/threads/{thread_id}/streams/{stream_id}?cursor={complete_event_byte_offset}`
- `DELETE /api/v1/chat/threads/{thread_id}/active-stream`
- `POST /api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/fork`
- `GET /api/v1/chat/threads/{thread_id}/messages`

Each submit or edit captures its current workspace and agent settings at action
time; submits also capture the current ordered selections. Regeneration actions
carry their stable target message and use the current agent settings. The
frontend keeps no last-sent map or workspace delta ledger.

1. New thread:
- The frontend supplies a bounded creation token in the `Idempotency-Key`
  header to an idempotent POST; the backend allocates and returns the canonical
  thread UUID. The token is not the thread identity.
- Creation runs through the single local chat mutation authority, so
  it cannot overlap project deletion or admission for the returned canonical
  thread identity.

2. Submit and preparation:
- The assistant-ui runtime allocates the human message UUID and sends only the
  final submitted user message, ordered selections, workspace snapshot, and
  runtime settings to the direct stream.
- FastAPI validates scope under short mutation authority and atomically commits
  the human message, ordered message-associated submitted-selection provenance,
  one stable thread anchor when first needed, the private turn snapshot, and
  immutable prepared inputs before the model call.

3. Agent execution and streaming:
- `streaming/response.py` pulls the FastAPI-owned agent from app state;
  middleware renders the scoped prompt and tools remain inside the requested
  project/document scope.
- LangGraph checkpoint state uses the canonical thread and turn ancestry.
- The retained manager consumes and encodes AI SDK protocol chunks once. The
  initial POST and active resume GET are disposable readers over the same
  bounded buffer; reader loss never cancels the producer.
- Navigation selects another retained thread runtime without cancelling the
  producer. A hard refresh hydrates canonical human history and resumes the
  exact active stream after the last confirmed complete SSE event. The browser
  never downloads and discards an already-consumed prefix. A terminal/unknown
  resume returns 204 and falls back to canonical history.
- A newer backend observation cold-replaces canonical history with one bounded
  newest page. Owned settlement invalidates the affected anchor queries after
  cancelling matching in-flight drains.

4. Edit, regenerate, and Fork:
- Framework Edit carries the original persisted human ID. Reload/Retry uses the
  regenerate trigger with the stable application target ID. All replacement
  actions remain limited to the backend-approved canonical target and
  checkpoint before the target turn.
- After successful generation, `streaming/persistence.py` applies the prepared
  replacement and creates the new assistant in one short transaction. Failure
  before that commit leaves the previous conversation intact.
- Fork clones relational history and checkpoint ancestry while holding the
  destructive-admission gate and local mutation authority because the
  checkpoint API needs the newly cloned message mapping. Source validation
  returns typed 409 while the source producer is active, so Fork never copies a
  partial live assistant. After failure, SQL rollback completes before both
  boundaries release and best-effort target checkpoint cleanup begins.

5. Stop and failure:
- Stop sends the thread-addressed `/active-stream` DELETE for the exact
  canonical thread. The backend selects and awaits the lifecycle active when it
  handles the command; the frontend then detaches its disposable reader and
  clears any scoped resumable capability as appropriate.
- Cancellation before assistant persistence leaves the admitted human
  unanswered. If assistant persistence commits, canonical completion wins.
- Provider and reader errors appear as normal runtime errors; canonical message
  reads remain the durable source of transcript truth.

6. Mutation and deployment boundary:
- One process-local destructive-admission gate serializes new reservations with
  Delete and Fork. Delete boundedly cancels and settles only matching retained
  producers before SQL deletion. Fork validates its source without cancellation
  and rejects an active source. Unrelated existing producers continue.
- After canonical SQL deletion, thread deletion attempts its one thread
  checkpoint namespace and project deletion attempts each captured thread
  namespace. Failed Fork cleanup similarly targets only the allocated clone.
  Cleanup is non-transactional, best effort, and begins after the admission and
  mutation boundaries release; it cannot roll back SQL or replace the original
  Fork failure.
- Chat task and metadata ownership is correct only for one trusted local user
  and one chat-serving backend process. Celery does not write chat-thread
  metadata. There is no distributed chat coordination or automatic active-run
  recovery after process restart; canonical database state remains
  authoritative.

The lifecycle outcomes are:

| Event | Consumer | Backend producer | Durable outcome |
| --- | --- | --- | --- |
| Thread/project navigation | retained/offscreen | continues | persists normally |
| Browser refresh/network loss | disconnects, then resumes | continues | persists normally |
| Explicit Stop | disconnects after command | cancelled unless commit won | assistant or unanswered human |
| Thread/project deletion | detached after confirmed delete | matching runs cancelled/settled first | SQL delete, release boundaries, then best-effort checkpoint cleanup |
| API process shutdown/restart | lost | cancelled/lost | already committed state only |

### 4.4 Retrieval and Selection Flow

Retrieval path:
- Statement-aware chunks are created at index time from OCR markdown plus the normalized statement index.
- Chunks persist only ordered statement indices; rich statement bodies and graph metadata are not duplicated in chunk payloads.
- Ordinary retrieval resolves only selected statement names and their direct `references`/`used_by` target names through narrow SQL projections. Full statement/proof detail remains behind indexed exact-name statement search.
- Chunks are embedded at index time.
- Query embeddings are generated at retrieval time.
- PostgreSQL independently ranks pgvector maximum-inner-product semantic candidates and pg_textsearch English BM25 candidates over canonical `DocumentChunk.search_text`.
- Both candidate paths remain project-scoped and apply the optional exact-document restriction before ranking.
- Reciprocal rank fusion combines the independent ranks without mixing their raw score scales.
- Selected canonical `DocumentChunk` rows are hydrated into retrieval results and citation metadata.
- Tools can search a whole project, the current PDF, or one explicit document.

Selection path:
- Alignment page shards map PDF line geometry to OCR markdown fragments and offsets.
- Selection resolution requests the relevant page shards from `AlignmentIndexService`.
- Stored page rows are classified once by alignment version and source hashes;
  stale or missing pages are unavailable until an explicit repair/build path runs.
- Current shard JSON is mechanically hydrated once into immutable typed lines,
  including row/JSON agreement and markdown bounds, before resolution.
- The trusted artifact OCR digest is reused for currentness and as the key for a
  bounded process-local sentence-span cache; interactive reads do not rehash or
  repeatedly segment unchanged full OCR markdown.
- `doc_processing.selection.resolution.resolve_from_alignment_index(...)` maps selected rectangles/raw text to markdown text, offsets, line regions, matched pages, and score metadata.
- Raw PDF text is returned as a fallback when OCR alignment is unavailable.
- A PDF selection first creates an ephemeral draft. **Add to context** explicitly
  resolves and appends it to ordered, project-scoped pending context across the
  active documents. Closing a document filters only that document's entries;
  changing project or API scope clears the collection.
- Chat requests and human-message metadata use the canonical `selections`
  collection. Admitted selections create ordered relational provenance indexed
  by their position in that human message. An unanchored thread freezes at most
  one visible anchor from selection zero's first page and first rectangle. The
  viewer queries selected-thread highlights separately and renders them as
  transient annotations.

### 4.5 Offline Research Flow

1. `s01_ingest` filters metadata, samples papers, and downloads source archives into `data/`.
2. `s02_tex_extract` produces gold `statements.json` from TeX source.
3. `s03_ocr_prep` splits OCR markdown into part files.
4. `s04_llm_inference` runs statement extraction and reference-audit jobs.
5. `s05_postprocess` resolves references, attaches reverse `used_by` links, merges audits, and writes resolved artifacts.
6. `s06_analysis`, including its `statement_verifier` subpackage, compares candidate outputs against gold artifacts, tunes fuzzy reference parameters, builds review/eval queues, and writes reports.

This branch is independent of FastAPI/Celery/Next.js runtime state.

### 4.6 Boundaries

- Frontend state is optimistic and user-facing; FastAPI/database state is authoritative.
- Frontend REST calls should prefer the generated `src/lib/api-client/` wrappers; chat generation uses `AssistantChatTransport` against the generated direct stream contract.
- App-domain packages own their models, schemas, repositories, routes, services, and tasks; code should import concrete modules rather than package-root re-exports.
- `app/documents`, `app/statement_index`, `app/ingestion`, and `app/rag` bridge route/task orchestration to persistence and domain libraries.
- Runtime `doc_processing` capability packages should remain free of database, Celery, and HTTP dependencies.
- Chat tools are scoped by project/document context and should not perform global document search.
- Private human-turn snapshots are server-managed implementation details and must not be exposed in normal message list APIs.
- Research stages communicate through stable file artifacts; product runtime communicates through database records and AI SDK SSE streams.

## 5. Tech Stack

### 5.1 Backend and Processing

- Python `>=3.13`
- `uv` for package/runtime management
- FastAPI for HTTP APIs
- SQLAlchemy 2 async ORM
- Alembic migrations
- PostgreSQL 18 with pgvector and pg_textsearch
- Redis and Celery for background jobs
- GLM-OCR `0.1.5` on a vLLM-based OCR runtime, or an externally installed
  host MinerU executable
- LangChain agents plus LangGraph checkpointing for chat orchestration
- LangChain/LiteLLM-compatible chat model integration through `langchain-litellm`
- `sentence-transformers` with `microsoft/harrier-oss-v1-0.6b`
- PyMuPDF for PDF line geometry
- `rapidfuzz` for matching/scoring
- `pandas`, `kagglehub`, `litellm`, and `openai` for research workflows
- `pytest` and `pytest-asyncio` for backend tests

### 5.2 Frontend

- pnpm workspace with Turborepo
- Next.js 15
- React 19
- TypeScript
- Tailwind CSS
- Vercel AI SDK `ai` package for UI message stream parsing/types
- `@hey-api/openapi-ts` for generated REST client code from FastAPI OpenAPI JSON
- EmbedPDF React viewer and plugins
- Radix UI primitives
- Zustand for local settings persistence
- `nuqs` for URL/query-state synchronization
- `sonner` for notifications
- `lucide-react` for icons
- `react-markdown`, `remark-math`, `rehype-katex`, and `katex` for math/markdown rendering
- Node's test runner with `tsx` for frontend utility tests

### 5.3 Infrastructure

- `compose.yaml` provisions:
  - the repository-built `math-reader-postgres:18-pgvector-pg-textsearch-1.3.1` image, containing PostgreSQL 18, pgvector, and pinned pg_textsearch 1.3.1; PostgreSQL starts with `shared_preload_libraries=pg_textsearch`, while Alembic owns the extension and search-index database objects
  - Redis 7
  - one-shot backend migrations
  - optional `glmocr`-profile GLM-OCR/vLLM service
- The shared local launcher runs FastAPI, Next.js, and the existing Celery
  OCR/pipeline worker as exact host-owned process groups. The MinerU adapter
  therefore runs in the same namespace as its POSIX executable. Linux, macOS,
  and WSL2 use this same launcher path; native Windows and Cygwin are unsupported.
- The development launcher resolves `.env` once with process-environment
  precedence, then uses one effective frontend port for the listener and the
  backend's exact `localhost`/`127.0.0.1` CORS origins.
- OCR boot selection uses either the optional launcher-managed GLM Compose
  service or an externally installed host MinerU executable; both adapters
  produce the same canonical artifacts.
- Chat checkpointing uses PostgreSQL in normal operation and a memory fallback in tests using SQLite.

### 5.4 Architectural Patterns

- Domain-oriented app architecture:
  - models, schemas, repositories, routes, and services live with the owning domain
  - route handlers stay thin and delegate persistence/service behavior
- Background job pattern for OCR, statement extraction, and indexing.
- Normalized runtime materialization for statements, labels, chunks, alignment pages, and chat context.
- Agent runtime with middleware, scoped tools, tool-call safety, process-owned retained execution, local mutation fencing/authority, and checkpointed state.
- Context-scoped tools for project/document-bounded chat.
- AI SDK UI Message Stream Protocol over the request response for tool lifecycle, reasoning deltas, and text deltas.
- Generated REST client pattern for frontend/backend contract alignment.
- Optimistic frontend state with authoritative server persistence.
- File-system message bus for the offline research pipeline.
- Reference graph materialization through forward `references` and reverse `used_by` links.
- Graceful degradation:
  - memory checkpointer for tests using SQLite
  - raw PDF selection fallback when OCR alignment cannot resolve a selection

### 5.5 Current Constraints

- Public recovery is limited to the phase-specific application Retry/Resume routes listed above; arbitrary/direct statement or RAG execution and operator endpoints are not exposed.
- FastAPI route `operation_id` values are part of the frontend generation contract because Hey API uses them for SDK function names.
- Extraction settings can be supplied at upload/retry time for automatic post-OCR processing, while regular chat uses separate agent settings from the frontend.
- Chat edit/regenerate are intentionally limited to the latest human/assistant turn because the server prunes persisted messages and graph checkpoint state linearly.
- The repository intentionally contains both product runtime code and research/experiment code, so not every directory participates in the live application path.
- Large local datasets and generated experiment outputs are part of the workspace layout but are not application source code.
