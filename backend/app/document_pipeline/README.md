# Document Pipeline

This package coordinates asynchronous document processing from OCR through
statement extraction to RAG indexing, plus independent first-chunk search metadata. It owns Celery publication contracts and
task entry points, fixed phase continuation, user-visible pipeline state, and
the invalidation rules that keep derived artifacts aligned with their source.

OCR and statement extraction implementations live in `app.ingestion`; RAG
admission, ownership fencing, checkpoints, and indexing live in `app.rag`.
Document routes and ingestion composition decide when work is requested and
prepare extraction configuration handoffs. This package connects those
boundaries but does not own provider algorithms, embedding behavior, or HTTP
admission.

## Structure

- `publication.py` defines queue-safe task identity, correlation and authority
  headers, UUID validation, and the low-level broker call. `exceptions.py`
  exposes the typed dispatch failure.
- `dispatch.py` implements `CeleryDocumentPipelinePublisher`, binds phase
  payloads to one queue, strips extraction configuration to a safe reference,
  and records enqueue diagnostics after successful publication.
- `gateway.py` contains the narrow publisher protocols used by ingestion,
  continuation, and durable RAG dispatch. `task_names.py` holds the stable names
  registered by Celery workers.
- `tasks.py` is the worker entry point. It registers the OCR, statement, RAG,
  and metadata tasks, composes worker-local services, establishes lifecycle correlation, and
  exposes the direct statement helper used by controlled application reruns.
- `flow.py` owns the fixed successful continuation policy: OCR publishes
  independent metadata and statement extraction; statement extraction admits
  and publishes RAG, which is terminal.
- `state.py` owns transactional document status/progress changes, resumable
  phase admission, source-fenced OCR and statement publication, and downstream
  invalidation.

## How it works

```text
route or service
  -> prepare extraction/RAG handoff authority
  -> publish a task with preassigned ID and correlation headers
  -> Celery wrapper opens task-scoped resources and lifecycle observation
  -> phase service claims current source/ownership and commits its output
  -> DocumentPipelineFlow publishes the next eligible phase
```

OCR delegates to `DocumentOcrService`, then continues only when the phase
completed. Statement processing marks pending before worker-local config
resolution, runs `StatementExtractionService`, and admits the prepared RAG
handoff. RAG work claims its matching pipeline generation and durable run token
before delegating to `RAGIndexingService`.

Task deliveries report one of four outcome classes to the lifecycle wrapper:
completed work, an ordinary skip, an explicit stale-generation skip, or a
rejected delivery envelope. `SKIPPED` covers a missing document, stale source or
status, and lost RAG ownership when that delivery no longer owns a failure
transition. `SKIPPED_STALE_GENERATION` records a pipeline-generation mismatch.
The `REJECTED_MISSING_*` and `REJECTED_MALFORMED_*` outcomes reject missing or
invalid generation and RAG run-token headers before phase execution. Unexpected
phase failures are re-raised after the current authority records a user-visible
failed state.

### Pending statement work has renewable ownership

`statements_pending` is durable phase state; a separate renewable task lease says
whether Celery currently owns live work. Successful publication stores the task
identity with a queue-safe lease, and the running worker replaces it with a short
lease that it renews periodically. The project status API exposes only the derived
active boolean, never the task identity.

An explicit resume is a no-op while the lease is live. If the process dies between
the pending-state commit and broker publication, no lease is created and resume can
republish immediately. If a running worker dies, its heartbeat stops and resume
becomes available after the short lease expires. A redelivered task keeps its
Celery identity and can reclaim that lease without creating competing ownership.

Pipeline-generation and OCR-revision checks still reject output from a replaced
document or OCR source. Compatible normalized extraction-part rows remain the
paid-call idempotence boundary for a legitimate resumed attempt.

## Usage

HTTP and ingestion code obtain publishers through the builders in
`app.ingestion.composition` and `app.document_pipeline.composition`. Producers
use the stable identities in `task_names.py` with `Celery.send_task`; shared
broker, queue routing, and serializer settings live in `app.task_queue`. These
imports do not register workers or create worker provider/embedding resources.
Worker continuation uses the same publication contract. Worker discovery
imports `tasks.py` through `app.celery_app`; its four
`process_document_*_task` names are the stable Celery entry points.

Use `DocumentPipelineStateService` inside a caller-owned `AsyncSession` for
pipeline mutations and commit explicitly. `process_document_statements()` is
the supported direct-call boundary for controlled application reruns; private
RAG and `_run_*_task` helpers require already-admitted or lifecycle-owned
authority and should not be called independently.

## Key invariants

- The main phase order is fixed: OCR → statement extraction → RAG. Metadata is a
  separately owned OCR sibling whose failure never changes that main phase. Only successfully
  completed, still-authoritative work may publish the next phase.
- Queue payloads contain document IDs, safe extraction-config references, and
  correlation/authority headers—not resolved provider credentials.
- A Celery task ID is assigned before publication and is reused in the broker
  call and enqueue record. Broker rejection raises
  `DocumentPipelineDispatchError`; later telemetry failure cannot undo a
  successful dispatch.
- Task wrappers own Celery correlation, time limits, and task-scoped session
  factories. Parent request identity is propagated across downstream handoffs.
- Callers own transaction commits around `DocumentPipelineStateService`.
  Source claims and destructive replacement of derived state occur in the same
  transaction as the authoritative artifact write.
- Replacing OCR invalidates statements, alignment-dependent data, chunks, and
  every RAG generation fence. Replacing statements invalidates chunks and the
  current RAG run/embedding-plan authority.
- Statement output must match the current pipeline generation and OCR revision.
  RAG writes must match the current pipeline generation, admitted run token,
  active state, OCR source revision, and deterministic embedding plan.
- Progress is cleared or preserved according to the visible phase transition;
  statement and indexing failures retain the last useful progress for diagnosis,
  while other transitions clear it unless compatible embedding progress is being
  resumed.

### Document search metadata

After OCR persistence, the flow publishes metadata before statement work; a metadata
enqueue failure is recorded on its own row and cannot prevent statement dispatch.
The metadata worker reads OCR from storage and admits exactly the first shared coarse
chunk using the same symbolic extraction reference. Queue messages carry document and
attempt IDs, the generation header, and the secret-free reference.

Metadata owns pending/running/succeeded/failed state separately from Document.status.
A document lock serializes admission, source replacement, and final publication; the
OCR revision, pipeline generation, and attempt ID must all still match. Duplicate
running delivery is a no-op. Each document-worker startup queues one background
pass over at most 50 current pending/running/failed metadata attempts, oldest first.
It reuses their captured configuration and may replace pre-start ownership without
waiting for its lease to expire. The startup timestamp is rechecked under the
document lock: new work and successful results cannot be replaced. Fresh attempt
IDs fence late results and old broker deliveries. This is not a corpus backfill or
a repeating retry loop; absent OCR/configuration and individual publication failures
are skipped/logged. The standard statement task time limits and document pipeline
queue also apply to metadata work. Only the single document-worker lifecycle owns
this startup recovery; API and external-source-worker startup do not enqueue it.
