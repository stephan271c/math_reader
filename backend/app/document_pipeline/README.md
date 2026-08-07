# Document Pipeline

This package coordinates asynchronous document processing from OCR through
statement extraction to RAG indexing. It owns Celery publication contracts and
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
- `tasks.py` is the worker entry point. It registers the OCR, statement, and RAG
  tasks, composes worker-local services, establishes lifecycle correlation, and
  exposes the direct statement helper used by controlled application reruns.
- `flow.py` owns the fixed successful continuation policy: OCR publishes
  statement extraction, statement extraction admits and publishes RAG, and RAG
  is terminal.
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

### Pending statement republishing is best effort

`statements_pending` is durable phase state, not proof that Celery owns a live
task. An explicit user resume therefore republishes pending work so it can
repair a process death between the pending-state commit and broker publication.
The same policy can publish a duplicate attempt when the current-generation
task is already running; no task identity, dispatch receipt, lease, outbox, or
poller is maintained to distinguish those cases.

One accepted edge is that the duplicate broker publication can fail
synchronously and record `statement_failed` while the original same-source task
is still executing. That original attempt can then lose the strict
`statements_pending` gate when it tries to publish the final statement index.
Another explicit resume is the supported recovery. It reuses compatible,
already committed normalized extraction-part rows, which are the paid-call
idempotence boundary, and republishes the complete statement index atomically
only after all parts are available.

Pipeline-generation and OCR-revision checks still reject output from a replaced
document or OCR source. This accepted race is only between attempts for the same
current source; it does not authorize stale-source publication.

## Usage

HTTP and ingestion code obtain publishers through the builders in
`app.ingestion.composition`. Worker discovery imports `tasks.py`; its three
`process_document_*_task` names are the stable Celery entry points.

Use `DocumentPipelineStateService` inside a caller-owned `AsyncSession` for
pipeline mutations and commit explicitly. `process_document_statements()` is
the supported direct-call boundary for controlled application reruns; private
RAG and `_run_*_task` helpers require already-admitted or lifecycle-owned
authority and should not be called independently.

## Key invariants

- The phase order is fixed: OCR → statement extraction → RAG. Only successfully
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
  current RAG manifest/generation.
- Statement output must match the current pipeline generation and OCR revision.
  RAG writes must match the current pipeline generation, admitted run token,
  active state, OCR source revision, and deterministic embedding plan.
- Progress is cleared or preserved according to the visible phase transition;
  statement and indexing failures retain the last useful progress for diagnosis,
  while other transitions clear it unless compatible embedding progress is being
  resumed.
