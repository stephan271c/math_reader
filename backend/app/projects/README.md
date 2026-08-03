# Projects

The projects subsystem defines the application's workspace boundary. A project
owns its chat threads and groups shared documents through explicit membership
rows. It exposes project CRUD and project-scoped document workflows, and provides
the document catalog and immutable snapshots consumed by chat and retrieval.

Document artifacts and lifecycle state belong to `app.documents`; upload,
arXiv acquisition, extraction configuration, and pipeline dispatch belong to
their ingestion and pipeline services. Chat owns conversations, retained runs,
and checkpoint history. This package coordinates those systems at the project
boundary without reimplementing them.

## Structure

- `routes.py`: FastAPI entry point for project CRUD, document listing, upload,
  arXiv import, linking existing documents, membership removal, and coordinated
  project deletion.
- `repository.py`: session-scoped persistence interface for project metadata,
  document memberships, thread IDs, document listings, and chat-facing snapshots.
- `models.py`: `Project` and the many-to-many `ProjectDocument` membership model.
- `snapshots.py`: strict, immutable project-document state persisted in chat
  baselines and used to detect document additions or revisions between turns.
- `schemas.py` and `exceptions.py`: closed HTTP request/response models and stable
  project-not-found and duplicate-name errors.
- `extraction_config_forms.py`: normalizes optional multipart upload fields before
  shared extraction-config validation.

## How it works

```text
project HTTP request
    -> route validates project and request shape
    -> project repository + owning document/ingestion service
    -> caller commits the complete SQL change
    -> optional pipeline dispatch or post-commit checkpoint cleanup

ProjectDocument membership -> project-scoped retrieval and chat document snapshot
```

Uploads and arXiv imports create a document, its source artifact, and project
membership through the ingestion layer. The route commits those rows before
dispatching OCR because workers use a separate session. Linking existing documents
validates that every requested document exists and adds missing memberships
idempotently; removing a membership does not delete the document.

Project deletion holds the retained manager's global admission gate while it
quiesces owned chat runs and enters the chat mutation boundary. One SQL
transaction deletes the project, its owned chat rows, and only documents left
with no project membership. After commit and gate release, checkpoint namespaces
are cleaned independently as best-effort auxiliary state.

## Usage

`app.projects.routes.router` is included by `app.api.router`, normally under the
configured `/api/v1` prefix. These HTTP routes are the supported external interface
for project and membership changes.

Internal callers should use `ProjectsRepository` with a caller-owned
`AsyncSession`. Ingestion uses its membership methods when creating or linking
documents; chat and agent tools use project existence, membership, document lists,
and `list_document_snapshots()`; RAG queries join through `ProjectDocument` to
enforce project scope.

There is no package-level facade in `app.projects.__init__`. Import the narrow
repository, model, schema, or snapshot contract from its defining module.

## Key invariants

- Project names are unique at the database boundary. Routes translate uniqueness
  failures into the stable `project_name_conflict` API error.
- A document may belong to multiple projects. `ProjectDocument` has a composite
  project/document primary key, and membership never implies exclusive ownership.
- Repository mutations flush so generated values and constraint failures are
  visible, but route and service callers own commit and rollback.
- Document upload/import records and membership must commit before OCR dispatch;
  queue failure preserves the document and is represented through document state.
- Removing one membership always leaves the document record intact. Orphan cleanup
  occurs only in an explicit ownership-aware workflow such as project deletion.
- Project deletion must settle owned active runs and serialize chat mutation before
  SQL deletion. Unrelated active producers continue, while new admission waits on
  the global destructive gate. Checkpoint cleanup starts only after a successful
  commit and gate release, and one cleanup failure must not prevent attempts for
  other threads.
- Snapshot metadata has an exact field set containing identity, title, status, and
  source/OCR digests. Derived OCR readiness is recalculated rather than persisted.
- Project membership is the scope boundary for project-scoped chat tools, context
  loading, and retrieval queries.
