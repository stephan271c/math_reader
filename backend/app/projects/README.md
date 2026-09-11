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

- `routes.py`: FastAPI entry point for project CRUD, document listing and status
  reads, upload, arXiv import, membership removal, and coordinated project deletion.
- `lifecycle.py`: application owner for coordinated project deletion and membership
  removal, including transaction boundaries, orphan cleanup, and postcommit history
  cleanup. It accepts application dependencies without HTTP request state.
- `dependencies.py`: composes lifecycle services from the shared session, chat
  mutation authority, and retained run manager for FastAPI handlers.
- `repository.py`: session-scoped persistence interface for project metadata,
  document memberships, thread IDs, document listings, and chat-facing snapshots.
- `models.py`: `Project`, the many-to-many `ProjectDocument` membership model,
  and project-owned `ProjectMarkdownArtifact` records.
- `artifacts.py`: independent transactions for listing, reading, overwriting,
  and exact-text editing of the project's flat Markdown artifact collection.
- `artifact_routes.py` and `artifact_schemas.py`: pageable artifact list/read API
  and detached snapshots shared with agent virtual-file callers.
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
    -> project repository or owning lifecycle/ingestion service
    -> operation owner commits the complete SQL change
    -> optional pipeline dispatch or post-commit checkpoint cleanup

ProjectDocument membership -> project-scoped retrieval and chat document snapshot
```

Uploads and arXiv imports create a document, its source artifact, and project
membership through the ingestion layer. The route commits those rows before
dispatching OCR because workers use a separate session. Removing a membership
also deletes the document and its dependent rows when no other project still
references it.

`ProjectLifecycleService` owns both destructive workflows. Its project deletion
holds the retained manager's global admission gate while it quiesces owned chat
runs and enters the chat mutation boundary. One SQL
transaction deletes the project, its owned chat rows, and only documents left
with no project membership. After commit and gate release, checkpoint namespaces
are cleaned independently as best-effort auxiliary state.

## Usage

`app.projects.routes.router` is included by `app.api.router`, normally under the
configured `/api/v1` prefix. These HTTP routes are the supported external interface
for project and membership changes.

Internal callers performing project deletion or membership removal should use
`ProjectLifecycleService` with a dedicated `AsyncSession` and the application's
shared chat mutation authority and retained run manager. The service owns commit
and rollback; deletion also requires the application's checkpoint history.
Other internal callers use `ProjectsRepository` with a caller-owned session.
Ingestion uses its membership methods when creating or linking documents; chat and agent tools use project existence, membership, document lists,
and `list_document_snapshots()`; RAG queries join through `ProjectDocument` to
enforce project scope.

Generated Markdown uses `ProjectArtifactService(session_factory)`. The service
accepts a project ID and a literal flat filename such as `notes.md`; virtual-file
callers remove their `/notes/` mount prefix before calling it. Each successful
`write_file` and `edit_file` commits its own transaction before returning a
detached artifact snapshot. A filename keeps its artifact ID when overwritten.
An explicit title updates the display title; otherwise a create uses the filename
stem and an overwrite preserves the existing title. Exact edits require one
matching occurrence unless `replace_all=True`, and reject empty or missing search
text. They do not require a previous read or a revision argument.

`GET /projects/{project_id}/artifacts` returns summary pages with a UUID
`next_cursor`; limits are 1–200 and the default is 100. Pass the cursor back to
reach the next page. `GET /projects/{project_id}/artifacts/{artifact_id}` reads
the current Markdown body in `content`. Generated artifacts are separate from
PDF/OCR `DocumentArtifact` records and have no chat ownership. They survive chat
failure, deletion, and rollback; their project foreign key cascades project
deletion.

There is no package-level facade in `app.projects.__init__`. Import the narrow
repository, model, schema, or snapshot contract from its defining module.

## Key invariants

- Project names are unique at the database boundary. Routes translate uniqueness
  failures into the stable `project_name_conflict` API error.
- A document may belong to multiple projects. `ProjectDocument` has a composite
  project/document primary key, and membership never implies exclusive ownership.
- Exact stored filenames are unique within a project, with `C` collation preserving
  case, punctuation, spaces, and Unicode. Membership rows carry the document's
  filename; a composite foreign key enforces consistency and cascades filename
  updates across every membership. A project/filename unique constraint rejects
  conflicting concurrent writes. Display-title updates do not change filename identity.
- Upload/import filename conflicts return HTTP 409 `document_filename_conflict`.
  The complete rejected document/artifact/provenance transaction rolls back and
  never reaches OCR dispatch. Equal filenames in different projects remain valid.
- Repository mutations flush so generated values and constraint failures are
  visible, but route and service callers own commit and rollback.
- Document upload/import records and membership must commit before OCR dispatch;
  queue failure preserves the document and is represented through document state.
- Membership removal and project deletion both delete documents that have become
  unlinked, while preserving documents still referenced by another project.
- Project deletion must settle owned active runs and serialize chat mutation before
  SQL deletion. Unrelated active producers continue, while new admission waits on
  the global destructive gate. Checkpoint cleanup starts only after a successful
  commit and gate release, and one cleanup failure must not prevent attempts for
  other threads.
- Snapshot metadata has an exact field set containing document identity, title,
  status, pipeline generation, and OCR revision. Derived OCR readiness is
  recalculated rather than persisted.
- Project membership is the scope boundary for project-scoped chat tools, context
  loading, and retrieval queries.

## Document metadata search

`GET /projects/{project_id}/documents/search?q=category%20theo&limit=30`
returns document summaries with the original filename, optional arXiv identifier,
and a query/scope-bound `next_cursor`. Pass that cursor with the unchanged query
and project to read the next page. Limits are 1–100. Empty input returns recent
memberships; punctuation-only input returns no matches. The regular document-list
cursor and caches are independent of search pagination.

PostgreSQL `simple` full-text expression GIN indexes cover document titles and
filenames, plus current extracted titles, key terms, and concepts. Both writes
(the index expressions) and queries lowercase and split non-alphanumeric
characters in PostgreSQL, retaining Unicode mathematical names such as Hölder.
Hyphens, underscores, punctuation, and standalone mathematical symbols separate
terms. Every query term must match a word prefix somewhere in the combined
identity/current metadata; adding words narrows results. Exact filename and
versioned identifier lookup also has an explicit equality path. Search does not
provide interior substring, typo, quoted-phrase, or Boolean-operator semantics.

Exact normalized titles rank first, followed by title prefix matches and metadata
matches; membership timestamp and document UUID break ties. Candidate document IDs
are deduplicated before the page limit. Metadata is joined only for the current
pipeline generation and OCR revision, and only successful extraction contributes
terms. Missing, pending, and failed extraction still permits identity search. No
body chunks, embedding readiness, or model calls participate in this endpoint.
