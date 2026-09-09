# Local PDF Upload Runtime

This directory owns the browser-side lifecycle for opening a local PDF in the
viewer and synchronizing it to a project. It keeps the local preview usable
while the backend upload is pending, exposes retry and row-status state, and
connects the temporary viewer ID to the backend document ID after a successful
upload.

PDF rendering and tab management belong to the viewer adapter. Project routing,
the document-list UI, backend processing after upload, and general viewer
document identity live in neighboring subsystems.

## Structure

- `pdf-viewer-upload-runtime.tsx`: feature composition root. It connects the
  workspace scope, viewer adapter, project actions, draft state, and the public
  upload context installed by `PdfViewerProvider`.
- `use-local-upload-runtime.ts`: assembles the draft/status runtime separately
  from actions that need project and adapter services.
- `use-local-upload-actions.ts` and `use-upload-target-project.ts`: validate the
  selected file, resolve or create its target project, open the preview, start
  uploads, and retry failed synchronization.
- `local-document-import-coordinator.ts`: coordinates asynchronous import
  attempts and prevents work from an obsolete project scope from committing.
- `local-upload-draft-store.ts` and `use-local-upload-drafts.ts`: retain the
  browser `File`, target project, request ownership, and eventual backend ID for
  each open temporary viewer document.
- `use-upload-document.ts`: performs the backend mutation, updates and
  invalidates the project-document query, and reports completion or failure.
- `use-local-upload-list-state.ts`: derives the display-only `opening`,
  `uploading`, `error`, and `synced` states from viewer, draft, and mutation
  state.

## How it works

1. `importLocalDocument(file)` rejects non-PDF input and resolves a target project.
   With no active project, the runtime creates or finds one from the filename
   and selects it.
2. The adapter opens the file under a generated temporary viewer ID. Only a
   preview that is still open is recorded as a draft and sent to the backend.
   Successful import calls resolve once upload starts; completion is tracked
   separately by the upload mutation.
3. TanStack Query owns the upload attempt. The project document cache is updated
   and revalidated on success; the draft records the returned backend document
   ID only when the preview and request still own the result.
4. The backend-ID mapping lets the identity runtime treat the local tab as the
   uploaded project document. A failed upload keeps its `File` available for
   `retryUpload(viewerDocumentId)`.

```text
File -> local preview (temporary ID) -> backend upload -> backend ID mapping
                                  \-> row status / retry
```

## Usage

`PdfViewerProvider` mounts `PdfViewerUploadRuntime`. Application UI should use
`usePdfViewerUpload()` from `pdf-viewer-upload-context.tsx` to import a file,
retry an upload, or render local-upload row state. The upload runtime's private
context exists for the adjacent identity runtime; the lower-level stores,
owners, and hooks are implementation details and test seams.

The subsystem depends upstream on workspace scope and navigation, project
creation, extraction settings, and the PDF adapter's local-buffer API. It sends
documents through the backend API and publishes server results through the
shared project-document query cache.

## Key invariants

- Drafts are in-memory capabilities keyed by the temporary viewer document ID;
  they are not persisted. Closing the preview, leaving the project, or
  unmounting the runtime releases the retained browser files.
- An import attempt may commit only while its exact project scope remains
  current. Disposed or superseded asynchronous work becomes inert.
- At most one upload mutation for a temporary ID is started at a time. Each
  attempt receives a request ID, and stale results cannot replace a newer
  draft's backend association.
- Retry uses the project stored in the draft, not whichever project happens to
  be active when the user retries.
- Viewer loading state takes precedence over mutation state; otherwise only the
  latest mutation attempt determines whether a row is uploading or retryable.
