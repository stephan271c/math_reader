import test from "node:test";
import assert from "node:assert/strict";

import {
  activeViewerDocumentSnapshot,
  applyAnnotationChanged,
  applyAnnotationSaveDeferredByUpload,
  applyAnnotationSaveFailed,
  applyAnnotationSaveQueued,
  applyAnnotationSaveStartFailed,
  applyAnnotationSaveStarted,
  applyAnnotationSaveSucceeded,
  applyLocalUploadFailed,
  applyLocalUploadStarted,
  applyLocalUploadSynced,
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
  backendDocumentIdForViewerDocument,
  backendDocumentIdForViewerId,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  createViewerDocumentFromLoadSnapshot,
  createViewerState,
  hasPendingAnnotationSave,
  isBackendDocumentOpen,
  isPersistableViewerDocument,
  localUploadCanRetry,
  openViewerDocumentIdForBackendId,
  openViewerDocumentIdsForBackendId,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  upsertViewerDocument,
  viewerDocumentMatchesBackendDocumentId,
  type ViewerDocumentSession,
  type FailedLocalViewerDocumentSnapshotOptions,
  type UploadingLocalViewerDocumentSnapshotOptions,
} from "@/lib/pdf-viewer-state";

test("applyViewerDocumentOrder keeps unique document ids in tab order", () => {
  const state = applyViewerDocumentOrder(createViewerState(), [
    "doc-1",
    "doc-2",
    "doc-1",
  ]);

  assert.deepEqual(state.openDocumentIds, ["doc-1", "doc-2"]);
});

test("applyViewerClosedDocument removes closed documents and clears active document", () => {
  const initial = applyViewerActiveDocument(
    upsertViewerDocument(
      applyViewerDocumentOrder(createViewerState(), ["doc-1", "doc-2"]),
      createProjectViewerDocumentSnapshot({
        id: "doc-2",
        name: "Paper",
        status: "loaded",
        error: null,
      }),
    ),
    "doc-2",
  );

  const next = applyViewerClosedDocument(initial, "doc-2");

  assert.deepEqual(next.openDocumentIds, ["doc-1"]);
  assert.equal(next.activeDocumentId, null);
  assert.equal(next.documents["doc-2"], undefined);
});

test("activeViewerDocumentSnapshot returns null without an active document", () => {
  assert.equal(activeViewerDocumentSnapshot(createViewerState()), null);
});

test("activeViewerDocumentSnapshot returns the active document snapshot", () => {
  const document = createProjectViewerDocumentSnapshot({
    id: "doc-1",
    name: "Paper",
    status: "loaded",
    error: null,
  });
  const state = applyViewerActiveDocument(
    upsertViewerDocument(createViewerState(), document),
    "doc-1",
  );

  assert.equal(activeViewerDocumentSnapshot(state), document);
});

test("activeViewerDocumentSnapshot throws when the active snapshot is missing", () => {
  assert.throws(
    () =>
      activeViewerDocumentSnapshot({
        activeDocumentId: "doc-1",
        documents: {},
      }),
    {
      message:
        'Viewer state invariant violated: active document "doc-1" has no document snapshot.',
    },
  );
});

test("canonical constructors create valid project-backed and local sessions", () => {
  const project = createProjectViewerDocumentSnapshot({
    id: "backend-doc",
    name: "Project.pdf",
    status: "loaded",
    error: null,
  });
  const uploading = createLocalUploadViewerDocumentSnapshot({
    viewerId: "viewer-uploading",
    name: "Uploading.pdf",
    status: "loaded",
    error: null,
    upload: { status: "uploading" },
  });
  const failed = createLocalUploadViewerDocumentSnapshot({
    viewerId: "viewer-failed",
    name: "Failed.pdf",
    status: "loaded",
    error: null,
    upload: { status: "error", message: "Upload failed." },
  });
  const synced = createLocalUploadViewerDocumentSnapshot({
    viewerId: "viewer-synced",
    name: "Synced.pdf",
    status: "loaded",
    error: null,
    upload: { status: "synced", backendDocumentId: "backend-synced" },
  });

  assert.deepEqual(project.upload, { status: "idle" });
  assert.equal(project.backendDocumentId, "backend-doc");
  assert.equal(uploading.upload.status, "uploading");
  assert.equal(failed.upload.status, "error");
  assert.equal(synced.upload.status, "synced");
  assert.equal(backendDocumentIdForViewerDocument(synced), "backend-synced");
});

test("local-only documents are not persistable", () => {
  const uploading = createLocalUploadViewerDocumentSnapshot({
    viewerId: "viewer-uploading",
    name: "Uploading.pdf",
    status: "loaded",
    error: null,
    upload: { status: "uploading" },
  });
  const failed = createLocalUploadViewerDocumentSnapshot({
    viewerId: "viewer-failed",
    name: "Failed.pdf",
    status: "loaded",
    error: null,
    upload: { status: "error", message: "Upload failed." },
  });

  for (const document of [uploading, failed]) {
    assert.equal(backendDocumentIdForViewerDocument(document), null);
    assert.equal(isPersistableViewerDocument(document), false);
  }
  assert.equal(localUploadCanRetry(uploading), false);
  assert.equal(localUploadCanRetry(failed), true);
});

test("local upload start creates the upload session", () => {
  const started = applyLocalUploadStarted(
    createViewerState(),
    "viewer-temp",
    "Local.pdf",
  );
  const document = started.documents["viewer-temp"];

  assert.equal(document.source, "local-upload");
  assert.equal(document.name, "Local.pdf");
  assert.equal(document.status, "loaded");
  assert.equal(document.upload.status, "uploading");
  assert.deepEqual(document.annotationSave, { status: "idle" });
});

test("synced local uploads resolve through backend selectors", () => {
  const synced = applyLocalUploadSynced(
    upsertViewerDocument(
      applyViewerDocumentOrder(createViewerState(), ["viewer-temp"]),
      createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
        upload: { status: "uploading" },
      }),
    ),
    "viewer-temp",
    "backend-doc",
  );

  assert.equal(
    backendDocumentIdForViewerId(synced, "viewer-temp"),
    "backend-doc",
  );
  assert.deepEqual(openViewerDocumentIdsForBackendId(synced, "backend-doc"), [
    "viewer-temp",
  ]);
  assert.equal(
    openViewerDocumentIdForBackendId(synced, "backend-doc"),
    "viewer-temp",
  );
  assert.equal(isBackendDocumentOpen(synced, "backend-doc"), true);
  assert.equal(
    viewerDocumentMatchesBackendDocumentId(
      synced,
      "viewer-temp",
      "backend-doc",
    ),
    true,
  );
  assert.equal(
    projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
      synced,
      "viewer-temp",
    ),
    "backend-doc",
  );
  assert.equal(
    projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
      synced,
      "viewer-temp",
    ),
    "backend-doc",
  );
});

test("retrying a synced local upload clears backend identity and save state", () => {
  const synced = applyAnnotationSaveSucceeded(
    applyLocalUploadSynced(
      upsertViewerDocument(
        createViewerState(),
        createLocalUploadViewerDocumentSnapshot({
          viewerId: "viewer-temp",
          name: "Local.pdf",
          status: "loaded",
          error: null,
          upload: { status: "synced", backendDocumentId: "backend-doc" },
        }),
      ),
      "viewer-temp",
      "backend-doc",
    ),
    "viewer-temp",
    3,
  );

  const retrying = applyLocalUploadStarted(synced, "viewer-temp");
  const document = retrying.documents["viewer-temp"];

  assert.equal(backendDocumentIdForViewerDocument(document), null);
  assert.equal(isPersistableViewerDocument(document), false);
  assert.deepEqual(document.annotationSave, { status: "idle" });
});

test("upload failure remains locally viewable and retryable", () => {
  const failed = applyLocalUploadFailed(
    upsertViewerDocument(
      createViewerState(),
      createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
        upload: { status: "uploading" },
      }),
    ),
    "viewer-temp",
    "Upload failed.",
  );
  const document = failed.documents["viewer-temp"];

  assert.equal(document.status, "loaded");
  assert.equal(document.upload.status, "error");
  assert.equal(backendDocumentIdForViewerDocument(document), null);
  assert.equal(localUploadCanRetry(document), true);
});

test("local upload sync and failure require an existing local upload session", () => {
  const empty = createViewerState();
  const project = upsertViewerDocument(
    createViewerState(),
    createProjectViewerDocumentSnapshot({
      id: "backend-doc",
      name: "Project.pdf",
      status: "loaded",
      error: null,
    }),
  );

  assert.throws(
    () => applyLocalUploadSynced(empty, "viewer-temp", "backend-doc"),
    {
      message:
        'Viewer state invariant violated: local upload sync for document "viewer-temp" requires an existing local upload session.',
    },
  );
  assert.throws(
    () => applyLocalUploadFailed(empty, "viewer-temp", "Upload failed."),
    {
      message:
        'Viewer state invariant violated: local upload failure for document "viewer-temp" requires an existing local upload session.',
    },
  );
  assert.throws(
    () => applyLocalUploadSynced(project, "backend-doc", "backend-doc-2"),
    {
      message:
        'Viewer state invariant violated: local upload sync for document "backend-doc" requires a local upload session.',
    },
  );
  assert.throws(
    () => applyLocalUploadFailed(project, "backend-doc", "Upload failed."),
    {
      message:
        'Viewer state invariant violated: local upload failure for document "backend-doc" requires a local upload session.',
    },
  );
});

test("manager load snapshots preserve canonical session identity", () => {
  const existing = createLocalUploadViewerDocumentSnapshot({
    viewerId: "viewer-temp",
    name: "Local.pdf",
    status: "loaded",
    error: null,
    upload: { status: "synced", backendDocumentId: "backend-doc" },
    annotationSave: { status: "saved", revision: 2 },
  });

  const preserved = createViewerDocumentFromLoadSnapshot(
    {
      id: "viewer-temp",
      name: "Manager.pdf",
      status: "error",
      error: "Render failed.",
    },
    existing,
  );

  assert.equal(preserved.id, "viewer-temp");
  assert.equal(preserved.name, "Manager.pdf");
  assert.equal(preserved.status, "error");
  assert.equal(backendDocumentIdForViewerDocument(preserved), "backend-doc");
  assert.deepEqual(preserved.annotationSave, {
    status: "saved",
    revision: 2,
  });
});

test("strict annotation save transitions require a persistable document", () => {
  const localOnly = upsertViewerDocument(
    createViewerState(),
    createLocalUploadViewerDocumentSnapshot({
      viewerId: "viewer-temp",
      name: "Local.pdf",
      status: "loaded",
      error: null,
      upload: { status: "error", message: "Upload failed." },
    }),
  );

  assert.throws(() => applyAnnotationSaveStarted(localOnly, "viewer-temp"), {
    message:
      'Viewer state invariant violated: annotation save start for document "viewer-temp" requires a persistable document.',
  });
  assert.throws(
    () => applyAnnotationSaveSucceeded(localOnly, "viewer-temp", 1),
    {
      message:
        'Viewer state invariant violated: annotation save success for document "viewer-temp" requires a persistable document.',
    },
  );
  assert.throws(() => applyAnnotationSaveFailed(localOnly, "viewer-temp"), {
    message:
      'Viewer state invariant violated: annotation save failure for document "viewer-temp" requires a persistable document.',
  });
  assert.throws(() => applyAnnotationSaveStartFailed(localOnly, "viewer-temp"), {
    message:
      'Viewer state invariant violated: annotation save start failure for document "viewer-temp" requires a persistable document.',
  });
});

test("strict annotation save transitions require an existing document", () => {
  const empty = createViewerState();

  assert.throws(() => applyAnnotationSaveStarted(empty, "missing-doc"), {
    message:
      'Viewer state invariant violated: annotation save start for document "missing-doc" requires an existing persistable document.',
  });
  assert.throws(() => applyAnnotationSaveSucceeded(empty, "missing-doc", 1), {
    message:
      'Viewer state invariant violated: annotation save success for document "missing-doc" requires an existing persistable document.',
  });
  assert.throws(() => applyAnnotationSaveFailed(empty, "missing-doc"), {
    message:
      'Viewer state invariant violated: annotation save failure for document "missing-doc" requires an existing persistable document.',
  });
  assert.throws(() => applyAnnotationSaveStartFailed(empty, "missing-doc"), {
    message:
      'Viewer state invariant violated: annotation save start failure for document "missing-doc" requires an existing persistable document.',
  });
});

test("annotation save transitions update persistable sessions and pending selector", () => {
  const project = upsertViewerDocument(
    createViewerState(),
    createProjectViewerDocumentSnapshot({
      id: "backend-doc",
      name: "Project.pdf",
      status: "loaded",
      error: null,
    }),
  );

  const dirty = applyAnnotationChanged(project, "backend-doc");
  const queued = applyAnnotationSaveQueued(dirty, "backend-doc");
  const saving = applyAnnotationSaveStarted(queued, "backend-doc");
  const saved = applyAnnotationSaveSucceeded(saving, "backend-doc", 1);

  assert.deepEqual(dirty.documents["backend-doc"]?.annotationSave, {
    status: "dirty",
  });
  assert.equal(hasPendingAnnotationSave(dirty, "backend-doc"), true);
  assert.deepEqual(queued.documents["backend-doc"]?.annotationSave, {
    status: "queued",
  });
  assert.equal(hasPendingAnnotationSave(queued, "backend-doc"), true);
  assert.deepEqual(saving.documents["backend-doc"]?.annotationSave, {
    status: "saving",
    revision: undefined,
  });
  assert.equal(hasPendingAnnotationSave(saving, "backend-doc"), true);
  assert.deepEqual(saved.documents["backend-doc"]?.annotationSave, {
    status: "saved",
    revision: 1,
  });
  assert.equal(hasPendingAnnotationSave(saved, "backend-doc"), false);
});

test("annotation save success preserves queued work created during in-flight save", () => {
  const project = upsertViewerDocument(
    createViewerState(),
    createProjectViewerDocumentSnapshot({
      id: "backend-doc",
      name: "Project.pdf",
      status: "loaded",
      error: null,
    }),
  );

  const saving = applyAnnotationSaveStarted(
    applyAnnotationSaveQueued(project, "backend-doc"),
    "backend-doc",
  );
  const queuedAgain = applyAnnotationSaveQueued(saving, "backend-doc");
  const saved = applyAnnotationSaveSucceeded(queuedAgain, "backend-doc", 1);

  assert.deepEqual(queuedAgain.documents["backend-doc"]?.annotationSave, {
    status: "saving",
    revision: undefined,
    pending: "queued",
  });
  assert.deepEqual(saved.documents["backend-doc"]?.annotationSave, {
    status: "queued",
    revision: 1,
  });
  assert.equal(hasPendingAnnotationSave(saved, "backend-doc"), true);
});

test("annotation save success preserves dirty debounce work created during in-flight save", () => {
  const project = upsertViewerDocument(
    createViewerState(),
    createProjectViewerDocumentSnapshot({
      id: "backend-doc",
      name: "Project.pdf",
      status: "loaded",
      error: null,
    }),
  );

  const saving = applyAnnotationSaveStarted(
    applyAnnotationSaveQueued(project, "backend-doc"),
    "backend-doc",
  );
  const dirtyAgain = applyAnnotationChanged(saving, "backend-doc");
  const saved = applyAnnotationSaveSucceeded(dirtyAgain, "backend-doc", 1);

  assert.deepEqual(dirtyAgain.documents["backend-doc"]?.annotationSave, {
    status: "saving",
    revision: undefined,
    pending: "dirty",
  });
  assert.deepEqual(saved.documents["backend-doc"]?.annotationSave, {
    status: "dirty",
    revision: 1,
  });
  assert.equal(hasPendingAnnotationSave(saved, "backend-doc"), true);
});

test("annotation changes on upload-pending and failed local sessions defer save", () => {
  const uploading = upsertViewerDocument(
    createViewerState(),
    createLocalUploadViewerDocumentSnapshot({
      viewerId: "viewer-temp",
      name: "Local.pdf",
      status: "loaded",
      error: null,
      upload: { status: "uploading" },
    }),
  );
  const deferred = applyAnnotationChanged(uploading, "viewer-temp");
  const failed = applyLocalUploadFailed(
    deferred,
    "viewer-temp",
    "Upload failed.",
  );
  const synced = applyLocalUploadSynced(failed, "viewer-temp", "backend-doc");

  assert.deepEqual(deferred.documents["viewer-temp"]?.annotationSave, {
    status: "deferred-by-upload",
  });
  assert.equal(hasPendingAnnotationSave(deferred, "viewer-temp"), true);
  assert.deepEqual(failed.documents["viewer-temp"]?.annotationSave, {
    status: "deferred-by-upload",
  });
  assert.equal(hasPendingAnnotationSave(failed, "viewer-temp"), true);
  assert.deepEqual(synced.documents["viewer-temp"]?.annotationSave, {
    status: "queued",
  });
  assert.equal(hasPendingAnnotationSave(synced, "viewer-temp"), true);
});

test("annotation save failure without queued work clears pending save", () => {
  const project = upsertViewerDocument(
    createViewerState(),
    createProjectViewerDocumentSnapshot({
      id: "backend-doc",
      name: "Project.pdf",
      status: "loaded",
      error: null,
    }),
  );

  const failed = applyAnnotationSaveFailed(
    applyAnnotationSaveStarted(project, "backend-doc"),
    "backend-doc",
  );

  assert.deepEqual(failed.documents["backend-doc"]?.annotationSave, {
    status: "error",
    revision: undefined,
  });
  assert.equal(hasPendingAnnotationSave(failed, "backend-doc"), false);
});

test("annotation save start failure clears scheduled dirty save", () => {
  const project = upsertViewerDocument(
    createViewerState(),
    createProjectViewerDocumentSnapshot({
      id: "backend-doc",
      name: "Project.pdf",
      status: "loaded",
      error: null,
    }),
  );

  const dirty = applyAnnotationChanged(project, "backend-doc");
  const failed = applyAnnotationSaveStartFailed(dirty, "backend-doc");

  assert.deepEqual(failed.documents["backend-doc"]?.annotationSave, {
    status: "error",
    revision: undefined,
  });
  assert.equal(hasPendingAnnotationSave(failed, "backend-doc"), false);
});

test("annotation save failure preserves dirty debounce work created during in-flight save", () => {
  const project = upsertViewerDocument(
    createViewerState(),
    createProjectViewerDocumentSnapshot({
      id: "backend-doc",
      name: "Project.pdf",
      status: "loaded",
      error: null,
    }),
  );

  const saving = applyAnnotationSaveStarted(
    applyAnnotationSaveQueued(project, "backend-doc"),
    "backend-doc",
  );
  const dirtyAgain = applyAnnotationChanged(saving, "backend-doc");
  const failed = applyAnnotationSaveFailed(dirtyAgain, "backend-doc");

  assert.deepEqual(dirtyAgain.documents["backend-doc"]?.annotationSave, {
    status: "saving",
    revision: undefined,
    pending: "dirty",
  });
  assert.deepEqual(failed.documents["backend-doc"]?.annotationSave, {
    status: "dirty",
  });
  assert.equal(hasPendingAnnotationSave(failed, "backend-doc"), true);
});

test("annotation save deferral transition marks pending save explicitly", () => {
  const localOnly = upsertViewerDocument(
    createViewerState(),
    createLocalUploadViewerDocumentSnapshot({
      viewerId: "viewer-temp",
      name: "Local.pdf",
      status: "loaded",
      error: null,
      upload: { status: "error", message: "Upload failed." },
    }),
  );

  const deferred = applyAnnotationSaveDeferredByUpload(
    localOnly,
    "viewer-temp",
  );

  assert.deepEqual(deferred.documents["viewer-temp"]?.annotationSave, {
    status: "deferred-by-upload",
  });
  assert.equal(hasPendingAnnotationSave(deferred, "viewer-temp"), true);
});

const legacyUploadStatusRejected = {
  id: "viewer-temp",
  name: "Local.pdf",
  status: "loaded",
  error: null,
  source: "local-upload",
  upload: { status: "uploading" },
  // @ts-expect-error legacy uploadStatus is not part of the canonical model.
  uploadStatus: "uploading",
  annotationSave: { status: "idle" },
} satisfies ViewerDocumentSession;

const mixedLocalBackendIdentityRejected = {
  id: "viewer-temp",
  name: "Local.pdf",
  status: "loaded",
  error: null,
  source: "local-upload",
  // @ts-expect-error local sessions cannot carry top-level backend identity.
  backendDocumentId: "backend-doc",
  upload: { status: "error" },
  annotationSave: { status: "idle" },
} satisfies ViewerDocumentSession;

const uploadingAnnotationSavingRejected = {
  viewerId: "viewer-uploading-saving",
  name: "Uploading.pdf",
  status: "loaded",
  error: null,
  upload: { status: "uploading" },
  // @ts-expect-error uploading local constructor options only allow idle/deferred annotation state.
  annotationSave: { status: "saving" },
} satisfies UploadingLocalViewerDocumentSnapshotOptions;

const uploadingAnnotationSavedRejected = {
  viewerId: "viewer-uploading-saved",
  name: "Uploading.pdf",
  status: "loaded",
  error: null,
  upload: { status: "uploading" },
  // @ts-expect-error uploading local constructor options only allow idle/deferred annotation state.
  annotationSave: { status: "saved", revision: 1 },
} satisfies UploadingLocalViewerDocumentSnapshotOptions;

const failedAnnotationSavingRejected = {
  viewerId: "viewer-failed-saving",
  name: "Failed.pdf",
  status: "loaded",
  error: null,
  upload: { status: "error" },
  // @ts-expect-error failed local constructor options only allow idle/deferred annotation state.
  annotationSave: { status: "saving" },
} satisfies FailedLocalViewerDocumentSnapshotOptions;

const failedAnnotationSavedRejected = {
  viewerId: "viewer-failed-saved",
  name: "Failed.pdf",
  status: "loaded",
  error: null,
  upload: { status: "error" },
  // @ts-expect-error failed local constructor options only allow idle/deferred annotation state.
  annotationSave: { status: "saved", revision: 1 },
} satisfies FailedLocalViewerDocumentSnapshotOptions;

void legacyUploadStatusRejected;
void mixedLocalBackendIdentityRejected;
void uploadingAnnotationSavingRejected;
void uploadingAnnotationSavedRejected;
void failedAnnotationSavingRejected;
void failedAnnotationSavedRejected;
