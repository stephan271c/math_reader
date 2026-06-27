import test from "node:test";
import assert from "node:assert/strict";

import {
  applyAnnotationSaveQueued,
  applyAnnotationSaveStarted,
  applyLocalUploadFailed,
  applyLocalUploadStarted,
  backendDocumentIdForViewerId,
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  createViewerState,
  upsertViewerDocument,
} from "@/lib/pdf-viewer-state";
import {
  planAnnotationSaveFailedCompletion,
  planAnnotationSaveStart,
  planLocalUploadFailedCompletion,
  planLocalUploadSyncedCompletion,
} from "@/lib/pdf-viewer-transition-planning";

test("matching local upload success completion applies state and returns side-effect command", () => {
  const uploading = applyLocalUploadStarted(
    createViewerState(),
    "viewer-temp",
    "Local.pdf",
    "upload-attempt-1",
  );

  const plan = planLocalUploadSyncedCompletion(
    uploading,
    "viewer-temp",
    "upload-attempt-1",
    "backend-doc",
    "Local.pdf",
  );

  assert.equal(plan.kind, "run-upload-success-effects");
  assert.deepEqual(plan.command, {
    type: "run-upload-success-effects",
    viewerDocumentId: "viewer-temp",
    backendDocumentId: "backend-doc",
    uploadAttemptId: "upload-attempt-1",
  });
  assert.equal(
    backendDocumentIdForViewerId(plan.nextState, "viewer-temp"),
    "backend-doc",
  );
});

test("matching local upload failure completion applies state and returns side-effect command", () => {
  const uploading = applyLocalUploadStarted(
    createViewerState(),
    "viewer-temp",
    "Local.pdf",
    "upload-attempt-1",
  );

  const plan = planLocalUploadFailedCompletion(
    uploading,
    "viewer-temp",
    "upload-attempt-1",
    "Upload failed.",
    "Local.pdf",
  );

  assert.equal(plan.kind, "run-upload-failure-effects");
  assert.deepEqual(plan.command, {
    type: "run-upload-failure-effects",
    viewerDocumentId: "viewer-temp",
    message: "Upload failed.",
    uploadAttemptId: "upload-attempt-1",
  });
  const document = plan.nextState.documents["viewer-temp"];
  assert.equal(document.source, "local-upload");
  assert.equal(document.upload.status, "error");
  assert.equal(document.upload.message, "Upload failed.");
});

test("stale local upload completions leave the current session unchanged", () => {
  const uploading = applyLocalUploadStarted(
    createViewerState(),
    "viewer-temp",
    "Local.pdf",
    "upload-attempt-2",
  );

  const successPlan = planLocalUploadSyncedCompletion(
    uploading,
    "viewer-temp",
    "upload-attempt-1",
    "backend-old",
    "Local.pdf",
  );
  const failurePlan = planLocalUploadFailedCompletion(
    uploading,
    "viewer-temp",
    "upload-attempt-1",
    "Old upload failed.",
    "Local.pdf",
  );

  assert.equal(successPlan.kind, "ignore-stale-completion");
  assert.equal(successPlan.command, null);
  assert.equal(successPlan.nextState, uploading);
  assert.equal(failurePlan.kind, "ignore-stale-completion");
  assert.equal(failurePlan.command, null);
  assert.equal(failurePlan.nextState, uploading);
});

test("local upload completion plans require an existing local upload session", () => {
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
    () =>
      planLocalUploadSyncedCompletion(
        empty,
        "viewer-temp",
        "upload-attempt-1",
        "backend-doc",
      ),
    {
      message:
        'Viewer state invariant violated: local upload sync completion for document "viewer-temp" requires an existing local upload session.',
    },
  );
  assert.throws(
    () =>
      planLocalUploadFailedCompletion(
        empty,
        "viewer-temp",
        "upload-attempt-1",
        "Upload failed.",
      ),
    {
      message:
        'Viewer state invariant violated: local upload failure completion for document "viewer-temp" requires an existing local upload session.',
    },
  );
  assert.throws(
    () =>
      planLocalUploadSyncedCompletion(
        project,
        "backend-doc",
        "upload-attempt-1",
        "backend-doc-2",
      ),
    {
      message:
        'Viewer state invariant violated: local upload sync completion for document "backend-doc" requires a local upload session.',
    },
  );
  assert.throws(
    () =>
      planLocalUploadFailedCompletion(
        project,
        "backend-doc",
        "upload-attempt-1",
        "Upload failed.",
      ),
    {
      message:
        'Viewer state invariant violated: local upload failure completion for document "backend-doc" requires a local upload session.',
    },
  );
});

test("local upload completion plans ignore completed local upload sessions as stale", () => {
  const failed = upsertViewerDocument(
    createViewerState(),
    createLocalUploadViewerDocumentSnapshot({
      viewerId: "viewer-temp",
      name: "Local.pdf",
      status: "loaded",
      error: null,
      upload: { status: "error", message: "Upload failed." },
    }),
  );
  const synced = upsertViewerDocument(
    createViewerState(),
    createLocalUploadViewerDocumentSnapshot({
      viewerId: "viewer-temp",
      name: "Local.pdf",
      status: "loaded",
      error: null,
      upload: { status: "synced", backendDocumentId: "backend-doc" },
    }),
  );

  const successPlan = planLocalUploadSyncedCompletion(
    failed,
    "viewer-temp",
    "upload-attempt-1",
    "backend-doc",
  );
  const failurePlan = planLocalUploadFailedCompletion(
    synced,
    "viewer-temp",
    "upload-attempt-1",
    "Upload failed.",
  );

  assert.equal(successPlan.kind, "ignore-stale-completion");
  assert.equal(successPlan.nextState, failed);
  assert.equal(failurePlan.kind, "ignore-stale-completion");
  assert.equal(failurePlan.nextState, synced);
});

test("annotation save start planning returns an operation command and saving state", () => {
  const project = upsertViewerDocument(
    createViewerState(),
    createProjectViewerDocumentSnapshot({
      id: "backend-doc",
      name: "Project.pdf",
      status: "loaded",
      error: null,
    }),
  );

  const plan = planAnnotationSaveStart(
    project,
    "backend-doc",
    "backend-doc",
    "save-operation-1",
  );

  assert.equal(plan.kind, "run-annotation-save");
  assert.deepEqual(plan.command, {
    type: "run-annotation-save",
    viewerDocumentId: "backend-doc",
    backendDocumentId: "backend-doc",
    operationId: "save-operation-1",
  });
  assert.deepEqual(plan.nextState.documents["backend-doc"]?.annotationSave, {
    status: "saving",
    operationId: "save-operation-1",
    revision: undefined,
  });
});

test("annotation save start planning queues behind active saves without a duplicate command", () => {
  const saving = applyAnnotationSaveStarted(
    upsertViewerDocument(
      createViewerState(),
      createProjectViewerDocumentSnapshot({
        id: "backend-doc",
        name: "Project.pdf",
        status: "loaded",
        error: null,
      }),
    ),
    "backend-doc",
    "save-operation-1",
  );

  const plan = planAnnotationSaveStart(
    saving,
    "backend-doc",
    "backend-doc",
    "save-operation-2",
  );

  assert.equal(plan.kind, "queue-annotation-save");
  assert.equal(plan.command, null);
  assert.deepEqual(plan.nextState.documents["backend-doc"]?.annotationSave, {
    status: "saving",
    operationId: "save-operation-1",
    revision: undefined,
    pending: "queued",
  });
});

test("annotation save start planning ignores stale backend documents", () => {
  const project = upsertViewerDocument(
    createViewerState(),
    createProjectViewerDocumentSnapshot({
      id: "backend-doc",
      name: "Project.pdf",
      status: "loaded",
      error: null,
    }),
  );

  const plan = planAnnotationSaveStart(
    project,
    "backend-doc",
    "stale-backend-doc",
    "save-operation-1",
  );

  assert.equal(plan.kind, "ignore-stale-save-start");
  assert.equal(plan.command, null);
  assert.equal(plan.nextState, project);
});

test("annotation save failure completion ignores local upload deferrals as stale", () => {
  const saving = applyAnnotationSaveStarted(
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
    "save-operation-1",
  );
  const deferred = applyLocalUploadFailed(
    applyAnnotationSaveQueued(saving, "viewer-temp"),
    "viewer-temp",
    "Upload failed.",
  );

  const plan = planAnnotationSaveFailedCompletion(
    deferred,
    "viewer-temp",
    "backend-doc",
    "save-operation-1",
  );

  assert.equal(plan.kind, "ignore-stale-save-failure");
  assert.equal(plan.command, null);
  assert.equal(plan.nextState, deferred);
  assert.deepEqual(deferred.documents["viewer-temp"]?.annotationSave, {
    status: "deferred-by-upload",
    operationId: "save-operation-1",
  });
});
