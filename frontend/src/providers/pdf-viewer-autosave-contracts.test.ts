import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { type Dispatch, type SetStateAction } from "react";
import { toast } from "sonner";

import {
  createLocalUploadViewerDocumentSnapshot,
  hasPendingAnnotationSave,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "./pdf-viewer/types";
import { reportAnnotationSaveFailure } from "./pdf-viewer/use-annotation-autosave";
import {
  annotationSaveRevision,
  annotationStatus,
  createAutosaveHarness,
  createAutosaveState,
  createDeferred,
  installAnnotationSaveFetch,
  installWindowTimers,
  lastToast,
  waitFor,
} from "./pdf-viewer-autosave-test-utils";

test("annotation autosave successful save updates saved status and revision", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  let committedDocumentId: string | null = null;
  let exportedDocumentId: string | null = null;
  const { controls, getViewerState } = createAutosaveHarness({
    annotation: {
      forDocument: (documentId) => {
        committedDocumentId = documentId;
        return {
          commit: () => ({ toPromise: async () => undefined }),
          createAnnotation: () => ({}),
        };
      },
    },
    exportApi: {
      forDocument: (documentId) => {
        exportedDocumentId = documentId;
        return {
          saveAsCopy: () => ({
            toPromise: async () => new ArrayBuffer(4),
          }),
        };
      },
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(0) }),
    },
  });

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(committedDocumentId, "doc-1");
    assert.equal(exportedDocumentId, "doc-1");
    assert.equal(calls.length, 1);
    assert.equal(annotationStatus(getViewerState()), "saved");
    assert.equal(annotationSaveRevision(getViewerState()), 1);
  });
  assert.equal(
    calls[0].url,
    "http://api.test/api/v1/documents/backend-doc-1/pdf/annotated",
  );
  const savedFile = calls[0].formData?.get("file");
  assert.ok(savedFile);
});

test("annotation autosave aborts save work when save start sees a stale backend document", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const restoredDocumentIds: string[] = [];
  let commitCalls = 0;
  let exportCalls = 0;
  const {
    controls,
    getViewerState,
    replaceCurrentDocumentWithoutRefreshingDocumentsRef,
  } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => {
          commitCalls += 1;
          return { toPromise: async () => undefined };
        },
        createAnnotation: () => ({}),
      }),
    },
    clearDocumentHighlights: (target) => {
      clearedTargets.push(target);
    },
    exportApi: {
      saveAsCopy: () => {
        exportCalls += 1;
        return { toPromise: async () => new ArrayBuffer(4) };
      },
    },
    highlightRefs: {
      "doc-1": [{} as ViewerHighlightAnnotationRef],
    },
    restoreDocumentHighlights: (documentId) => {
      restoredDocumentIds.push(documentId);
    },
  });

  controls.scheduleAnnotationAutosave("doc-1");
  replaceCurrentDocumentWithoutRefreshingDocumentsRef("backend-doc-2");
  timers.flushAutosaveTimer();

  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(calls.length, 0);
  assert.equal(commitCalls, 0);
  assert.equal(exportCalls, 0);
  assert.deepEqual(clearedTargets, []);
  assert.deepEqual(restoredDocumentIds, []);
  assert.equal(annotationStatus(getViewerState()), "idle");
  assert.equal(annotationSaveRevision(getViewerState()), undefined);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave cleanup cancels late highlight restore and replacement mutation", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const restoredDocumentIds: string[] = [];
  let exportCalls = 0;
  const { controls, getViewerState, setViewerState } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    clearDocumentHighlights: (target) => {
      clearedTargets.push(target);
    },
    exportApi: {
      saveAsCopy: () => {
        exportCalls += 1;
        return { toPromise: async () => new ArrayBuffer(4) };
      },
    },
    highlightRefs: {
      "doc-1": [{} as ViewerHighlightAnnotationRef],
    },
    restoreDocumentHighlights: (documentId) => {
      restoredDocumentIds.push(documentId);
    },
  });

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.deepEqual(clearedTargets, [
      { type: "viewer", viewerDocumentId: "doc-1" },
    ]);
    assert.equal(annotationStatus(getViewerState()), "saving");
  });

  controls.clearAnnotationAutosaveState("doc-1");
  setViewerState((current) => ({
    ...current,
    documents: {
      ...current.documents,
      "doc-1": createLocalUploadViewerDocumentSnapshot({
        viewerId: "doc-1",
        name: "Replacement.pdf",
        status: "loaded",
        error: null,
        upload: { status: "synced", backendDocumentId: "backend-doc-2" },
      }),
    },
  }));

  commit.resolve();
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(exportCalls, 0);
  assert.equal(calls.length, 0);
  assert.deepEqual(restoredDocumentIds, []);
  assert.equal(annotationStatus(getViewerState()), "idle");
  assert.equal(annotationSaveRevision(getViewerState()), undefined);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave save start preserves earlier queued React updates", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  let commitCalls = 0;
  let exportCalls = 0;
  const {
    controls,
    flushQueuedStateUpdates,
    getViewerState,
    queuedStateUpdateCount,
    setViewerState,
  } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => {
          commitCalls += 1;
          return { toPromise: async () => undefined };
        },
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => {
        exportCalls += 1;
        return { toPromise: async () => new ArrayBuffer(4) };
      },
    },
    queueStateUpdates: true,
  });

  controls.scheduleAnnotationAutosave("doc-1");
  flushQueuedStateUpdates();
  assert.equal(annotationStatus(getViewerState()), "dirty");

  setViewerState((current) => ({
    ...current,
    activeDocumentId: "doc-2",
    openDocumentIds: [...current.openDocumentIds, "doc-2"],
  }));
  timers.flushAutosaveTimer();
  assert.equal(queuedStateUpdateCount(), 2);
  assert.equal(calls.length, 0);

  flushQueuedStateUpdates();
  await waitFor(() => assert.equal(calls.length, 1));
  flushQueuedStateUpdates();
  assert.equal(annotationStatus(getViewerState()), "saved");
  assert.equal(getViewerState().activeDocumentId, "doc-2");
  assert.equal(commitCalls, 1);
  assert.equal(exportCalls, 1);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave records in-flight work before upload deferral checks", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const { controls, getViewerState, setUploadStatus } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");
  setUploadStatus("error");

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
  commit.resolve();
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave queues behind an active save with validated capabilities", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const { controls, getViewerState, setUploadStatus } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadState: "synced",
  });
  const toastCount = toast.getToasts().length;
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(toast.getToasts().length, toastCount);
  setUploadStatus("error");
  commit.resolve();
  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave commit failures after upload deferral are stale no-ops", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  const commit = createDeferred();
  const { controls, getViewerState, setUploadStatus } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  setUploadStatus("error");
  commit.reject(new Error("Commit failed"));

  await waitFor(() => {
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
    assert.equal(consoleError.mock.callCount(), 0);
  });
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave export failures after upload deferral are stale no-ops", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  const commit = createDeferred();
  const { controls, getViewerState, setUploadStatus } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({
        toPromise: async () => {
          throw new Error("Export failed");
        },
      }),
    },
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  setUploadStatus("error");
  commit.resolve();

  await waitFor(() => {
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
    assert.equal(consoleError.mock.callCount(), 0);
  });
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave backend upload failures after upload deferral are stale no-ops", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t, () => {
    throw new Error("Backend upload failed");
  });
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  const commit = createDeferred();
  const { controls, getViewerState, setUploadStatus } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  setUploadStatus("error");
  commit.resolve();

  await waitFor(() => {
    assert.equal(calls.length, 1);
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(annotationStatus(getViewerState()), "deferred-by-upload");
    assert.equal(consoleError.mock.callCount(), 0);
  });
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave replays queued in-flight work after successful save", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const { controls, getViewerState } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
    uploadState: "synced",
  });
  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(annotationStatus(getViewerState()), "saving");

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  commit.resolve();
  await waitFor(() => assert.equal(calls.length, 2));

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
  assert.equal(annotationStatus(getViewerState()), "saved");
  assert.equal(annotationSaveRevision(getViewerState()), 2);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave preserves queued in-flight work after ordinary save failure", (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const { getViewerState, setViewerState } = createAutosaveState();
  const error = new Error("Backend save failed");

  reportAnnotationSaveFailure({
    error,
    expectedBackendDocumentId: "backend-doc-1",
    operationId: "doc-1:annotation-save",
    setViewerState,
    viewerDocumentId: "doc-1",
  });

  assert.equal(hasPendingAnnotationSave(getViewerState(), "doc-1"), true);
  assert.equal(annotationStatus(getViewerState()), "queued");
  assert.equal(consoleError.mock.callCount(), 1);
  assert.equal(lastToast()?.description, "Backend save failed");
});

test("annotation autosave failure report skips stale backend documents", (t) => {
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  let viewerState: ViewerState = {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    documents: {
      "doc-1": {
        ...createLocalUploadViewerDocumentSnapshot({
          viewerId: "doc-1",
          name: "Replacement.pdf",
          status: "loaded",
          error: null,
          upload: { status: "synced", backendDocumentId: "backend-doc-2" },
        }),
        annotationSave: { status: "saving", operationId: "save-operation-1" },
      },
    },
  };
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
  };

  reportAnnotationSaveFailure({
    error: new Error("Backend save failed"),
    expectedBackendDocumentId: "backend-doc-1",
    operationId: "save-operation-2",
    setViewerState,
    viewerDocumentId: "doc-1",
  });

  assert.equal(annotationStatus(viewerState), "saving");
  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});
