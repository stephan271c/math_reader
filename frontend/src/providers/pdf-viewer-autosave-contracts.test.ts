import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { toast } from "sonner";

import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "./pdf-viewer/types";
import {
  createAutosaveHarness,
  createDeferred,
  installAnnotationSaveFetch,
  installWindowTimers,
  lastToast,
  waitFor,
} from "./pdf-viewer-autosave-test-utils";

test("annotation autosave successful save commits, exports, and uploads the viewer document", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  let committedDocumentId: string | null = null;
  let exportedDocumentId: string | null = null;
  const { controls } = createAutosaveHarness({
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
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
  });
  assert.equal(
    calls[0].url,
    "http://api.test/api/v1/documents/backend-doc-1/pdf/annotated",
  );
  const savedFile = calls[0].formData?.get("file");
  assert.ok(savedFile);
});

test("annotation autosave replays a change captured during an active save", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const { controls } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
  });

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  await waitFor(() => assert.equal(controls.hasPendingAnnotationSave("doc-1"), true));

  controls.scheduleAnnotationAutosave("doc-1");
  assert.equal(timers.pendingTimerCount(), 0);

  commit.resolve();
  await waitFor(() => {
    assert.equal(calls.length, 1);
    assert.equal(timers.pendingTimerCount(), 1);
  });
  timers.flushAutosaveTimer();
  await waitFor(() => assert.equal(calls.length, 2));

  assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
});

test("annotation autosave retries a failed save once when a new edit arrives in flight", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(
    t,
    () => new Response("Save failed", { status: 500 }),
  );
  const commit = createDeferred();
  const consoleError = t.mock.method(console, "error", () => {});
  const { controls } = createAutosaveHarness({
    annotation: {
      forDocument: () => ({
        commit: () => ({ toPromise: () => commit.promise }),
        createAnnotation: () => ({}),
      }),
    },
    exportApi: {
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
    },
  });

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  await waitFor(() =>
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true),
  );

  controls.scheduleAnnotationAutosave("doc-1");
  assert.equal(timers.pendingTimerCount(), 0);
  commit.resolve();

  await waitFor(() => {
    assert.equal(calls.length, 1);
    assert.equal(consoleError.mock.callCount(), 1);
    assert.equal(timers.pendingTimerCount(), 1);
  });

  timers.flushAutosaveTimer();
  await waitFor(() => {
    assert.equal(calls.length, 2);
    assert.equal(consoleError.mock.callCount(), 2);
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  });
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave waits for a local upload to gain a backend id", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const { controls, setUploadStatus } = createAutosaveHarness({
    uploadState: "uploading",
  });

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(calls.length, 0);
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.equal(timers.pendingTimerCount(), 0);

  setUploadStatus("synced");
  assert.equal(timers.pendingTimerCount(), 1);
  timers.flushAutosaveTimer();

  await waitFor(() => assert.equal(calls.length, 1));
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
});

test("annotation autosave failure stays dirty and a later save can recover", async (t) => {
  const timers = installWindowTimers(t);
  let fail = true;
  const calls = installAnnotationSaveFetch(t, (callCount) => {
    if (fail) {
      return new Response("Save failed", { status: 500 });
    }
    return new Response(
      JSON.stringify({
        annotation_revision: callCount,
        document_id: "backend-doc-1",
        has_annotated_pdf: true,
      }),
      { headers: { "content-type": "application/json" }, status: 200 },
    );
  });
  const consoleError = t.mock.method(console, "error", () => {});
  const { controls } = createAutosaveHarness();

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(calls.length, 1);
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
    assert.equal(consoleError.mock.callCount(), 1);
  });
  assert.equal(lastToast()?.title, "Annotation save failed");
  assert.equal(timers.pendingTimerCount(), 0);

  fail = false;
  controls.scheduleAnnotationAutosave("doc-1");
  assert.equal(timers.pendingTimerCount(), 1);
  timers.flushAutosaveTimer();
  await waitFor(() => assert.equal(calls.length, 2));
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
});

test("late autosave completion after upload failure is stale and does not toast or restore highlights", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const restoredDocumentIds: string[] = [];
  const { controls, setUploadStatus } = createAutosaveHarness({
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
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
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
  await waitFor(() =>
    assert.deepEqual(clearedTargets, [
      { type: "viewer", viewerDocumentId: "doc-1" },
    ]),
  );

  setUploadStatus("error");
  commit.resolve();

  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(calls.length, 0);
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
  assert.deepEqual(restoredDocumentIds, []);
  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("annotation autosave aborts an in-flight upload after backend remap", async (t) => {
  const timers = installWindowTimers(t);
  const originalFetch = globalThis.fetch;
  const uploadSignals: AbortSignal[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    uploadSignals.push(request.signal);
    return new Promise<Response>((_resolve, reject) => {
      request.signal.addEventListener("abort", () => {
        reject(new DOMException("Aborted", "AbortError"));
      });
    });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const { controls, replaceCurrentDocument } = createAutosaveHarness();

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  await waitFor(() => assert.equal(uploadSignals.length, 1));

  replaceCurrentDocument("backend-doc-2");

  await waitFor(() => {
    assert.equal(uploadSignals[0].aborted, true);
    assert.equal(timers.pendingTimerCount(), 1);
  });
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);
});

test("annotation autosave aborts an in-flight upload after API URL change and retries current scope", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  const originalFetch = globalThis.fetch;
  const uploadSignals: AbortSignal[] = [];
  const uploadUrls: string[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    uploadSignals.push(request.signal);
    uploadUrls.push(request.url);
    if (uploadUrls.length === 1) {
      return new Promise<Response>((_resolve, reject) => {
        request.signal.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      });
    }
    return new Response(
      JSON.stringify({
        annotation_revision: uploadUrls.length,
        document_id: "backend-doc-1",
        has_annotated_pdf: true,
      }),
      { headers: { "content-type": "application/json" }, status: 200 },
    );
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const { controls, setApiUrl } = createAutosaveHarness();

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  await waitFor(() => assert.equal(uploadSignals.length, 1));

  setApiUrl("http://api.next");

  await waitFor(() => {
    assert.equal(uploadSignals[0].aborted, true);
    assert.equal(timers.pendingTimerCount(), 1);
  });
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), true);

  timers.flushAutosaveTimer();

  await waitFor(() => {
    assert.equal(uploadUrls.length, 2);
    assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
  });
  assert.equal(
    uploadUrls[0],
    "http://api.test/api/v1/documents/backend-doc-1/pdf/annotated",
  );
  assert.equal(
    uploadUrls[1],
    "http://api.next/api/v1/documents/backend-doc-1/pdf/annotated",
  );
  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("clearing annotation autosave state suppresses stale close completion side effects", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const commit = createDeferred();
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const restoredDocumentIds: string[] = [];
  const { controls } = createAutosaveHarness({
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
      saveAsCopy: () => ({ toPromise: async () => new ArrayBuffer(4) }),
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
  await waitFor(() =>
    assert.deepEqual(clearedTargets, [
      { type: "viewer", viewerDocumentId: "doc-1" },
    ]),
  );

  controls.clearAnnotationAutosaveState("doc-1");
  commit.resolve();

  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(calls.length, 0);
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
  assert.deepEqual(restoredDocumentIds, []);
  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("clearing autosave timers aborts project/API reset uploads without completion side effects", async (t) => {
  const timers = installWindowTimers(t);
  const consoleError = t.mock.method(console, "error", () => {});
  const toastCount = toast.getToasts().length;
  const uploadSignals: AbortSignal[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    uploadSignals.push(request.signal);
    return new Promise<Response>((_resolve, reject) => {
      request.signal.addEventListener("abort", () => {
        reject(new DOMException("Aborted", "AbortError"));
      });
    });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const { controls } = createAutosaveHarness();

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();
  await waitFor(() => assert.equal(uploadSignals.length, 1));

  controls.clearAutosaveTimers();

  await waitFor(() => assert.equal(uploadSignals[0].aborted, true));
  assert.equal(controls.hasPendingAnnotationSave("doc-1"), false);
  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(timers.pendingTimerCount(), 0);
});

test("annotation autosave restores transient highlights after a current save", async (t) => {
  const timers = installWindowTimers(t);
  const calls = installAnnotationSaveFetch(t);
  const transientRef = {} as ViewerHighlightAnnotationRef;
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const restored: Array<{
    documentId: string;
    refs: ViewerHighlightAnnotationRef[];
  }> = [];
  const { controls } = createAutosaveHarness({
    clearDocumentHighlights: (target) => {
      clearedTargets.push(target);
    },
    highlightRefs: {
      "doc-1": [transientRef],
    },
    restoreDocumentHighlights: (documentId, refs) => {
      restored.push({ documentId, refs });
    },
  });

  controls.scheduleAnnotationAutosave("doc-1");
  timers.flushAutosaveTimer();

  await waitFor(() => assert.equal(calls.length, 1));
  assert.deepEqual(clearedTargets, [
    { type: "viewer", viewerDocumentId: "doc-1" },
  ]);
  assert.deepEqual(restored, [{ documentId: "doc-1", refs: [transientRef] }]);
});
